import argparse
import fcntl
import hashlib
import json
import os
import signal
import stat
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from .artifacts import allowed_file
from .config import ATTEMPT_SECONDS, MAX_ARTIFACT, MAX_UPLOADS, RENEW_SECONDS, ROOT
from .contracts import Failure, Finalization
from .sandbox import RuntimeErrorState, Sandbox
from .store import PART, checksum, valid_filename


class LeaseLost(Exception):
    pass


class ArtifactBudget(Exception):
    pass


def progress_value(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if stat.S_ISREG(info.st_mode) and info.st_size <= 32:
            return min(0.98, max(0, float(json.loads(source.read(32)))))
    return 0


def check_output(directory):
    files, size = 0, 0
    with os.scandir(directory) as entries:
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            files += 1
            size += info.st_size
            if not stat.S_ISREG(info.st_mode) or files > MAX_UPLOADS + 12 or size > MAX_ARTIFACT:
                raise ArtifactBudget()


def stream_file(path):
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            yield block


def download(client, url, path, entry, lease):
    size, digest = 0, hashlib.sha256()
    with client.stream("GET", url) as reply, path.open("wb") as output:
        reply.raise_for_status()
        for block in reply.iter_bytes(1024 * 1024):
            lease.check()
            size += len(block)
            if size > entry["size"]:
                raise ValueError("Input size mismatch.")
            output.write(block)
            digest.update(block)
    if size != entry["size"] or digest.hexdigest() != entry["digest"]:
        raise ValueError("Input checksum mismatch.")


class Lease:
    def __init__(self, client, path, attempt, output, shutdown, claimed_at):
        self.client, self.path, self.output, self.shutdown = client, path, output, shutdown
        self.duration = attempt["lease_seconds"]
        self.deadline = claimed_at + self.duration - min(0.5, self.duration / 10)
        self.finished, self.lost = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.renew, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.finished.set()
        self.thread.join(6)

    def check(self):
        if self.shutdown.is_set() or self.lost.is_set() or time.monotonic() >= self.deadline:
            raise LeaseLost()

    def renew(self):
        path = self.output / "progress.json"
        interval = min(RENEW_SECONDS, self.duration / 3)
        delay = interval
        while not self.finished.wait(delay):
            if self.shutdown.is_set() or time.monotonic() >= self.deadline:
                self.lost.set()
                return
            try:
                progress = progress_value(path)
            except (OSError, ValueError, TypeError):
                progress = 0
            started = time.monotonic()
            try:
                response = self.client.post(self.path + "/heartbeat", json={"progress": progress}, timeout=4)
                if response.status_code in {401, 404, 409}:
                    self.lost.set()
                    return
                response.raise_for_status()
                self.deadline = started + self.duration - min(0.5, self.duration / 10)
                delay = interval
            except httpx.HTTPError:
                delay = min(0.75, self.duration / 6)


class Supervisor:
    def __init__(self, client, sandbox, bases, scratch, shutdown):
        self.client, self.sandbox, self.bases, self.scratch, self.shutdown = client, sandbox, bases, scratch, shutdown
        self.gpu_lock = threading.Lock()

    def report_gpu(self, state, reason, container_id=None):
        self.client.post("/internal/gpu", json={"state": state, "reason": reason, "container_id": container_id},
                         timeout=5).raise_for_status()

    def reconcile_gpu(self, shutdown=False):
        slot = self.client.get("/internal/gpu").raise_for_status().json()
        tracked = slot["container_id"]
        if tracked:
            self.report_gpu("draining", "reconciling")
        try:
            self.sandbox.clean_gpu(tracked)
        except RuntimeErrorState:
            self.report_gpu("blocked", "runtime_error")
            return False
        try:
            free = self.sandbox.free_gpu()
        except RuntimeErrorState:
            self.report_gpu("blocked", "driver_error")
            return False
        if not free:
            self.report_gpu("draining" if tracked else "blocked", "reconciling" if tracked else "busy")
            return False
        self.report_gpu("offline" if shutdown else "ready", "stopped" if shutdown else "available")
        return True

    def process_result(self, attempt, path, output, lease):
        report = output / "result.json"
        if report.is_symlink() or not report.is_file() or report.stat().st_size > (192 if attempt["kind"] == "candidate" else 60) * 1024:
            raise ValueError("Missing runner result.")
        payload = json.loads(report.read_text())
        if "code" in payload:
            code = Failure.model_validate(payload)
            self.client.post(path + "/failure", json=code.model_dump()).raise_for_status()
            return
        manifest = []
        for artifact in sorted(output.iterdir()):
            if not allowed_file(attempt["kind"], artifact.name):
                continue
            if not stat.S_ISREG(artifact.lstat().st_mode):
                raise ValueError("Invalid runner output.")
            lease.check()
            size, digest = artifact.stat().st_size, checksum(artifact)
            response = self.client.put(path + "/artifacts/" + artifact.name, content=stream_file(artifact),
                                       headers={"Content-Length": str(size)}, timeout=90)
            if response.status_code == 413:
                raise ArtifactBudget()
            received = response.raise_for_status().json()
            if received != {"size": size, "digest": digest}:
                raise ValueError("Artifact transfer checksum mismatch.")
            manifest.append({"name": artifact.name, "size": size, "digest": digest})
        finalization = Finalization.model_validate({**payload, "manifest": manifest}).model_dump()
        try:
            self.client.post(path + "/finalize", json=finalization).raise_for_status()
        except httpx.TransportError:
            self.client.post(path + "/finalize", json=finalization).raise_for_status()

    def run(self, attempt, claimed_at):
        path = f"/internal/jobs/{attempt['job_id']}/attempts/{attempt['generation']}"
        name = attempt["container_id"]
        stopped = True
        try:
            with tempfile.TemporaryDirectory(prefix="tune-attempt-", dir=self.scratch) as temporary:
                work = Path(temporary)
                inputs, output = work / "input" / "files", work / "output"
                inputs.mkdir(parents=True)
                output.mkdir()
                with Lease(self.client, path, attempt, output, self.shutdown, claimed_at) as lease:
                    for entry in attempt["inputs"]:
                        if not valid_filename(entry["name"]):
                            raise ValueError("Invalid staged input filename.")
                        download(self.client, path + "/inputs/" + quote(entry["name"], safe=""), inputs / entry["name"], entry, lease)
                    job_config = {key: attempt[key] for key in ("kind", "task", "config", "preset", "strength", "selection", "expected", "predicted") if key in attempt}
                    (work / "input" / "request.json").write_text(json.dumps(job_config), encoding="utf-8")
                    lease.check()
                    process = self.sandbox.launch(attempt, work, self.bases, lease.check)
                    stopped = False
                    try:
                        while process.poll() is None:
                            lease.check()
                            if time.monotonic() - claimed_at > ATTEMPT_SECONDS:
                                raise ArtifactBudget()
                            check_output(output)
                            self.shutdown.wait(0.25)
                        if process.returncode in {137, 142, -signal.SIGALRM, -signal.SIGXFSZ}:
                            raise ArtifactBudget()
                        if process.returncode:
                            raise ValueError("Runner exited before completing the attempt.")
                        check_output(output)
                    finally:
                        self.sandbox.stop(process, name)
                        stopped = True
                    lease.check()
                    self.process_result(attempt, path, output, lease)
        except LeaseLost:
            if self.sandbox.debug:
                print(f"{attempt['job_id']} lost its lease during attempt {attempt['generation']}.", flush=True)
        except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError, ValidationError, ArtifactBudget) as error:
            if self.sandbox.debug:
                status = f" HTTP {error.response.status_code} ({error.request.url.path})" if isinstance(error, httpx.HTTPStatusError) else ""
                print(f"{attempt['job_id']} attempt failed with {type(error).__name__}{status}.", flush=True)
            code = "resource_limit" if isinstance(error, ArtifactBudget) else "transient"
            if stopped and not self.shutdown.is_set():
                try:
                    self.client.post(path + "/failure", json={"code": code}, timeout=4).raise_for_status()
                except httpx.HTTPError:
                    pass
        finally:
            if stopped:
                try:
                    self.client.post(path + "/stopped", timeout=4).raise_for_status()
                except httpx.HTTPError:
                    pass

    def run_next(self, lane):
        with self.gpu_lock:
            if lane == "gpu" and not self.reconcile_gpu():
                return 2
            started = time.monotonic()
            attempt = self.client.post("/internal/claim", timeout=5).raise_for_status().json()
            if attempt:
                self.run(attempt, started)
                return 0
        return 0.5

    def loop(self, lane):
        if lane == "cpu":
            for name in self.sandbox.containers(f"tune.worker={self.sandbox.worker}"):
                if name.startswith("tune-cpu-job_"):
                    self.sandbox.remove(name)
        while not self.shutdown.is_set():
            try:
                self.shutdown.wait(self.run_next(lane))
            except (httpx.HTTPError, RuntimeErrorState):
                self.shutdown.wait(1)
        if lane == "gpu":
            try:
                with self.gpu_lock:
                    self.reconcile_gpu(shutdown=True)
            except httpx.HTTPError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Lease-bound CPU or GPU attempt supervisor.")
    parser.add_argument("lane", choices=["cpu", "gpu"])
    parser.add_argument("--mode", choices=["docker", "native"], default="docker")
    parser.add_argument("--worker-id")
    parser.add_argument("--gpu-device", default="0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    worker = args.worker_id or f"{args.lane}-1"
    if not PART.fullmatch(worker) or not args.gpu_device.isdecimal() or args.threads < 1:
        parser.error("Invalid worker, GPU ordinal, or thread budget.")
    if args.mode == "native" and os.getenv("TUNE_DEV_AUTH") != "1":
        parser.error("Native workers require explicit local development mode.")
    if args.mode == "docker" and (os.getuid() == 0 or args.debug):
        parser.error("Run the sandbox supervisor as an unprivileged operator and omit --debug.")
    token = os.getenv(f"TUNE_{args.lane.upper()}_TOKEN", "")
    if len(token) < 24:
        parser.error("Configure the worker's lane token.")
    memory = args.memory or ("10g" if args.lane == "gpu" else "3g")
    sandbox = Sandbox(args.mode, args.gpu_device, os.getenv("TUNE_RUNNER_IMAGE", "finetune-runner:1"),
                      worker, args.threads, memory, args.debug)
    runtime = Path(os.getenv("TUNE_WORKER_ROOT", ROOT / ".runtime" / "workers")).resolve()
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    bases = Path(os.getenv("TUNE_BASE_ROOT", ROOT / ".runtime" / "bases")).resolve()
    bases.mkdir(mode=0o755, parents=True, exist_ok=True)
    lock_name = "gpu.lock" if args.lane == "gpu" else f"cpu-{worker}.lock"
    shutdown = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: shutdown.set())
    with (runtime / lock_name).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A supervisor already holds this worker's host lock.")
        with httpx.Client(base_url=os.getenv("TUNE_CONTROL_URL", "http://127.0.0.1:8001"), timeout=20,
                          trust_env=False, headers={"Authorization": f"Bearer {token}", "X-Worker-ID": worker}) as client:
            supervisor = Supervisor(client, sandbox, bases, runtime, shutdown)
            if args.lane == "gpu" and len(os.getenv("TUNE_SERVING_TOKEN", "")) >= 24:
                from .gpu_serving import serve_gpu

                socket = Path(os.getenv("TUNE_GPU_SERVING_SOCKET") or runtime / "gpu-inference.sock")
                with serve_gpu(supervisor, socket):
                    supervisor.loop(args.lane)
            else:
                supervisor.loop(args.lane)


if __name__ == "__main__":
    main()
