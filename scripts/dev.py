"""Start the development stack with real PostgreSQL and separate services."""
import argparse
import fcntl
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tune.catalog import PINNED_BASES, TASKS


def secrets_for(runtime):
    path = runtime / "dev-env.json"
    if not path.is_file():
        values = {f"TUNE_{name}": secrets.token_urlsafe(32)
                  for name in ("KEY_SECRET", "CPU_TOKEN", "GPU_TOKEN", "SERVING_TOKEN")}
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as output:
            json.dump(values, output)
    return json.loads(path.read_text())


def preview_password(runtime, args):
    if args.no_ui or args.web_host in {"127.0.0.1", "::1", "localhost"}:
        return ""
    path = runtime / "preview-password"
    if not path.exists():
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as output:
            output.write(secrets.token_urlsafe(24) + "\n")
    return path.read_text().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "none", "cpu", "gpu"), default="none")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--replicas", type=int, choices=(1, 2), default=2)
    parser.add_argument("--api-port", type=int, default=8001)
    parser.add_argument("--web-port", type=int, default=5173)
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument("--runtime", type=Path, default=ROOT / ".runtime" / "local")
    parser.add_argument("--debug-workers", action="store_true")
    args = parser.parse_args()
    if args.web_host not in {"127.0.0.1", "::1", "localhost", "0.0.0.0"}:
        parser.error("Use a loopback host or 0.0.0.0 for the web listener.")
    if args.web_host == "0.0.0.0" and not (args.preview or args.no_ui):
        parser.error("A network-facing web listener requires --preview.")
    runtime = args.runtime.resolve()
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (runtime / "dev.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The development stack is already running in this runtime directory.")
        launch(args, runtime)


def launch(args, runtime):
    ready = runtime / "ready"
    ready.unlink(missing_ok=True)
    bases = Path(os.getenv("TUNE_BASE_ROOT", ROOT / ".runtime" / "bases")).resolve()
    prepared = set()
    for family, (_, revision) in PINNED_BASES.items():
        directory = bases / family
        marker = directory / ".revision"
        if marker.is_file() and marker.read_text() == revision and (directory / "model.safetensors").is_file():
            prepared.add(family)
    neural_tasks = ",".join(name for name, task in TASKS.items() if task["family"] in prepared)
    device = ("gpu" if neural_tasks else "none") if args.device == "auto" else args.device
    if device != "none" and not neural_tasks:
        raise SystemExit("Prepare at least one model family with python -m tune.prefetch first.")
    database = os.getenv("TUNE_DATABASE_URL")
    if not database:
        from pgserver import get_server
        database = get_server(runtime / "postgres").get_uri()
    api = f"http://127.0.0.1:{args.api_port}"
    probe_host = "[::1]" if args.web_host == "::1" else "127.0.0.1"
    web = f"http://{probe_host}:{args.web_port}"
    password = preview_password(runtime, args)
    replicas = [args.api_port + index + 1 for index in range(args.replicas)]
    env = {
        **os.environ, **secrets_for(runtime), "TUNE_DATABASE_URL": database, "TUNE_DEV_AUTH": "1",
        "TUNE_PUBLIC_URL": os.getenv("TUNE_PUBLIC_URL") or web, "TUNE_CONTROL_URL": api, "TUNE_BASE_ROOT": str(bases),
        "TUNE_WORKER_ROOT": str(runtime / "workers"), "TUNE_NEURAL_CPU": "0",
        "TUNE_CPU_TASKS": neural_tasks if device == "cpu" else "",
        "TUNE_GPU_TASKS": neural_tasks if device == "gpu" else "",
        "TUNE_GPU_SERVING_SOCKET": str(runtime / "workers" / "gpu-inference.sock") if device == "gpu" else "",
        "TUNE_SERVING_URLS": ",".join(f"http://127.0.0.1:{port}" for port in replicas),
    }
    processes = {}
    (runtime / "logs").mkdir(exist_ok=True)

    def start(name, command, cwd=ROOT, environment=env):
        with (runtime / "logs" / f"{name}.log").open("ab") as log:
            processes[name] = subprocess.Popen(command, env=environment, cwd=cwd, start_new_session=True,
                                               stdout=log, stderr=subprocess.STDOUT)

    def service(name, module, port):
        start(name, [sys.executable, "-m", "uvicorn", f"{module}:create_app", "--factory",
                     "--host", "127.0.0.1", "--port", str(port), "--no-access-log", "--no-proxy-headers"])

    def worker(lane, number):
        name = f"{lane}-{number}"
        flags = ["--debug"] if args.debug_workers else []
        start(name, [sys.executable, "-m", "tune.worker", lane, "--mode", "native",
                     "--worker-id", name, *flags])

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    def signal_group(process, signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, stop)
    try:
        service("control", "tune.api", args.api_port)
        for index, port in enumerate(replicas, 1):
            service(f"serving-{index}", "tune.serving", port)
        for number in range(1, args.workers + 1):
            worker("cpu", number)
        if device == "gpu":
            worker("gpu", 1)
        if not args.no_ui:
            mode = "preview" if args.preview else "dev"
            web_env = {**os.environ, "TUNE_CONTROL_URL": api, "TUNE_PREVIEW_PASSWORD": password}
            start("web", ["npm", "run", mode, "--", "--host", args.web_host, "--port", str(args.web_port), "--strictPort"],
                  ROOT / "web", web_env)
        (runtime / "processes.json").write_text(json.dumps({name: proc.pid for name, proc in processes.items()}))
        deadline = time.monotonic() + 40
        urls = [f"{api}/healthz", *(f"http://127.0.0.1:{port}/healthz" for port in replicas)]
        if not args.no_ui:
            urls.append(web)
        while urls and not stopping and time.monotonic() < deadline:
            for url in list(urls):
                try:
                    auth = ("finetune", password) if url == web and password else None
                    if httpx.get(url, timeout=1, trust_env=False, auth=auth).is_success:
                        urls.remove(url)
                except httpx.HTTPError:
                    pass
            failed = [name for name, proc in processes.items() if proc.poll() is not None]
            if failed:
                raise SystemExit(f"Startup failed for {', '.join(failed)}. See {runtime / 'logs'}.")
            time.sleep(0.25)
        if stopping:
            return
        if urls:
            raise SystemExit(f"Startup timed out. See {runtime / 'logs'}.")
        ready.write_text(str(os.getpid()), encoding="ascii")
        print(f"Finetune Studio is ready at {api if args.no_ui else web}. Logs are in {runtime / 'logs'}.", flush=True)
        while not stopping and processes["control"].poll() is None and (args.no_ui or processes["web"].poll() is None):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        ready.unlink(missing_ok=True)
        # Leave the control plane up while workers stop their attempts.
        groups = [tuple(name for name in processes if name != "control"), ("control",)]
        for group in groups:
            for name in group:
                if name in processes and processes[name].poll() is None:
                    signal_group(processes[name], signal.SIGTERM)
            for name in group:
                if name not in processes:
                    continue
                proc = processes[name]
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    signal_group(proc, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
