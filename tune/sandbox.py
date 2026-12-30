import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from .config import ROOT

GPU_NAME = re.compile(r"tune-gpu-(?:job|req)_[a-f0-9]{32}-\d+\Z")


class RuntimeErrorState(Exception):
    pass


def command(*arguments):
    try:
        return subprocess.run(arguments, check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        raise RuntimeErrorState() from None


class Sandbox:
    def __init__(self, mode, gpu_device, image, worker, threads, memory, debug=False):
        self.mode, self.gpu_device, self.image = mode, gpu_device, image
        self.worker, self.threads, self.memory, self.debug = worker, threads, memory, debug

    def launch(self, attempt, work, bases, check_lease):
        name, gpu = attempt["container_id"], attempt["lane"] == "gpu"
        environment = {
            "OMP_NUM_THREADS": str(self.threads), "MKL_NUM_THREADS": str(self.threads),
            "OPENBLAS_NUM_THREADS": str(self.threads), "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        if self.mode == "docker":
            args = ["docker", "create", "--init", "--name", name, "--label", f"tune.worker={self.worker}",
                    "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                    "--user", f"{os.getuid()}:{os.getgid()}", "--pids-limit", "96", "--cpus", str(self.threads),
                    "--memory", self.memory, "--memory-swap", self.memory, "--stop-timeout", "3",
                    "--log-driver=local", "--log-opt", "max-size=1m", "--log-opt", "max-file=1",
                    "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=768m,mode=1777",
                    "--mount", f"type=bind,src={work / 'input'},dst=/input,readonly",
                    "--mount", f"type=bind,src={work / 'output'},dst=/output",
                    "--mount", f"type=bind,src={bases},dst=/models,readonly"]
            if gpu:
                args += ["--gpus", f"device={self.gpu_device}", "--label", "tune.gpu=1"]
            for key, value in {**environment, "HOME": "/tmp"}.items():
                args += ["--env", f"{key}={value}"]
            args += [self.image, "python", "-m", "tune.runner", "/input/request.json", "/input/files", "/output", "/models"]
            command(*args)
            try:
                check_lease()
            except Exception:
                self.remove(name)
                raise
            args = ["docker", "start", "--attach", name]
            env = None
        else:
            args = [sys.executable, "-m", "tune.runner", str(work / "input" / "request.json"),
                    str(work / "input" / "files"), str(work / "output"), str(bases)]
            env = {**environment, "PATH": os.defpath, "PYTHONPATH": str(ROOT), "HOME": str(work),
                   "CUDA_VISIBLE_DEVICES": self.gpu_device if gpu else "", "TUNE_SUPERVISOR_PID": str(os.getpid())}
            if self.debug:
                env["TUNE_RUNNER_DEBUG"] = "1"
        return subprocess.Popen(args, env=env, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=None if self.debug else subprocess.DEVNULL,
                                stderr=None if self.debug else subprocess.DEVNULL)

    def containers(self, label):
        if self.mode == "native":
            return []
        return command("docker", "ps", "-a", "--filter", f"label={label}", "--format", "{{.Names}}").splitlines()

    def remove(self, name):
        if self.mode == "docker":
            # Exact name match prevents unrelated containers from being affected.
            if name in command("docker", "ps", "-a", "--filter", f"name=^/{name}$",
                               "--format", "{{.Names}}").splitlines():
                try:
                    command("docker", "rm", "-f", name)
                except RuntimeErrorState:
                    if name in command("docker", "ps", "-a", "--filter", f"name=^/{name}$",
                                       "--format", "{{.Names}}").splitlines():
                        raise

    def stop(self, process, name):
        try:
            self.remove(name)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)

    def free_gpu(self):
        if not shutil.which("nvidia-smi"):
            raise RuntimeErrorState()
        processes = command("nvidia-smi", "-i", self.gpu_device, "--query-compute-apps=pid",
                            "--format=csv,noheader,nounits")
        return not processes

    def clean_gpu(self, tracked):
        names = self.containers("tune.gpu=1")
        if tracked:
            names.append(tracked)
        for name in set(names):
            if not GPU_NAME.fullmatch(name):
                raise RuntimeErrorState()
            self.remove(name)
