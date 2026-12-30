"""Measure one CPU worker configuration under a fixed GPU and prediction workload."""
import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx

from demo import Demo, prediction


def environment():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                          "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=5)
    return {"gpu": gpu.stdout.strip(), "available_cpu": len(os.sched_getaffinity(0)),
            "ram_mib": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024**2,
            "artifact_disk_free_mib": shutil.disk_usage(Path(__file__).resolve().parent.parent).free // 1024**2}


def prepare(demo):
    task = "tabular-classification"
    cpu = demo.project(task)
    rows = "monthly_usage,plan,target\n" + "".join(
        f"{index},plan-{index % 4},{'active' if index % 11 > 3 else 'inactive'}\n" for index in range(560)
    )
    path = demo.dataset(task, cpu, {"experiment.csv": rows.encode()})
    cpu_version = demo.wait(path, lambda item: item["status"] == "ready")["version"]["id"]
    initial = demo.train(cpu_version)
    job = demo.wait("/v1/jobs/" + initial, lambda item: item["status"] == "succeeded")
    endpoint, key = demo.deploy(cpu, job["model"]["id"])
    return cpu_version, endpoint, key


def gpu_dataset(demo, rows):
    project = demo.project("llm")
    examples = [{"prompt": f"Write a short greeting for customer number {index}.",
                 "response": f"Welcome, customer {index}! We’re glad you’re here."} for index in range(rows)]
    path = demo.dataset("llm", project, {"experiment.jsonl": ("\n".join(map(json.dumps, examples)) + "\n").encode()})
    return demo.wait(path, lambda item: item["status"] == "ready")["version"]["id"]


def wait_for_batch(demo, jobs):
    pending = set(jobs)
    finished = []
    deadline = time.monotonic() + 180
    while pending and time.monotonic() < deadline:
        for job in list(pending):
            run = demo.send("GET", "/v1/jobs/" + job)
            if run["status"] in {"failed", "canceled"}:
                raise RuntimeError(run["error"])
            if run["status"] == "succeeded":
                finished.append(run)
                pending.remove(job)
        if pending:
            time.sleep(0.15)
    if pending:
        raise TimeoutError("The CPU batch did not finish within 180 seconds.")
    return finished


def trial(demo, url, version, gpu_version, endpoint, key, size):
    latencies, errors = [], []
    stop = threading.Event()

    def load():
        with httpx.Client(base_url=url, trust_env=False, timeout=28) as client:
            while not stop.is_set():
                start = time.monotonic()
                try:
                    result = prediction(client, endpoint, key, "tabular-classification")
                    if result["model_version_id"] != endpoint["version_id"]:
                        raise RuntimeError("Prediction returned the wrong model version.")
                    latencies.append((time.monotonic() - start) * 1000)
                except (httpx.HTTPError, RuntimeError) as error:
                    errors.append(type(error).__name__)
                stop.wait(max(0, .75 - (time.monotonic() - start)))

    with httpx.Client(base_url=url, trust_env=False, timeout=28) as client:
        for _ in range(4):
            prediction(client, endpoint, key, "tabular-classification")
    gpu = None
    if gpu_version:
        gpu = demo.train(gpu_version)
        active = demo.wait("/v1/jobs/" + gpu, lambda item: item["status"] == "running")
        if active["lane"] != "gpu":
            raise RuntimeError("The LLM job must be assigned to the GPU lane.")
    with ThreadPoolExecutor(1) as executor:
        load_task = executor.submit(load)
        try:
            start = time.monotonic()
            jobs = [demo.train(version) for _ in range(size)]
            runs = wait_for_batch(demo, jobs)
            duration = time.monotonic() - start
            gpu_covered = demo.send("GET", "/v1/jobs/" + gpu)["status"] == "running" if gpu else None
        finally:
            stop.set()
        load_task.result()
    queue_wait = [(datetime.fromisoformat(run["attempts"][-1]["started_at"]) -
                   datetime.fromisoformat(run["created_at"])).total_seconds() for run in runs]
    p95 = sorted(latencies)[math.ceil(len(latencies) * .95) - 1] if latencies else None
    report = {"batch_seconds": duration, "mean_queue_seconds": statistics.mean(queue_wait),
              "per_job_queue_seconds": queue_wait, "jobs_per_minute": size * 60 / duration,
              "prediction_p95_ms": p95, "predictions": len(latencies), "prediction_errors": errors,
              "gpu_covered_batch": gpu_covered}
    if gpu:
        run = demo.wait("/v1/jobs/" + gpu, lambda item: item["status"] == "succeeded", timeout=1000)
        report["gpu_attempt"] = run["attempts"][0]["stats"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--cpu-workers", type=int, required=True, choices=[1, 2])
    parser.add_argument("--gpu-rows", type=int, default=480, choices=range(6, 601), metavar="6..600")
    parser.add_argument("--batch-size", type=int, default=12, choices=range(3, 17), metavar="3..16")
    parser.add_argument("--cpu-only", action="store_true", help="Measure a separate baseline without GPU co-load.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    demo = Demo(args.url)
    cpu, endpoint, key = prepare(demo)
    gpu = None if args.cpu_only else gpu_dataset(demo, args.gpu_rows)
    hardware = environment() if gpu else {"available_cpu": len(os.sched_getaffinity(0))}
    report = {"cpu_workers": args.cpu_workers, "hardware": hardware, "gpu_preset": "quick" if gpu else None,
              "gpu_rows": args.gpu_rows if gpu else None, "batch_size": args.batch_size, "trials": []}
    for _ in range(3):
        result = trial(demo, args.url, cpu, gpu, endpoint, key, args.batch_size)
        report["trials"].append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    if gpu and not all(item["gpu_covered_batch"] for item in report["trials"]):
        raise SystemExit("The GPU workload ended before a batch completed. Increase --gpu-rows and repeat both configurations.")


if __name__ == "__main__":
    main()
