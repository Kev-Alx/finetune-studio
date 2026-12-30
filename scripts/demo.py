"""Verify the nine API task flows with real training and separate inference clients."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tune.catalog import TASKS
from tune.fixtures import fixture

FEATURES = {
    "tabular-classification": {"monthly_usage": "numeric", "plan": "categorical"},
    "tabular-regression": {"distance_km": "numeric", "zone": "categorical"},
}


class Demo:
    def __init__(self, url):
        self.client = httpx.Client(base_url=url, timeout=30, trust_env=False)
        if secret := os.getenv("TUNE_BROWSER_SESSION"):
            self.client.cookies.set("tune_session", secret)
            session = self.send("GET", "/auth/session")
        else:
            session = self.send("POST", "/auth/local")
        self.client.headers["X-CSRF-Token"] = session["csrf"]

    def send(self, method, path, **kwargs):
        response = self.client.request(method, path, **kwargs)
        if not response.is_success:
            raise RuntimeError(f"{method} {path}: {response.status_code} {response.text[:250]}")
        return response.json() if response.content else None

    def wait(self, path, predicate, timeout=240):
        stop = time.monotonic() + timeout
        while time.monotonic() < stop:
            state = self.send("GET", path)
            if predicate(state):
                return state
            if state.get("status") in {"invalid", "failed", "canceled"}:
                raise RuntimeError(f"{path} ended with {state['status']}: {state.get('error')}")
            time.sleep(0.35)
        raise TimeoutError(path)

    def project(self, task):
        name = TASKS[task]["name"] + " demo " + uuid4().hex[:5]
        return self.send("POST", "/v1/projects", json={"name": name, "task": task})["id"]

    def dataset(self, task, project, files=None):
        path = f"/v1/projects/{project}/datasets"
        if files is None:
            dataset = self.send("POST", path + "/sample")["id"]
        else:
            dataset = self.send("POST", path, json={"name": "Experiment fixture"})["id"]
            for filename, content in files.items():
                self.send("POST", f"/v1/datasets/{dataset}/files", files={"file": (filename, content)})
        path = f"/v1/datasets/{dataset}"
        self.send("POST", path + "/complete", json={"features": FEATURES.get(task, {})})
        return path

    def train(self, dataset_version, key=None):
        return self.send("POST", "/v1/jobs", headers={"Idempotency-Key": key or uuid4().hex},
                         json={"dataset_version_id": dataset_version, "preset_id": "quick"})["job_id"]

    def deploy(self, project, model_id):
        endpoint = self.send("POST", f"/v1/projects/{project}/endpoints",
                             json={"name": "demo", "model_version_id": model_id})
        key = self.send("POST", f"/v1/endpoints/{endpoint['id']}/keys", json={"name": "independent-client", "expires_in_days": 1})
        return endpoint, key


def prediction(client, endpoint, key, task):
    with_image = task == "image-classification"
    data = {"files": {"image": ("example.png", fixture(task)["shape-1.png"], "image/png")}} if with_image else {
        "json": TASKS[task]["example"]}
    response = client.post(f"/v1/endpoints/{endpoint['id']}/predict",
                           headers={"Authorization": f"Bearer {key['secret']}"}, **data)
    response.raise_for_status()
    return response.json()


def verify_prediction(task, received, model_id):
    assert received["model_version_id"] == model_id and received["request_id"].startswith("req_")
    if task.endswith("classification"):
        assert isinstance(received["label"], str) and 0 <= received["score"] <= 1
    elif task.endswith("regression"):
        assert math.isfinite(received["value"])
    elif task == "question-answering":
        context = TASKS[task]["example"]["context"]
        assert received["answer"] == context[received["start"]:received["end"]]
    else:
        assert isinstance(received[{"llm": "response", "translation": "translation", "summarization": "summary"}[task]], str)


def smoke(url, tasks, scheduling):
    demo = Demo(url)
    report = {"tasks": {}, "scheduling": {}}
    projects, datasets, runs = {}, {}, {}
    if scheduling:
        assert set(tasks) == set(TASKS)
        assert demo.wait("/v1/system", lambda item: item["gpu"]["state"] == "ready")["gpu"]
        tasks = ["tabular-classification", "llm", "image-classification", "tabular-regression"] + [
            task for task in tasks if task not in {"tabular-classification", "llm", "image-classification", "tabular-regression"}]
    for task in tasks:
        projects[task] = demo.project(task)
        if task == "llm" and scheduling:
            rows = [{"prompt": f"Write a short greeting for customer {index}.",
                     "response": f"Welcome, customer {index}! We’re glad you're here."} for index in range(96)]
            files = {"examples.jsonl": "".join(json.dumps(row) + "\n" for row in rows).encode()}
        else:
            files = None
        datasets[task] = demo.dataset(task, projects[task], files)
    versions = {task: demo.wait(datasets[task], lambda item: item["status"] == "ready")["version"]["id"] for task in tasks}
    with httpx.Client(base_url=url, timeout=30, trust_env=False) as separate:
        def verify(task):
            job = demo.wait("/v1/jobs/" + runs[task], lambda item: item["status"] == "succeeded", timeout=1000)
            model = job["model"]
            assert math.isfinite(model["metadata"]["metrics"][TASKS[task]["metric"]])
            endpoint, key = demo.deploy(projects[task], model["id"])
            started = time.monotonic()
            unavailable = 0
            while True:
                try:
                    result = prediction(separate, endpoint, key, task)
                    break
                except httpx.HTTPStatusError as error:
                    if error.response.status_code != 503 or unavailable >= 2:
                        raise
                    unavailable += 1
                    time.sleep(1)
            verify_prediction(task, result, model["id"])
            report["tasks"][task] = {
                "project": projects[task], "dataset_version": versions[task], "run": runs[task],
                "endpoint": endpoint["id"], "model_version": model["id"], "metrics": model["metadata"]["metrics"],
                "lane": job["lane"], "stats": job["attempts"][0]["stats"],
                "first_prediction_ms": round((time.monotonic() - started) * 1000, 1),
                "transient_prediction_503s": unavailable,
            }
            print(f"{task}: {job['lane'].upper()} training, metrics {model['metadata']['metrics']}, private prediction passed", flush=True)
            return endpoint, key

        if scheduling:
            task = "tabular-classification"
            runs[task] = demo.train(versions[task])
            endpoint, key = verify(task)
            prediction(separate, endpoint, key, task)
            runs["llm"] = demo.train(versions["llm"])
            running = demo.wait("/v1/jobs/" + runs["llm"], lambda item: item["status"] == "running")
            assert running["lane"] == "gpu"
            for name in ("image-classification", "tabular-regression"):
                runs[name] = demo.train(versions[name])
            waiting = demo.send("GET", "/v1/jobs/" + runs["image-classification"])
            assert waiting["status"] == "queued" and waiting["lane"] == "gpu"
            started = time.monotonic()
            prediction(separate, endpoint, key, task)
            latency = round((time.monotonic() - started) * 1000, 1)
            demo.wait("/v1/jobs/" + runs["tabular-regression"], lambda item: item["status"] == "succeeded")
            parallel = demo.send("GET", "/v1/jobs/" + runs["llm"])["status"] == "running"
            report["scheduling"] = {"image_wait_reason": waiting["wait_reason"], "gpu_run": runs["llm"],
                                    "cpu_completed_while_gpu_active": parallel, "cpu_prediction_ms_while_gpu_active": latency}
            assert parallel, "The CPU training fixture did not finish while the GPU job was active."
            tasks = tasks[1:]
        for task in tasks:
            if task not in runs:
                runs[task] = demo.train(versions[task])
        for task in tasks:
            verify(task)
    demo.client.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--task", action="append", choices=list(TASKS))
    parser.add_argument("--scheduling", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = smoke(args.url, args.task or list(TASKS), args.scheduling)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
