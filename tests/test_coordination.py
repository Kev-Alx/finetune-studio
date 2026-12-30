import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx

from tune import maintenance
from tune.config import MAX_FILE
from tune.data import validate
from tune.store import checksum
from tune.tabular import fit


def call(client, method, path, status, headers=None, **kwargs):
    response = client.request(method, path, headers=headers, **kwargs)
    assert response.status_code == status, response.text
    return response.json() if response.content else None


def worker(state, name="cpu-1", lane="cpu"):
    return {"Authorization": f"Bearer {getattr(state.settings, lane + '_token')}", "X-Worker-ID": name}


def attempt_url(attempt):
    return f"/internal/jobs/{attempt['job_id']}/attempts/{attempt['generation']}"


def commit(client, attempt, credentials, folder, result):
    base, manifest = attempt_url(attempt), []
    for file in folder.iterdir():
        entry = {"name": file.name, "size": file.stat().st_size, "digest": checksum(file)}
        call(client, "PUT", base + "/artifacts/" + file.name, 200, credentials, content=file.read_bytes())
        manifest.append(entry)
    request = {"manifest": manifest, "result": result}
    return call(client, "POST", base + "/finalize", 200, credentials, json=request)["result_id"], request


def validated(stack, temp, task="tabular-classification"):
    client, state, owners = stack
    alice = owners["alice"]
    project = call(client, "POST", "/v1/projects", 201, alice, json={"name": "Project", "task": task})["id"]
    sample = call(client, "POST", f"/v1/projects/{project}/datasets/sample", 201, alice)["id"]
    path = f"/v1/datasets/{sample}"
    features = {"monthly_usage": "numeric", "plan": "categorical"} if task.startswith("tabular") else {}
    call(client, "POST", path + "/complete", 202, alice, json={"features": features})
    auth = worker(state)
    attempt = call(client, "POST", "/internal/claim", 200, auth)
    assert attempt["kind"] == "validation"
    raw, output = temp / "raw", temp / "validated"
    raw.mkdir()
    output.mkdir()
    for entry in attempt["inputs"]:
        response = client.get(attempt_url(attempt) + "/inputs/" + entry["name"], headers=auth)
        assert response.status_code == 200
        (raw / entry["name"]).write_bytes(response.content)
    result = validate(raw, output, state.settings.base_root, task, attempt["config"])
    version, _ = commit(client, attempt, auth, output, result)
    assert call(client, "GET", path, 200, alice)["version"]["id"] == version
    return project, path, version, json.loads((output / "dataset.json").read_bytes())


def submit(stack, version, key, preset="quick", status=202):
    client, _, owners = stack
    return call(client, "POST", "/v1/jobs", status, {**owners["alice"], "Idempotency-Key": key},
                json={"dataset_version_id": version, "preset_id": preset})


def expire(state, job):
    with state.db.transaction() as tx:
        tx.execute("UPDATE jobs SET lease_until=clock_timestamp()-interval '1 second' WHERE id=%s", (job,))
    maintenance.sweep(state.db, state.settings, state.store)


def register(client, auth, attempt, folder, document):
    folder.mkdir()
    result = fit(document["task"], document, attempt["preset"], folder, lambda _: None)
    return commit(client, attempt, auth, folder, {**result, "task": document["task"]})


def test_recovery_fences_old_generation_and_deduplicates(stack, tmp_path):
    client, state, owners = stack
    project, _, version, document = validated(stack, tmp_path)
    job = submit(stack, version, "original")["job_id"]
    assert submit(stack, version, "original")["job_id"] == job
    submit(stack, version, "original", "standard", status=409)
    credentials = [worker(state), worker(state, "cpu-2")]
    with ThreadPoolExecutor(2) as pool:
        claims = list(pool.map(lambda auth: call(client, "POST", "/internal/claim", 200, auth), credentials))
    assert sum(bool(claim) for claim in claims) == 1
    active = 0 if claims[0] else 1
    original, replacement = credentials[active], credentials[1 - active]
    stale = claims[active]
    expire(state, job)
    current = call(client, "POST", "/internal/claim", 200, replacement)
    assert current["job_id"] == job and current["generation"] == 2
    call(client, "POST", attempt_url(stale) + "/heartbeat", 409, original, json={"progress": 0.8})
    model, payload = register(client, replacement, current, tmp_path / "attempt", document)
    call(client, "POST", attempt_url(stale) + "/finalize", 409, original, json=payload)
    assert call(client, "POST", attempt_url(current) + "/finalize", 200, replacement, json=payload)["result_id"] == model
    assert call(client, "POST", f"/v1/jobs/{job}/cancel", 200, owners["alice"])["status"] == "succeeded"
    models = call(client, "GET", f"/v1/projects/{project}", 200, owners["alice"])["models"]
    assert [row["id"] for row in models] == [model]


def test_gpu_waits_for_drain_and_retries_three_times(stack, tmp_path):
    client, state, owners = stack
    _, _, version, _ = validated(stack, tmp_path, "text-classification")
    one = submit(stack, version, "gpu-one")["job_id"]
    two = submit(stack, version, "gpu-two")["job_id"]
    auth = worker(state, "gpu-1", "gpu")
    report = "/internal/gpu"
    assert call(client, "POST", "/internal/claim", 200, auth) is None
    call(client, "POST", report, 200, auth, json={"state": "ready", "reason": "available"})
    prediction = {"state": "serving", "reason": "prediction", "container_id": "tune-gpu-req_" + "a" * 32 + "-1"}
    call(client, "POST", report, 409, auth, json=prediction)
    first = call(client, "POST", "/internal/claim", 200, auth)
    assert first["job_id"] == one and one in first["container_id"]
    call(client, "POST", f"/v1/jobs/{one}/cancel", 200, owners["alice"])
    maintenance.sweep(state.db, state.settings, state.store)
    slot = call(client, "GET", report, 200, auth)
    assert slot["state"] == "draining" and slot["container_id"] == first["container_id"]
    assert call(client, "POST", "/internal/claim", 200, auth) is None
    for generation in range(1, 4):
        call(client, "POST", report, 200, auth, json={"state": "ready", "reason": "available"})
        running = call(client, "POST", "/internal/claim", 200, auth)
        assert running["job_id"] == two and running["generation"] == generation
        expire(state, two)
    assert call(client, "GET", f"/v1/jobs/{two}", 200, owners["alice"])["status"] == "failed"
    call(client, "POST", report, 200, auth, json={"state": "ready", "reason": "available"})
    call(client, "POST", report, 200, auth, json=prediction)
    assert call(client, "GET", report, 200, auth)["container_id"] == prediction["container_id"]
    submit(stack, version, "gpu-after-inference", preset="balanced")
    assert call(client, "POST", "/internal/claim", 200, auth) is None
    call(client, "POST", report, 200, auth, json={"state": "ready", "reason": "available"})
    assert call(client, "POST", "/internal/claim", 200, auth)["preset"]["name"] == "Balanced"


def test_projects_upload_limits_scoped_keys_and_revocation(stack, tmp_path):
    client, state, owners = stack
    alice, bob = owners["alice"], owners["bob"]
    project, path, version, document = validated(stack, tmp_path)
    submit(stack, version, "train")
    auth = worker(state)
    model, _ = register(client, auth, call(client, "POST", "/internal/claim", 200, auth), tmp_path / "train", document)
    call(client, "GET", f"/v1/projects/{project}", 404, bob)
    call(client, "GET", path, 404, bob)
    call(client, "GET", f"/v1/models/{model}/files/pipeline.skops", 404, bob)
    publish = f"/v1/projects/{project}/endpoints"
    call(client, "POST", publish, 404, bob, json={"name": "cross-project", "model_version_id": model})
    drafts = f"/v1/projects/{project}/datasets"
    call(client, "POST", drafts, 403, {"Cookie": alice["Cookie"]}, json={"name": "CSRF"})
    draft = call(client, "POST", drafts, 201, alice, json={"name": "Limits"})["id"]
    call(client, "POST", f"/v1/datasets/{draft}/files", 415, alice, files={"file": ("archive.zip", b"data")})
    call(client, "POST", f"/v1/datasets/{draft}/files", 413, alice, files={"file": ("large.csv", b"x" * (MAX_FILE + 1))})
    endpoints = [call(client, "POST", publish, 201, alice, json={"name": name, "model_version_id": model})["id"]
                 for name in ("one", "two")]
    key = call(client, "POST", f"/v1/endpoints/{endpoints[0]}/keys", 201, alice, json={"name": "key"})
    bearer = {"Authorization": "Bearer " + key["secret"]}
    call(client, "POST", f"/v1/endpoints/{endpoints[1]}/predict", 401, bearer, json={"features": {}})
    call(client, "DELETE", f"/v1/keys/{key['id']}", 404, bob)
    with state.db.transaction() as tx:
        tx.execute("INSERT INTO prediction_limits(actor,requests) VALUES (%s,120)", (key["id"],))
    predict = f"/v1/endpoints/{endpoints[0]}/predict"
    call(client, "POST", predict, 429, bearer, json={"features": {}})
    call(client, "DELETE", f"/v1/keys/{key['id']}", 204, alice)
    call(client, "POST", predict, 401, bearer, json={"features": {}})
    call(client, "DELETE", f"/v1/projects/{project}", 202, alice)
    call(client, "GET", path, 404, alice)
    with state.db.transaction() as tx:
        tx.execute("UPDATE projects SET deleted_at=clock_timestamp()-interval '3 minutes' WHERE id=%s", (project,))
        assert tx.execute("SELECT count(*) AS count FROM audit_log WHERE project_id=%s", (project,)).fetchone()["count"] >= 8
    maintenance.sweep(state.db, state.settings, state.store, collect=True)
    assert not list((state.store.root / project).glob("**/*"))


def test_admitted_request_keeps_snapshot_during_switch_and_replica_failure(stack, tmp_path, monkeypatch):
    client, state, owners = stack
    alice = owners["alice"]
    project, _, data_version, document = validated(stack, tmp_path)
    auth = worker(state)
    versions = []
    for key in ("first", "second"):
        submit(stack, data_version, key)
        current = call(client, "POST", "/internal/claim", 200, auth)
        versions.append(register(client, auth, current, tmp_path / key, document)[0])
    first, second = versions
    endpoint = call(client, "POST", f"/v1/projects/{project}/endpoints", 201, alice,
                    json={"name": "endpoint", "model_version_id": first})["id"]
    key = call(client, "POST", f"/v1/endpoints/{endpoint}/keys", 201, alice, json={"name": "key"})
    bearer = {"Authorization": "Bearer " + key["secret"]}
    entered, release = Event(), Event()
    replicas = set()

    async def replica(url, json, headers):
        replicas.add(url)
        if "replica-a" in url:
            raise httpx.ConnectError("Stopped replica")
        if not entered.is_set():
            entered.set()
            await asyncio.to_thread(release.wait, 6)
        return httpx.Response(200, json={"label": "active", "score": 0.7})

    monkeypatch.setattr(state.http, "post", replica)
    path = f"/v1/endpoints/{endpoint}"
    with ThreadPoolExecutor(1) as pool:
        prediction = pool.submit(call, client, "POST", path + "/predict", 200, bearer, json={"features": {}})
        try:
            assert entered.wait(5)
            switch = {"model_version_id": second, "expected_revision": 1}
            assert call(client, "PUT", path + "/version", 200, alice, json=switch)["revision"] == 2
            call(client, "PUT", path + "/version", 409, alice, json=switch)
        finally:
            release.set()
        assert prediction.result(timeout=10)["model_version_id"] == first
    assert call(client, "POST", path + "/predict", 200, bearer, json={"features": {}})["model_version_id"] == second
    call(client, "PUT", path + "/version", 200, alice, json={"model_version_id": first, "expected_revision": 2})
    assert call(client, "POST", path + "/predict", 200, bearer, json={"features": {}})["model_version_id"] == first
    assert len(replicas) == 2
