from tune import maintenance, sweeps
from tune.tabular import candidate_predictions, fit

from test_coordination import attempt_url, call, commit, expire, validated, worker


def pair(client, owner, project, kind, name):
    data = {"project_id": project, "kind": kind, "name": name}
    invitation = call(client, "POST", "/v1/devices", 201, owner, json=data)
    body = {"code": invitation["code"], "kind": kind}
    paired = call(client, "POST", "/v1/device-worker/pair", 200, json=body)
    call(client, "POST", "/v1/device-worker/pair", 404, json=body)
    return paired["id"], {"Authorization": "Bearer " + paired["token"]}


def candidate(task, data):
    return {"predictions": candidate_predictions(task, data["features"], data["train"], data["validation"],
                                                 data["strength"], data["seed"], data["labels"])}


def path(attempt):
    return f"/v1/device-worker/jobs/{attempt['job_id']}/{attempt['generation']}"


def submit(client, owner, version, key, use_devices=True):
    return call(client, "POST", "/v1/jobs", 202, {**owner, "Idempotency-Key": key},
                json={"dataset_version_id": version, "preset_id": "balanced",
                      "distributed": True, "use_devices": use_devices})["job_id"]


def finalize_child(client, attempt, auth, result):
    call(client, "POST", attempt_url(attempt) + "/finalize", 200, auth, json={"manifest": [], "result": result})


def test_distributed_candidates_pair_score_recover_and_publish(stack, tmp_path):
    client, state, owners = stack
    owner = owners["alice"]
    project, _, version, dataset = validated(stack, tmp_path)
    other = call(client, "POST", "/v1/projects", 201, owner, json={"name": "Other", "task": dataset["task"]})["id"]
    _, outsider = pair(client, owner, other, "laptop", "Other laptop")
    laptop_id, laptop = pair(client, owner, project, "laptop", "Laptop")
    _, phone = pair(client, owner, project, "browser", "Phone")
    _, tablet = pair(client, owner, project, "browser", "Tablet")
    call(client, "POST", "/v1/devices", 404, owners["bob"], json={"project_id": project, "kind": "browser", "name": "Other user"})
    assert call(client, "POST", "/v1/device-worker/claim", 200, laptop) is None
    assert call(client, "POST", "/v1/device-worker/claim", 200, phone) is None
    assert call(client, "POST", "/v1/device-worker/claim", 200, tablet) is None

    run = submit(client, owner, version, "sweep")
    assert submit(client, owner, version, "sweep") == run
    assert call(client, "POST", "/v1/device-worker/claim", 200, outsider) is None
    remote = call(client, "POST", "/v1/device-worker/claim", 200, laptop)
    assert remote["kind"] == "candidate"
    remote_data = call(client, "GET", path(remote) + "/work", 200, laptop)
    assert "test" not in remote_data and all("target" not in row for row in remote_data["validation"])
    call(client, "GET", path(remote) + "/work", 404, outsider)
    call(client, "POST", "/internal/claim", 401, laptop)
    server = worker(state)
    local = call(client, "POST", "/internal/claim", 200, server)
    assert local["kind"] == "candidate" and local["job_id"] != remote["job_id"]
    call(client, "POST", path(remote) + "/complete", 200, laptop, json={"result": candidate(remote["task"], remote_data)})
    with state.db.transaction() as tx:
        tx.execute("""UPDATE jobs SET ready_at=clock_timestamp()-interval '20 seconds'
                      WHERE parent_job_id=%s AND status='queued'""", (run,))
    for _ in range(2):
        data = {"features": dataset["schema"]["features"], "labels": dataset["schema"]["labels"],
                "train": dataset["partitions"]["train"],
                "validation": dataset["partitions"]["validation"], "strength": local["strength"], "seed": local["preset"]["seed"]}
        finalize_child(client, local, server, candidate(local["task"], data))
        local = call(client, "POST", "/internal/claim", 200, server)
    assert local is None
    maintenance.sweep(state.db, state.settings, state.store)
    scored = call(client, "POST", "/v1/device-worker/claim", 200, phone)
    interrupted = call(client, "POST", "/v1/device-worker/claim", 200, tablet)
    assert scored["kind"] == interrupted["kind"] == "score"
    assert scored["job_id"] != interrupted["job_id"]
    score_input = call(client, "GET", path(scored) + "/work", 200, phone)
    assert set(score_input) == {"expected", "predicted"}
    assert all(type(label) is int for label in score_input["expected"])
    scores = sweeps.score(scored["task"], **score_input)
    call(client, "POST", path(scored) + "/complete", 422, phone, json={"result": {"macro_f1": 77, "accuracy": 77}})
    call(client, "POST", path(scored) + "/complete", 200, phone, json={"result": scores})
    call(client, "POST", path(scored) + "/complete", 200, phone, json={"result": scores})
    expire(state, interrupted["job_id"])
    call(client, "POST", path(interrupted) + "/heartbeat", 409, tablet, json={"progress": 0.4})
    recovered = call(client, "POST", "/internal/claim", 200, server)
    assert recovered["job_id"] == interrupted["job_id"] and recovered["generation"] == 2
    finalize_child(client, recovered, server, sweeps.score(recovered["task"], recovered["expected"], recovered["predicted"]))
    with state.db.transaction() as tx:
        tx.execute("""UPDATE jobs SET ready_at=clock_timestamp()-interval '20 seconds'
                      WHERE parent_job_id=%s AND status='queued'""", (run,))
    remaining = call(client, "POST", "/internal/claim", 200, server)
    finalize_child(client, remaining, server, sweeps.score(remaining["task"], remaining["expected"], remaining["predicted"]))
    maintenance.sweep(state.db, state.settings, state.store)
    final = call(client, "POST", "/internal/claim", 200, server)
    assert final["job_id"] == run and final["kind"] == "training"
    outputs, reference = tmp_path / "final", tmp_path / "reference"
    outputs.mkdir()
    reference.mkdir()
    result = fit(final["task"], dataset, final["preset"], outputs, lambda _: None, final["selection"])
    serial = fit(final["task"], dataset, final["preset"], reference, lambda _: None)
    assert result == serial
    model, payload = commit(client, final, server, outputs, {**result, "task": final["task"]})
    replay = call(client, "POST", attempt_url(final) + "/finalize", 200, server, json=payload)
    assert replay["result_id"] == model
    detail = call(client, "GET", "/v1/jobs/" + run, 200, owner)
    assert detail["model"]["id"] == model and detail["status"] == "succeeded"
    work = {row["id"]: row for row in detail["work"]}
    assert [item["state"] for item in work[interrupted["job_id"]]["attempts"]] == ["lost", "succeeded"]
    assert len(call(client, "GET", f"/v1/projects/{project}", 200, owner)["models"]) == 1
    call(client, "DELETE", f"/v1/devices/{laptop_id}", 404, owners["bob"])
    call(client, "DELETE", f"/v1/devices/{laptop_id}", 204, owner)
    call(client, "POST", "/v1/device-worker/claim", 401, laptop)


def test_cancel_fences_all_children_and_opt_in_is_per_run(stack, tmp_path):
    client, state, owners = stack
    owner = owners["alice"]
    project, _, version, _ = validated(stack, tmp_path)
    _, laptop = pair(client, owner, project, "laptop", "Laptop")
    private = submit(client, owner, version, "private", use_devices=False)
    assert call(client, "POST", "/v1/device-worker/claim", 200, laptop) is None
    call(client, "POST", "/v1/jobs/" + private + "/cancel", 200, owner)

    shared = submit(client, owner, version, "shared")
    attempt = call(client, "POST", "/v1/device-worker/claim", 200, laptop)
    call(client, "POST", "/v1/jobs/" + shared + "/cancel", 200, owner)
    call(client, "GET", path(attempt) + "/work", 409, laptop)
    maintenance.sweep(state.db, state.settings, state.store)
    detail = call(client, "GET", "/v1/jobs/" + shared, 200, owner)
    assert detail["status"] == "canceled" and all(row["status"] == "canceled" for row in detail["work"])
    assert call(client, "POST", "/internal/claim", 200, worker(state)) is None
