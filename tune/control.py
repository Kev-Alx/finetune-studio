import hashlib
import io
import json
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Header, HTTPException, Request, Response, UploadFile
from psycopg.types.json import Jsonb

from . import queue, sweeps
from .auth import session
from .catalog import SCHEMA_VERSION, TASKS, catalog, lane_for, resolved_preset
from .config import MAX_DATASET, MAX_FILE, MAX_IMAGE, MAX_UPLOADS
from .contracts import Mapping, NewDataset, NewJob, NewProject
from .db import account_lock, audit, new_id
from .fixtures import fixture
from .internal import object_response
from .store import SizeLimit, valid_filename

router = APIRouter(prefix="/v1")
UPLOAD_QUERY = "SELECT name,object_key,size,digest FROM uploads WHERE dataset_id=%s ORDER BY name"


def project_for(tx, project_id, owner, lock=False):
    row = tx.execute("SELECT * FROM projects WHERE id=%s AND owner=%s AND deleted_at IS NULL"
                     + (" FOR UPDATE" if lock else ""), (project_id, owner)).fetchone()
    if not row:
        raise HTTPException(404, "Project not found.")
    return row


def dataset_for(tx, dataset_id, owner, lock=False):
    row = tx.execute("""SELECT d.*,p.task,p.owner FROM datasets d JOIN projects p ON p.id=d.project_id
                        WHERE d.id=%s AND p.owner=%s AND p.deleted_at IS NULL"""
                     + (" FOR UPDATE OF d" if lock else ""), (dataset_id, owner)).fetchone()
    if not row:
        raise HTTPException(404, "Dataset not found.")
    return row


def owned_job(tx, job_id, owner, lock=False):
    row = tx.execute("""SELECT j.*,p.name AS project_name,p.task FROM jobs j JOIN projects p ON p.id=j.project_id
                        WHERE j.id=%s AND p.owner=%s AND p.deleted_at IS NULL AND j.parent_job_id IS NULL"""
                     + (" FOR UPDATE OF j" if lock else ""), (job_id, owner)).fetchone()
    if not row:
        raise HTTPException(404, "Run not found.")
    return row


def job_summary(job):
    fields = ("id", "project_id", "project_name", "task", "dataset_id", "dataset_version_id", "kind", "status",
              "lane", "generation", "progress", "error", "result_id", "created_at", "updated_at", "completed_at")
    return {**{key: job[key] for key in fields if key in job}, "preset": job["request"].get("preset")}


@router.get("/tasks")
def tasks(request: Request):
    return catalog(request.app.state.settings)


@router.get("/tasks/{task}/template")
def template(task: str):
    if task not in TASKS:
        raise HTTPException(404, "Task not found.")
    name, content = next(iter(fixture(task, template=True).items()))
    return Response(content, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/projects")
def projects(request: Request):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        return tx.execute("""SELECT p.id,p.name,p.task,p.created_at,
                                    (SELECT count(*) FROM datasets d WHERE d.project_id=p.id) AS datasets,
                                    (SELECT count(*) FROM jobs j WHERE j.project_id=p.id AND j.kind='training') AS runs,
                                    (SELECT count(*) FROM endpoints e WHERE e.project_id=p.id) AS endpoints
                             FROM projects p WHERE p.owner=%s AND p.deleted_at IS NULL ORDER BY p.created_at DESC""",
                          (owner,)).fetchall()


@router.post("/projects", status_code=201)
def new_project(request: Request, body: NewProject):
    owner = session(request, csrf=True)["owner"]
    if body.task not in TASKS:
        raise HTTPException(422, "Choose a supported task.")
    with request.app.state.db.transaction() as tx:
        account_lock(tx, owner)
        count = tx.execute("SELECT count(*) AS count FROM projects WHERE owner=%s AND deleted_at IS NULL",
                           (owner,)).fetchone()["count"]
        if count >= 24:
            raise HTTPException(429, "Your account has reached its project limit.")
        row = tx.execute("INSERT INTO projects(id,owner,name,task) VALUES (%s,%s,%s,%s) RETURNING id,name,task,created_at",
                         (new_id("prj"), owner, body.name, body.task)).fetchone()
        audit(tx, owner, "project.created", row["id"], row["id"])
    return row


@router.get("/projects/{project_id}")
def project(request: Request, project_id: str):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        row = project_for(tx, project_id, owner)
        datasets = tx.execute("""SELECT d.id,d.name,d.status,d.created_at,v.id AS version_id,v.summary
                                 FROM datasets d LEFT JOIN dataset_versions v ON v.dataset_id=d.id
                                 WHERE d.project_id=%s ORDER BY d.created_at DESC LIMIT 100""", (project_id,)).fetchall()
        jobs = tx.execute("SELECT * FROM jobs WHERE project_id=%s AND kind='training' ORDER BY created_at DESC LIMIT 100",
                          (project_id,)).fetchall()
        models = tx.execute("""SELECT id,job_id,task,metadata->'metrics' AS metrics,created_at
                               FROM model_versions WHERE project_id=%s ORDER BY created_at DESC LIMIT 100""",
                            (project_id,)).fetchall()
        endpoints = tx.execute("SELECT * FROM endpoints WHERE project_id=%s ORDER BY created_at DESC", (project_id,)).fetchall()
    return {"id": row["id"], "name": row["name"], "task": row["task"], "created_at": row["created_at"],
            "datasets": datasets, "jobs": [job_summary(job) for job in jobs], "models": models, "endpoints": endpoints}


@router.delete("/projects/{project_id}", status_code=202)
def remove_project(request: Request, project_id: str):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        account_lock(tx, owner)
        project_for(tx, project_id, owner, lock=True)
        tx.execute("UPDATE projects SET deleted_at=clock_timestamp() WHERE id=%s", (project_id,))
        jobs = tx.execute("SELECT * FROM jobs WHERE project_id=%s AND parent_job_id IS NULL AND status IN ('queued','running') ORDER BY id FOR UPDATE",
                          (project_id,)).fetchall()
        for row in jobs:
            queue.cancel(tx, row, "The project was deleted.", owner)
        tx.execute("""UPDATE inference_keys SET revoked_at=clock_timestamp()
                      WHERE revoked_at IS NULL AND endpoint_id IN (SELECT id FROM endpoints WHERE project_id=%s)""",
                   (project_id,))
        audit(tx, owner, "project.deleted", project_id, project_id)
    return {"status": "deleting"}


def make_dataset(tx, project_id, owner, name):
    count = tx.execute("SELECT count(*) AS count FROM datasets WHERE project_id=%s", (project_id,)).fetchone()["count"]
    if count >= 100:
        raise HTTPException(429, "The project has reached its dataset limit.")
    row = tx.execute("INSERT INTO datasets(id,project_id,name) VALUES (%s,%s,%s) RETURNING id,name,status,revision",
                     (new_id("data"), project_id, name)).fetchone()
    audit(tx, owner, "dataset.created", project_id, row["id"])
    return row


@router.post("/projects/{project_id}/datasets", status_code=201)
def new_dataset(request: Request, project_id: str, body: NewDataset):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        project_for(tx, project_id, owner, lock=True)
        return make_dataset(tx, project_id, owner, body.name)


def save_upload(tx, state, dataset, name, source, added):
    if not valid_filename(name):
        raise HTTPException(422, "Use a filename without path separators, up to 180 UTF-8 bytes.")
    suffix = Path(name).suffix.lower().removeprefix(".")
    is_image = dataset["task"] == "image-classification" and suffix in {"jpeg", "jpg", "png"}
    if not is_image and suffix not in TASKS[dataset["task"]]["formats"]:
        raise HTTPException(415, "Choose a supported dataset file format.")
    files = tx.execute(UPLOAD_QUERY, (dataset["id"],)).fetchall()
    if any(file["name"] == name for file in files):
        raise HTTPException(409, "A file with that name is already uploaded.")
    if not is_image and any(Path(file["name"]).suffix.lower().removeprefix(".") in TASKS[dataset["task"]]["formats"]
                            for file in files):
        raise HTTPException(409, "This dataset already has a data file.")
    if len(files) >= MAX_UPLOADS or sum(file["size"] for file in files) >= MAX_DATASET:
        raise HTTPException(413, "This dataset has reached its upload limit.")
    upload_id = new_id("file")
    key = f"{dataset['project_id']}/uploads/{dataset['id']}/{upload_id}"
    try:
        item = state.store.save(key, source, min(MAX_DATASET - sum(file["size"] for file in files),
                                               MAX_IMAGE if is_image else MAX_FILE))
    except SizeLimit as exc:
        raise HTTPException(413, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    added.append(key)
    queue.reserve_storage(tx, dataset["owner"], dataset["project_id"], item["size"])
    tx.execute("INSERT INTO uploads(id,project_id,dataset_id,name,object_key,size,digest) VALUES (%s,%s,%s,%s,%s,%s,%s)",
               (upload_id, dataset["project_id"], dataset["id"], name, key, item["size"], item["digest"]))
    tx.execute("UPDATE datasets SET revision=revision+1,preview=NULL,preview_revision=NULL,preview_job_id=NULL,error=NULL WHERE id=%s",
               (dataset["id"],))
    return {"id": upload_id, "name": name, "size": item["size"]}


@router.post("/projects/{project_id}/datasets/sample", status_code=201)
def sample_dataset(request: Request, project_id: str):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    added = []
    try:
        with state.db.transaction() as tx:
            account_lock(tx, owner)
            project = project_for(tx, project_id, owner, lock=True)
            row = make_dataset(tx, project_id, owner, "Sample dataset")
            dataset = {**row, "owner": owner, "project_id": project_id, "task": project["task"]}
            for name, content in fixture(project["task"]).items():
                save_upload(tx, state, dataset, name, io.BytesIO(content), added)
    except Exception:
        for key in added:
            state.store.delete(key)
        raise
    return row


@router.post("/datasets/{dataset_id}/files", status_code=201)
def upload(request: Request, dataset_id: str, file: Annotated[UploadFile, File()]):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    added = []
    try:
        with state.db.transaction() as tx:
            account_lock(tx, owner)
            dataset = dataset_for(tx, dataset_id, owner, lock=True)
            if dataset["status"] != "draft":
                raise HTTPException(409, "The upload manifest has already been frozen.")
            return save_upload(tx, state, dataset, file.filename, file.file, added)
    except Exception:
        for key in added:
            state.store.delete(key)
        raise


@router.delete("/datasets/{dataset_id}/files/{file_id}", status_code=204)
def remove_upload(request: Request, dataset_id: str, file_id: str):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        dataset = dataset_for(tx, dataset_id, owner, lock=True)
        if dataset["status"] != "draft":
            raise HTTPException(409, "The upload manifest has already been frozen.")
        row = tx.execute("SELECT object_key FROM uploads WHERE id=%s AND dataset_id=%s",
                         (file_id, dataset_id)).fetchone()
        if not row:
            raise HTTPException(404, "File not found.")
        previewing = tx.execute("""SELECT 1 FROM jobs WHERE dataset_id=%s AND status IN ('queued','running')
                                   AND request->'inputs' @> %s LIMIT 1""",
                                (dataset_id, Jsonb([{"object_key": row["object_key"]}]))).fetchone()
        if previewing:
            raise HTTPException(409, "Wait for the preview attempt to finish before removing this file.")
        tx.execute("DELETE FROM uploads WHERE id=%s", (file_id,))
        tx.execute("UPDATE datasets SET revision=revision+1,preview=NULL,preview_revision=NULL,preview_job_id=NULL,error=NULL WHERE id=%s",
                   (dataset_id,))
    state.store.delete(row["object_key"])
    return Response(status_code=204)


def dataset_job(request, dataset_id, config):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        account_lock(tx, owner)
        dataset = dataset_for(tx, dataset_id, owner, lock=True)
        is_validation = config is not None
        if is_validation and dataset["validation_job_id"]:
            return {"job_id": dataset["validation_job_id"]}
        if dataset["status"] != "draft":
            raise HTTPException(409, "This dataset is no longer a draft.")
        files = tx.execute(UPLOAD_QUERY, (dataset_id,)).fetchall()
        if not any(Path(file["name"]).suffix.lower().removeprefix(".") in TASKS[dataset["task"]]["formats"] for file in files):
            raise HTTPException(422, "Upload the data file before continuing.")
        project = project_for(tx, dataset["project_id"], owner)
        inputs = {"task": dataset["task"], "inputs": files, "schema_version": SCHEMA_VERSION, "revision": dataset["revision"]}
        if not is_validation:
            existing = tx.execute("SELECT status FROM jobs WHERE id=%s", (dataset["preview_job_id"],)).fetchone()
            if existing and existing["status"] in {"queued", "running", "succeeded"}:
                return {"job_id": dataset["preview_job_id"]}
            job = queue.submit(tx, project, dataset_id, "preview", "cpu", inputs)
            tx.execute("UPDATE datasets SET preview_job_id=%s,error=NULL WHERE id=%s", (job, dataset_id))
        else:
            fields = TASKS[dataset["task"]]["fields"]
            mapping = config.mapping or {field: field for field in fields}
            if set(mapping) != set(fields) or len(set(mapping.values())) != len(fields):
                raise HTTPException(422, "Map every required field to a different column.")
            if dataset["task"].startswith("tabular") != bool(config.features):
                raise HTTPException(422, "Declare feature types for tabular tasks.")
            inputs["config"] = {"mapping": mapping, "features": config.features}
            job = queue.submit(tx, project, dataset_id, "validation", "cpu", inputs)
            tx.execute("UPDATE datasets SET validation_job_id=%s,config=%s,status='validating',error=NULL WHERE id=%s",
                       (job, Jsonb(inputs["config"]), dataset_id))
    return {"job_id": job}


@router.post("/datasets/{dataset_id}/preview", status_code=202)
def preview(request: Request, dataset_id: str):
    return dataset_job(request, dataset_id, None)


@router.post("/datasets/{dataset_id}/complete", status_code=202)
def complete(request: Request, dataset_id: str, body: Mapping):
    return dataset_job(request, dataset_id, body)


@router.get("/datasets/{dataset_id}")
def dataset(request: Request, dataset_id: str):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        row = dataset_for(tx, dataset_id, owner)
        version = tx.execute("SELECT id,summary,created_at FROM dataset_versions WHERE dataset_id=%s", (dataset_id,)).fetchone()
        files = tx.execute("SELECT id,name,size FROM uploads WHERE dataset_id=%s ORDER BY name", (dataset_id,)).fetchall()
        preview_job = tx.execute("SELECT status FROM jobs WHERE id=%s", (row["preview_job_id"],)).fetchone()
    return {**{key: row[key] for key in ("id", "project_id", "name", "task", "status", "revision", "error",
                                       "preview", "config", "validation_job_id", "created_at")},
            "version": version, "files": files, "preview_status": preview_job["status"] if preview_job else None}


@router.post("/jobs", status_code=202)
def train(request: Request, body: NewJob, idempotency_key: Annotated[str, Header(min_length=1, max_length=100)]):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    fingerprint = hashlib.sha256(json.dumps(body.model_dump(exclude_defaults=True), sort_keys=True).encode()).hexdigest()
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        version = tx.execute("""SELECT v.*,p.task,p.owner FROM dataset_versions v JOIN projects p ON p.id=v.project_id
                                WHERE v.id=%s AND p.owner=%s AND p.deleted_at IS NULL""",
                             (body.dataset_version_id, owner)).fetchone()
        if not version:
            raise HTTPException(404, "Validated dataset version not found.")
        project_id = version["project_id"]
        prior = tx.execute("SELECT id,request_hash FROM jobs WHERE project_id=%s AND idempotency_key=%s",
                           (project_id, idempotency_key)).fetchone()
        if prior:
            if prior["request_hash"] != fingerprint:
                raise HTTPException(409, "This idempotency key is already paired with a different training request.")
            return {"job_id": prior["id"]}
        task = version["task"]
        lane = lane_for(task, state.settings)
        if lane is None:
            raise HTTPException(409, "The operator has not qualified a compute preset for this task yet.")
        if task == "llm" and body.preset_id not in {"quick", "standard"}:
            raise HTTPException(422, "LLM fine-tuning uses the Quick preset.")
        preset = resolved_preset(task, body.preset_id, lane, state.settings.gpu_precision)
        if version["summary"]["row_count"] > preset["row_limit"]:
            raise HTTPException(422, "This dataset exceeds the selected preset’s row limit.")
        inputs = {"task": task, "inputs": version["manifest"], "dataset": version["summary"], "preset": preset}
        if body.distributed and (not task.startswith("tabular-") or preset.get("trials", 1) < 3):
            raise HTTPException(422, "Distributed candidates require a Balanced or Performance tabular run.")
        if body.use_devices and not body.distributed:
            raise HTTPException(422, "Paired devices require distributed candidates.")
        request_data = {**inputs, "collecting": True, "use_devices": body.use_devices} if body.distributed else inputs
        job_id = queue.submit(tx, {"id": project_id, "owner": owner}, version["dataset_id"], "training", lane,
                              request_data, version=version["id"], idem=idempotency_key, fingerprint=fingerprint)
        if body.distributed:
            sweeps.submit_candidates(tx, job_id, project_id, version["dataset_id"], version["id"], inputs, body.use_devices)
    return {"job_id": job_id}


@router.get("/jobs")
def jobs(request: Request):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        rows = tx.execute("""SELECT j.*,p.name AS project_name,p.task FROM jobs j JOIN projects p ON p.id=j.project_id
                             WHERE p.owner=%s AND p.deleted_at IS NULL AND j.kind='training'
                             ORDER BY j.created_at DESC LIMIT 100""", (owner,)).fetchall()
    return [job_summary(row) for row in rows]


@router.get("/jobs/{job_id}")
def job(request: Request, job_id: str):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        row = owned_job(tx, job_id, owner)
        attempts = tx.execute("""SELECT generation,state,started_at,ended_at,error,stats FROM attempts
                                 WHERE job_id=%s ORDER BY generation DESC""", (job_id,)).fetchall()
        events = tx.execute("SELECT state,message,at FROM job_events WHERE job_id=%s ORDER BY id DESC", (job_id,)).fetchall()
        model = tx.execute("SELECT id,metadata,created_at FROM model_versions WHERE job_id=%s", (job_id,)).fetchone()
        work = sweeps.history(tx, job_id)
        wait_reason = None
        if row["status"] == "queued":
            wait_reason = f"Waiting for a {row['lane'].upper()} worker."
            if row["request"].get("collecting"):
                wait_reason = "Collecting candidate fits and validation scores."
            elif tx.execute("SELECT %s > clock_timestamp() AS backoff", (row["ready_at"],)).fetchone()["backoff"]:
                wait_reason = "Waiting for the retry backoff."
            elif row["lane"] == "gpu":
                slot = tx.execute("SELECT state,reason FROM gpu_slot WHERE id=0").fetchone()
                if slot["state"] != "ready":
                    wait_reason = slot["reason"] + "."
    return {**job_summary(row), "wait_reason": wait_reason, "attempts": attempts, "events": events, "model": model, "work": work}


@router.post("/jobs/{job_id}/cancel")
def cancel(request: Request, job_id: str):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        row = owned_job(tx, job_id, owner, lock=True)
        return {"status": queue.cancel(tx, row, actor=owner)}


@router.get("/models/{version_id}/files/{name}")
def model_file(request: Request, version_id: str, name: str):
    owner = session(request)["owner"]
    state = request.app.state
    with state.db.transaction() as tx:
        model = tx.execute("""SELECT m.manifest FROM model_versions m JOIN projects p ON p.id=m.project_id
                              WHERE m.id=%s AND p.owner=%s AND p.deleted_at IS NULL""", (version_id, owner)).fetchone()
    entry = next((file for file in model["manifest"] if file["name"] == name), None) if model else None
    if not entry:
        raise HTTPException(404, "Model file not found.")
    response = object_response(state, entry)
    response.headers["Content-Disposition"] = f'attachment; filename="{entry["name"]}"'
    return response


@router.get("/system")
def system(request: Request):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        gpu = tx.execute("""SELECT state,reason FROM gpu_slot WHERE id=0""").fetchone()
        counts = tx.execute("""SELECT j.lane,j.status,count(*) AS count FROM jobs j JOIN projects p ON p.id=j.project_id
                               WHERE p.owner=%s AND p.deleted_at IS NULL AND j.status IN ('queued','running')
                               GROUP BY j.lane,j.status""", (owner,)).fetchall()
    return {"gpu": gpu, "counts": counts}
