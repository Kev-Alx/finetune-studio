import hashlib
import json
import os
import zipfile

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from psycopg.types.json import Jsonb
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from . import queue, sweeps
from .artifacts import allowed_file, check_manifest, verify_file, verify_result
from .auth import serving_auth, worker_auth
from .catalog import PINNED_BASES, TASKS
from .config import MAX_ARTIFACT_FILE, MIB
from .contracts import Failure, Finalization, GpuReport, Heartbeat
from .db import account_lock, new_id
from .store import checksum

router = APIRouter(prefix="/internal", include_in_schema=False)
ATTEMPT = "/jobs/{job_id}/attempts/{generation}"
GPU_REASONS = {
    "prediction": "The GPU is serving a prediction",
    "available": "GPU is available", "reconciling": "Waiting for the previous workload to release the GPU",
    "busy": "An untracked compute process is using the GPU", "runtime_error": "GPU sandbox state could not be verified",
    "driver_error": "GPU driver state could not be verified", "stopped": "GPU supervisor is offline",
}


class ArtifactResponse(FileResponse):
    chunk_size = MIB


def object_response(state, entry):
    path = state.store.path(entry["object_key"])
    if not path.is_file() or path.stat().st_size != entry["size"]:
        raise HTTPException(503, "A required artifact is unavailable.")
    return ArtifactResponse(path, media_type="application/octet-stream", headers={"X-Content-SHA256": entry["digest"]})


@router.post("/claim")
def claim(request: Request):
    lane, worker = worker_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        return queue.claim(tx, state.settings, lane, worker)


@router.post(ATTEMPT + "/heartbeat")
def heartbeat(request: Request, job_id: str, generation: int, payload: Heartbeat):
    lane, worker = worker_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        job = queue.active(tx, job_id, lane, worker, generation)
        queue.renew(tx, job, state.settings.lease_seconds, payload.progress)
    return {"lease_seconds": state.settings.lease_seconds}


@router.get(ATTEMPT + "/inputs/{name}")
def attempt_input(request: Request, job_id: str, generation: int, name: str):
    lane, worker = worker_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        job = queue.active(tx, job_id, lane, worker, generation)
        entry = next((file for file in job["request"]["inputs"] if file["name"] == name), None)
    if not entry:
        raise HTTPException(404, "Input not found.")
    return object_response(state, entry)


def persist_artifact(state, job_id, generation, lane, worker, name, path, size, digest):
    try:
        verify_file(name, path, size)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, zipfile.BadZipFile):
        raise HTTPException(422, "The artifact format could not be verified.") from None
    with state.db.transaction() as tx:
        owner = tx.execute("""SELECT p.owner FROM jobs j JOIN projects p ON p.id=j.project_id WHERE j.id=%s""",
                           (job_id,)).fetchone()
        if not owner:
            raise HTTPException(404, "Attempt not found.")
        account_lock(tx, owner["owner"])
        job = queue.active(tx, job_id, lane, worker, generation)
        existing = tx.execute("SELECT digest,size FROM attempt_files WHERE job_id=%s AND generation=%s AND name=%s",
                              (job_id, generation, name)).fetchone()
        if existing:
            if existing["digest"] == digest and existing["size"] == size:
                return existing
            raise HTTPException(409, "This attempt file was already uploaded.")
        queue.reserve_storage(tx, owner["owner"], job["project_id"], size)
        queue.ensure_attempt_capacity(tx, job, size)
        key = f"{job['project_id']}/attempts/{job_id}/{generation}/{digest}/{name}"
        try:
            state.store.put(key, path)
        except FileExistsError:
            if checksum(state.store.path(key)) != digest:
                raise HTTPException(503, "The attempt file is unavailable.") from None
        tx.execute("""INSERT INTO attempt_files(job_id,generation,name,object_key,size,digest)
                      VALUES (%s,%s,%s,%s,%s,%s)""", (job_id, generation, name, key, size, digest))
    return {"digest": digest, "size": size}


@router.put(ATTEMPT + "/artifacts/{name}")
async def upload_artifact(request: Request, job_id: str, generation: int, name: str):
    lane, worker = worker_auth(request)
    state = request.app.state

    def authorize():
        with state.db.transaction() as tx:
            job = queue.active(tx, job_id, lane, worker, generation)
            if not allowed_file(job["kind"], name):
                raise HTTPException(422, "Unexpected attempt file.")

    await run_in_threadpool(authorize)
    limit = MAX_ARTIFACT_FILE
    if name.endswith(".json"):
        limit = 64 * 1024**2 if name == "dataset.json" else 16 * 1024**2
    elif not name.endswith(".safetensors"):
        limit = 32 * 1024**2
    size, digest = 0, hashlib.sha256()
    with state.store.temporary() as (output, path):
        try:
            async for block in request.stream():
                size += len(block)
                if size > limit:
                    raise HTTPException(413, "Attempt file exceeds its size limit.")
                await run_in_threadpool(output.write, block)
                digest.update(block)
        except ClientDisconnect:
            raise HTTPException(400, "Artifact transfer was interrupted.") from None
        if not size:
            raise HTTPException(422, "Attempt files cannot be empty.")
        await run_in_threadpool(output.flush)
        await run_in_threadpool(os.fsync, output.fileno())
        return await run_in_threadpool(persist_artifact, state, job_id, generation, lane, worker,
                                       name, path, size, digest.hexdigest())


@router.post(ATTEMPT + "/finalize")
def finalize(request: Request, job_id: str, generation: int, payload: Finalization):
    lane, worker = worker_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        job = queue.active(tx, job_id, lane, worker, generation, allow_success=True)
        if job["status"] == "succeeded":
            return {"result_id": job["result_id"]}
        if job["kind"] in {"candidate", "score"}:
            if payload.manifest:
                raise HTTPException(422, "Candidate work accepts results only.")
            sweeps.complete_work(tx, job, payload.result, payload.stats)
            return {"result_id": None}
        inputs = job["request"]
        files = queue.staged_files(tx, job)
        try:
            check_manifest(job, files, payload.manifest)
            verify_result(job, payload.result)
            json.dumps(payload.result, allow_nan=False)
        except (ValueError, TypeError, RecursionError) as exc:
            raise HTTPException(422, "The attempt result or artifact manifest is invalid.") from exc
        result = payload.result
        version = None
        if job["kind"] == "preview":
            tx.execute("""UPDATE datasets SET preview=%s,preview_revision=%s,error=NULL
                          WHERE id=%s AND revision=%s AND preview_job_id=%s AND status='draft'""",
                       (Jsonb(result), inputs["revision"], job["dataset_id"], inputs["revision"], job["id"]))
        elif job["kind"] == "validation":
            version = new_id("ds")
            tx.execute("""INSERT INTO dataset_versions(id,dataset_id,project_id,job_id,schema_version,summary,manifest)
                          VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                       (version, job["dataset_id"], job["project_id"], job["id"], inputs["schema_version"],
                        Jsonb(result), Jsonb(files)))
            tx.execute("UPDATE datasets SET status='ready',error=NULL WHERE id=%s", (job["dataset_id"],))
        else:
            version = new_id("mv")
            family = TASKS[inputs["task"]]["family"]
            repository, revision = PINNED_BASES.get(family, (TASKS[inputs["task"]]["model"], None))
            metadata = {
                **result, "schema": inputs["dataset"]["schema"], "schema_version": inputs["dataset"]["schema_version"],
                "split_version": inputs["dataset"]["split_version"], "split_seed": inputs["dataset"]["seed"],
                "preset": inputs["preset"], "base": {"repository": repository, "revision": revision},
                "checksums": {file["name"]: file["digest"] for file in files},
            }
            tx.execute("""INSERT INTO model_versions(id,project_id,job_id,dataset_version_id,task,metadata,manifest)
                          VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                       (version, job["project_id"], job["id"], job["dataset_version_id"], inputs["task"],
                        Jsonb(metadata), Jsonb(files)))
        queue.finish(tx, job, version, payload.stats)
    return {"result_id": version}


@router.post(ATTEMPT + "/failure")
def failure(request: Request, job_id: str, generation: int, payload: Failure):
    lane, worker = worker_auth(request)
    state = request.app.state
    messages = {
        "invalid_data": "Dataset validation failed.",
        "resource_limit": "The preset exceeded its resource budget. Try a lighter preset or a smaller dataset.",
        "missing_base": "The pinned base model is unavailable. Ask the operator to prepare this preset.",
        "transient": "The worker or artifact transfer was interrupted.",
    }
    detail = messages[payload.code]
    if payload.code == "invalid_data" and payload.detail:
        detail = payload.detail
    with state.db.transaction() as tx:
        job = queue.active(tx, job_id, lane, worker, generation)
        queue.fail(tx, job, payload.code == "transient", detail, state.settings.retry_delay)
    return {"recorded": True}


@router.post(ATTEMPT + "/stopped", status_code=204)
def stopped(request: Request, job_id: str, generation: int):
    lane, worker = worker_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        tx.execute("""UPDATE attempts a SET stopped_at=coalesce(a.stopped_at,clock_timestamp())
                      FROM jobs j WHERE a.job_id=j.id AND a.job_id=%s AND a.generation=%s
                      AND a.worker=%s AND j.lane=%s""", (job_id, generation, worker, lane))
    return Response(status_code=204)


@router.get("/gpu")
def gpu_state(request: Request):
    worker_auth(request, gpu_only=True)
    with request.app.state.db.transaction() as tx:
        return tx.execute("SELECT * FROM gpu_slot WHERE id=0").fetchone()


@router.post("/gpu")
def gpu_report(request: Request, payload: GpuReport):
    worker_auth(request, gpu_only=True)
    state = request.app.state
    with state.db.transaction() as tx:
        slot = tx.execute("SELECT * FROM gpu_slot WHERE id=0 FOR UPDATE").fetchone()
        if payload.state == "serving":
            training_waits = tx.execute("""SELECT 1 FROM jobs WHERE status='queued' AND lane='gpu'
                                           AND ready_at<=clock_timestamp() LIMIT 1""").fetchone()
            if slot["state"] != "ready" or training_waits:
                raise HTTPException(409, "The GPU is reserved for training.")
            if not payload.container_id:
                raise HTTPException(422, "GPU prediction requires a tracked container.")
            tx.execute("UPDATE gpu_slot SET container_id=%s WHERE id=0", (payload.container_id,))
        if payload.state in {"ready", "offline"}:
            if slot["job_id"]:
                job = tx.execute("SELECT * FROM jobs WHERE id=%s FOR UPDATE", (slot["job_id"],)).fetchone()
                if job["status"] == "running" and job["generation"] == slot["generation"]:
                    queue.fail(tx, job, True, "GPU supervisor recovered an interrupted attempt.",
                               state.settings.retry_delay, attempt_state="lost")
                tx.execute("""UPDATE attempts SET stopped_at=coalesce(stopped_at,clock_timestamp())
                              WHERE job_id=%s AND generation=%s""", (slot["job_id"], slot["generation"]))
            tx.execute("UPDATE gpu_slot SET job_id=NULL,generation=NULL,container_id=NULL WHERE id=0")
        tx.execute("""UPDATE gpu_slot SET state=%s,reason=%s,updated_at=clock_timestamp() WHERE id=0""",
                   (payload.state, GPU_REASONS[payload.reason]))
    return {"state": payload.state}


@router.get("/models/{version_id}")
def serving_manifest(request: Request, version_id: str):
    serving_auth(request)
    with request.app.state.db.transaction() as tx:
        row = tx.execute("SELECT id,task,manifest,metadata FROM model_versions WHERE id=%s", (version_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Version not found.")
    return {**row, "manifest": [{key: file[key] for key in ("name", "digest", "size")} for file in row["manifest"]]}


@router.get("/models/{version_id}/artifacts/{name}")
def serving_file(request: Request, version_id: str, name: str):
    serving_auth(request)
    state = request.app.state
    with state.db.transaction() as tx:
        row = tx.execute("SELECT manifest FROM model_versions WHERE id=%s", (version_id,)).fetchone()
    entry = next((file for file in row["manifest"] if file["name"] == name), None) if row else None
    if not entry:
        raise HTTPException(404, "Artifact not found.")
    return object_response(state, entry)
