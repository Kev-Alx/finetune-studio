import secrets
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import Field, StringConstraints

from . import queue, sweeps
from .auth import bearer, digest, session
from .contracts import Contract, Heartbeat, Identifier, Name
from .db import account_lock, audit, new_id

router = APIRouter(prefix="/v1")
WORKER = "/device-worker"
ATTEMPT = WORKER + "/jobs/{job_id}/{generation}"
Code = Annotated[str, StringConstraints(min_length=32, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")]


class NewDevice(Contract):
    project_id: Identifier
    name: Name
    kind: Literal["browser", "laptop"]


class Pair(Contract):
    code: Code
    kind: Literal["browser", "laptop"]


class WorkResult(Contract):
    result: dict = Field(max_length=4)


def live_device(tx, request):
    token = bearer(request)
    if not token.startswith("worker_") or len(token) > 100:
        raise HTTPException(401, "Pair this device again to continue.")
    device = tx.execute("""SELECT d.* FROM compute_devices d JOIN projects p ON p.id=d.project_id
                           WHERE d.token_digest=%s AND d.revoked_at IS NULL AND d.token_until>clock_timestamp()
                             AND p.deleted_at IS NULL FOR UPDATE OF d""",
                        (digest(request.app.state.settings.key_secret, token),)).fetchone()
    if not device:
        raise HTTPException(401, "Pair this device again to continue.")
    return device


def owned_attempt(tx, request, job_id, generation, allow_success=False):
    device = live_device(tx, request)
    kind = "score" if device["kind"] == "browser" else "candidate"
    allowed = tx.execute("""SELECT 1 FROM jobs WHERE id=%s AND project_id=%s AND kind=%s
                             AND (request->>'use_devices')::boolean""", (job_id, device["project_id"], kind)).fetchone()
    if not allowed:
        raise HTTPException(404, "Work not found.")
    return device, queue.active(tx, job_id, "cpu", device["id"], generation, allow_success=allow_success)


@router.get("/devices")
def devices(request: Request):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        return tx.execute("""SELECT d.id,d.project_id,d.name,d.kind,d.last_seen_at,d.last_finished_at,
                                  p.name AS project_name,
                                  s.ssh_host,s.ssh_port,s.ssh_user,s.remote_dir,
                                  CASE WHEN s.device_id IS NOT NULL THEN 'ssh'
                                       WHEN d.kind='browser' THEN 'browser'
                                       ELSE 'laptop' END AS transport,
                                  CASE WHEN d.revoked_at IS NOT NULL THEN 'revoked'
                                       WHEN d.token_until>clock_timestamp() THEN
                                         CASE WHEN d.last_seen_at>clock_timestamp()-interval '10 seconds'
                                              THEN 'online' ELSE 'offline' END
                                       WHEN d.token_digest IS NULL AND d.pair_until>clock_timestamp() THEN 'pairing'
                                       ELSE 'expired' END AS status
                           FROM compute_devices d
                           JOIN projects p ON p.id=d.project_id
                           LEFT JOIN device_ssh_configs s ON s.device_id=d.id
                           WHERE p.owner=%s AND p.deleted_at IS NULL ORDER BY d.created_at DESC LIMIT 100""", (owner,)).fetchall()


@router.post("/devices", status_code=201)
def new_device(request: Request, body: NewDevice):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    code = secrets.token_urlsafe(32)
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        project = tx.execute("""SELECT id,task FROM projects WHERE id=%s AND owner=%s AND deleted_at IS NULL""",
                             (body.project_id, owner)).fetchone()
        if not project:
            raise HTTPException(404, "Project not found.")
        if not project["task"].startswith("tabular-"):
            raise HTTPException(422, "Paired compute devices support tabular projects.")
        count = tx.execute("""SELECT count(*) AS count FROM compute_devices
                              WHERE project_id=%s AND revoked_at IS NULL
                                AND (pair_until>clock_timestamp() OR token_until>clock_timestamp())""",
                           (body.project_id,)).fetchone()["count"]
        if count >= 12:
            raise HTTPException(429, "This project already has 12 active or pending devices.")
        device = tx.execute("""INSERT INTO compute_devices(id,project_id,name,kind,pairing_digest,pair_until)
                               VALUES (%s,%s,%s,%s,%s,clock_timestamp()+interval '10 minutes')
                               RETURNING id,pair_until""",
                            (new_id("dev"), body.project_id, body.name, body.kind, digest(state.settings.key_secret, code))).fetchone()
        audit(tx, owner, "device.enrollment_created", body.project_id, device["id"])
    return {**device, "code": code}


@router.delete("/devices/{device_id}", status_code=204)
def revoke(request: Request, device_id: str):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    with state.db.transaction() as tx:
        device = tx.execute("""SELECT d.id,d.project_id,d.revoked_at FROM compute_devices d
                               JOIN projects p ON p.id=d.project_id WHERE d.id=%s AND p.owner=%s
                                 AND p.deleted_at IS NULL FOR UPDATE OF d""", (device_id, owner)).fetchone()
        if not device:
            raise HTTPException(404, "Device not found.")
        if not device["revoked_at"]:
            tx.execute("""UPDATE compute_devices SET revoked_at=clock_timestamp(),pairing_digest=NULL,
                              token_digest=NULL WHERE id=%s""", (device_id,))
            for job in tx.execute("""SELECT * FROM jobs WHERE worker=%s AND status='running'
                                     ORDER BY id FOR UPDATE""", (device_id,)).fetchall():
                queue.fail(tx, job, True, "Paired device was revoked.", 0, attempt_state="lost")
            audit(tx, owner, "device.revoked", device["project_id"], device["id"])


@router.post(WORKER + "/pair")
def pair(request: Request, body: Pair):
    state = request.app.state
    token = "worker_" + secrets.token_urlsafe(32)
    with state.db.transaction() as tx:
        device = tx.execute("""UPDATE compute_devices d SET pairing_digest=NULL,token_digest=%s,
                                  token_until=clock_timestamp()+interval '1 day'
                               FROM projects p WHERE p.id=d.project_id AND p.deleted_at IS NULL
                                 AND d.pairing_digest=%s AND d.kind=%s AND d.revoked_at IS NULL
                                 AND d.pair_until>clock_timestamp()
                               RETURNING d.id,d.name,d.project_id,p.name AS project_name""",
                            (digest(state.settings.key_secret, token),
                             digest(state.settings.key_secret, body.code), body.kind)).fetchone()
        if not device:
            raise HTTPException(404, "This pairing code is invalid, expired, or already used.")
        audit(tx, device["id"], "device.paired", device["project_id"], device["id"])
    return {**device, "token": token}


@router.post(WORKER + "/claim")
def claim(request: Request):
    state = request.app.state
    with state.db.transaction() as tx:
        device = live_device(tx, request)
        tx.execute("UPDATE compute_devices SET last_seen_at=clock_timestamp() WHERE id=%s", (device["id"],))
        # A polling pause after a result gives other enrolled devices a chance to claim work.
        if tx.execute("SELECT %s > clock_timestamp()-interval '2 seconds' AS cooling",
                      (device["last_finished_at"],)).fetchone()["cooling"]:
            return None
        attempt = queue.claim(tx, state.settings, "cpu", device["id"], device=device)
        if not attempt:
            return None
        return {key: attempt[key] for key in ("job_id", "generation", "lease_seconds", "kind", "task")}


@router.get(ATTEMPT + "/work")
def work(request: Request, job_id: str, generation: int):
    state = request.app.state
    with state.db.transaction() as tx:
        _, job = owned_attempt(tx, request, job_id, generation)
        inputs = job["request"]
    if job["kind"] == "score":
        return {key: inputs[key] for key in ("expected", "predicted")}
    dataset = sweeps.validation_dataset(state.store, inputs)
    return {"features": dataset["schema"]["features"], "labels": dataset["schema"]["labels"],
            "train": dataset["partitions"]["train"],
            "validation": [{"features": row["features"]} for row in dataset["partitions"]["validation"]],
            "strength": inputs["strength"], "seed": inputs["preset"]["seed"]}


@router.post(ATTEMPT + "/heartbeat")
def heartbeat(request: Request, job_id: str, generation: int, body: Heartbeat):
    state = request.app.state
    with state.db.transaction() as tx:
        device, job = owned_attempt(tx, request, job_id, generation)
        queue.renew(tx, job, state.settings.lease_seconds, body.progress)
        tx.execute("UPDATE compute_devices SET last_seen_at=clock_timestamp() WHERE id=%s", (device["id"],))
    return {"lease_seconds": state.settings.lease_seconds}


@router.post(ATTEMPT + "/complete")
def complete(request: Request, job_id: str, generation: int, body: WorkResult):
    state = request.app.state
    with state.db.transaction() as tx:
        device, job = owned_attempt(tx, request, job_id, generation, allow_success=True)
        if job["status"] != "succeeded":
            sweeps.complete_work(tx, job, body.result, {})
            tx.execute("""UPDATE compute_devices SET last_seen_at=clock_timestamp(),last_finished_at=clock_timestamp()
                          WHERE id=%s""", (device["id"],))
    return {"completed": True}


@router.post(ATTEMPT + "/release")
def release(request: Request, job_id: str, generation: int):
    with request.app.state.db.transaction() as tx:
        _, job = owned_attempt(tx, request, job_id, generation)
        queue.fail(tx, job, True, "Paired device released its work.", 0, attempt_state="lost")
    return {"released": True}
