import asyncio
import base64
import hashlib
import json
import secrets
from itertools import count

import httpx
import psycopg
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .auth import bearer, digest, session
from .catalog import GENERATIVE, inference_devices
from .config import MAX_IMAGE
from .contracts import NewEndpoint, NewKey, SwitchCompute, SwitchVersion
from .control import project_for
from .db import account_lock, audit, new_id

router = APIRouter(prefix="/v1")
ROUTE_COUNT = count()
ENDPOINT_QUERY = """SELECT e.*,p.name AS project_name,p.owner,m.metadata->'schema' AS schema,m.manifest
                    FROM endpoints e JOIN projects p ON p.id=e.project_id JOIN model_versions m ON m.id=e.version_id
                    WHERE e.id=%s AND p.deleted_at IS NULL"""


def public_endpoint(row):
    hidden = {"owner", "manifest"}
    return {key: value for key, value in row.items() if key not in hidden}


def endpoint_for(tx, endpoint_id, owner, lock=False):
    entry = tx.execute(ENDPOINT_QUERY + " AND p.owner=%s" + (" FOR UPDATE OF e" if lock else ""),
                       (endpoint_id, owner)).fetchone()
    if not entry:
        raise HTTPException(404, "Endpoint not found.")
    return entry


def compatible_model(tx, project_id, task, model_id):
    row = tx.execute("SELECT id,metadata->'schema' AS schema FROM model_versions WHERE id=%s AND project_id=%s AND task=%s",
                     (model_id, project_id, task)).fetchone()
    if not row:
        raise HTTPException(404, "Compatible model version not found.")
    return row


def check_inference_device(task, device):
    if device not in inference_devices(task):
        raise HTTPException(422, "This task serves predictions on CPU.")


@router.get("/endpoints")
def endpoints(request: Request):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        return tx.execute("""SELECT e.*,p.name AS project_name FROM endpoints e JOIN projects p ON p.id=e.project_id
                            WHERE p.owner=%s AND p.deleted_at IS NULL ORDER BY e.created_at DESC LIMIT 100""",
                          (owner,)).fetchall()


@router.post("/projects/{project_id}/endpoints", status_code=201)
def publish(request: Request, project_id: str, body: NewEndpoint):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        project = project_for(tx, project_id, owner, lock=True)
        check_inference_device(project["task"], body.inference_device)
        model = compatible_model(tx, project_id, project["task"], body.model_version_id)
        existing = tx.execute("SELECT name FROM endpoints WHERE project_id=%s", (project_id,)).fetchall()
        if len(existing) >= 20:
            raise HTTPException(429, "This project has reached its endpoint limit.")
        if body.name in {row["name"] for row in existing}:
            raise HTTPException(409, "An endpoint already has that name.")
        row = tx.execute("""INSERT INTO endpoints(id,project_id,name,task,version_id,inference_device)
                            VALUES (%s,%s,%s,%s,%s,%s) RETURNING *""",
                         (new_id("ep"), project_id, body.name, project["task"], model["id"], body.inference_device)).fetchone()
        audit(tx, owner, "endpoint.published", project_id, row["id"])
    return row


@router.get("/endpoints/{endpoint_id}")
def endpoint(request: Request, endpoint_id: str):
    owner = session(request)["owner"]
    with request.app.state.db.transaction() as tx:
        row = endpoint_for(tx, endpoint_id, owner)
        keys = tx.execute("""SELECT id,name,created_at,expires_at,
                             CASE WHEN revoked_at IS NOT NULL THEN 'revoked'
                                  WHEN expires_at<=clock_timestamp() THEN 'expired' ELSE 'active' END AS status
                             FROM inference_keys WHERE endpoint_id=%s ORDER BY created_at DESC LIMIT 100""",
                          (endpoint_id,)).fetchall()
        models = tx.execute("""SELECT id,metadata->'metrics' AS metrics,created_at FROM model_versions
                               WHERE project_id=%s AND task=%s AND metadata->'schema'->'features'=%s::jsonb
                               ORDER BY created_at DESC LIMIT 100""",
                            (row["project_id"], row["task"], json.dumps(row["schema"]["features"]))).fetchall()
    return {**public_endpoint(row), "keys": keys, "versions": models}


@router.put("/endpoints/{endpoint_id}/version")
def set_version(request: Request, endpoint_id: str, body: SwitchVersion):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        account_lock(tx, owner)
        row = endpoint_for(tx, endpoint_id, owner, lock=True)
        if row["revision"] != body.expected_revision:
            raise HTTPException(409, "The endpoint revision changed. Refresh and try again.")
        model = compatible_model(tx, row["project_id"], row["task"], body.model_version_id)
        if model["schema"]["features"] != row["schema"]["features"]:
            raise HTTPException(409, "The model uses a different feature schema.")
        updated = tx.execute("UPDATE endpoints SET version_id=%s,revision=revision+1 WHERE id=%s RETURNING *",
                             (model["id"], endpoint_id)).fetchone()
        audit(tx, owner, "endpoint.version_changed", row["project_id"], endpoint_id)
    return updated


@router.put("/endpoints/{endpoint_id}/compute")
def set_compute(request: Request, endpoint_id: str, body: SwitchCompute):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        account_lock(tx, owner)
        row = endpoint_for(tx, endpoint_id, owner, lock=True)
        if row["revision"] != body.expected_revision:
            raise HTTPException(409, "The endpoint revision changed. Refresh and try again.")
        check_inference_device(row["task"], body.inference_device)
        if row["inference_device"] == body.inference_device:
            return public_endpoint(row)
        updated = tx.execute("""UPDATE endpoints SET inference_device=%s,revision=revision+1
                                WHERE id=%s RETURNING *""", (body.inference_device, endpoint_id)).fetchone()
        audit(tx, owner, "endpoint.compute_changed", row["project_id"], endpoint_id)
    return updated


@router.post("/endpoints/{endpoint_id}/keys", status_code=201)
def create_key(request: Request, response: Response, endpoint_id: str, body: NewKey):
    owner = session(request, csrf=True)["owner"]
    state = request.app.state
    key_id = new_id("key")
    token = f"ft_{key_id}.{secrets.token_urlsafe(32)}"
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        row = endpoint_for(tx, endpoint_id, owner, lock=True)
        active = tx.execute("""SELECT count(*) AS count FROM inference_keys
                               WHERE endpoint_id=%s AND revoked_at IS NULL AND expires_at>clock_timestamp()""",
                            (endpoint_id,)).fetchone()["count"]
        if active >= 12:
            raise HTTPException(429, "This endpoint has reached its active key limit.")
        key = tx.execute("""INSERT INTO inference_keys(id,endpoint_id,name,digest,expires_at)
                            VALUES (%s,%s,%s,%s,clock_timestamp()+(%s*interval '1 day'))
                            RETURNING id,name,expires_at,created_at""",
                         (key_id, endpoint_id, body.name, digest(state.settings.key_secret, token), body.expires_in_days)).fetchone()
        audit(tx, owner, "key.created", row["project_id"], key_id)
    response.headers["Cache-Control"] = "no-store"
    return {**key, "secret": token}


@router.delete("/keys/{key_id}", status_code=204)
def revoke(request: Request, key_id: str):
    owner = session(request, csrf=True)["owner"]
    with request.app.state.db.transaction() as tx:
        row = tx.execute("""SELECT e.project_id FROM inference_keys k JOIN endpoints e ON e.id=k.endpoint_id
                            JOIN projects p ON p.id=e.project_id WHERE k.id=%s AND p.owner=%s AND p.deleted_at IS NULL
                            FOR UPDATE OF k""", (key_id, owner)).fetchone()
        if not row:
            raise HTTPException(404, "Key not found.")
        tx.execute("UPDATE inference_keys SET revoked_at=coalesce(revoked_at,clock_timestamp()) WHERE id=%s", (key_id,))
        audit(tx, owner, "key.revoked", row["project_id"], key_id)
    return Response(status_code=204)


def manifest_digest(manifest):
    payload = sorted((file["name"], file["digest"], file["size"]) for file in manifest)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def admit(state, request, endpoint_id, request_id, playground):
    if playground:
        owner = session(request, csrf=True)["owner"]
    with state.db.transaction() as tx:
        if playground:
            row = endpoint_for(tx, endpoint_id, owner)
            actor = f"owner:{owner}:{endpoint_id}"
        else:
            token = bearer(request)
            actor, separator, _ = token.removeprefix("ft_").partition(".")
            if not token.startswith("ft_key_") or not separator or len(actor) != 36:
                raise HTTPException(401, "A valid endpoint API key is required.")
            row = tx.execute(ENDPOINT_QUERY + """
                AND EXISTS (SELECT 1 FROM inference_keys k WHERE k.id=%s AND k.endpoint_id=e.id
                            AND k.revoked_at IS NULL AND k.expires_at>clock_timestamp() AND k.digest=%s
                            FOR UPDATE OF k)""",
                (endpoint_id, actor, digest(state.settings.key_secret, token))).fetchone()
            if not row:
                raise HTTPException(401, "A valid endpoint API key is required.")
        tx.execute("INSERT INTO prediction_limits(actor) VALUES (%s) ON CONFLICT DO NOTHING", (actor,))
        limit = tx.execute("""SELECT requests,window_start+interval '1 minute'>clock_timestamp() AS current
                              FROM prediction_limits WHERE actor=%s FOR UPDATE""", (actor,)).fetchone()
        tx.execute("DELETE FROM predictions_in_flight WHERE actor=%s AND expires_at<=clock_timestamp()", (actor,))
        in_flight = tx.execute("SELECT count(*) AS count FROM predictions_in_flight WHERE actor=%s",
                               (actor,)).fetchone()["count"]
        if (limit["current"] and limit["requests"] >= 120) or in_flight >= (1 if row["task"] in GENERATIVE else 4):
            raise HTTPException(429, "Prediction limit reached. Try again shortly.", headers={"Retry-After": "1"})
        tx.execute("""UPDATE prediction_limits SET requests=CASE WHEN %s THEN requests+1 ELSE 1 END,
                       window_start=CASE WHEN %s THEN window_start ELSE clock_timestamp() END WHERE actor=%s""",
                   (limit["current"], limit["current"], actor))
        tx.execute("""INSERT INTO predictions_in_flight(id,actor,expires_at)
                      VALUES (%s,%s,clock_timestamp()+(%s*interval '1 second'))""",
                   (request_id, actor, state.settings.prediction_timeout + 2))
        audit(tx, actor, "prediction.accepted", row["project_id"], request_id)
    return row


def release(state, request_id):
    with state.db.transaction() as tx:
        tx.execute("DELETE FROM predictions_in_flight WHERE id=%s", (request_id,))


async def payload_for(request, task):
    media = request.headers.get("content-type", "").lower()
    if task == "image-classification":
        if not media.startswith("multipart/form-data"):
            raise HTTPException(415, "Send a JPEG or PNG in a multipart image field.")
        async with request.form(max_files=1, max_fields=0) as form:
            file = form.get("image")
            if not isinstance(file, UploadFile):
                raise HTTPException(422, "A multipart image field is required.")
            content = await file.read(MAX_IMAGE + 1)
            if len(content) > MAX_IMAGE:
                raise HTTPException(413, "Image exceeds its size limit.")
        return {"image": base64.b64encode(content).decode()}
    if not media.startswith("application/json"):
        raise HTTPException(415, "Send a JSON request body.")
    try:
        payload = await request.json()
        json.dumps(payload, allow_nan=False)
    except (ValueError, RecursionError):
        raise HTTPException(422, "The request body must be valid JSON.") from None
    if not isinstance(payload, dict):
        raise HTTPException(422, "The request body must be a JSON object.")
    return payload


async def route_prediction(state, model, payload, request_id):
    device = model["inference_device"]
    headers = {"Authorization": f"Bearer {state.settings.serving_token}"}
    body = {"version": model["version_id"], "digest": manifest_digest(model["manifest"]),
            "task": model["task"], "payload": payload}
    response_fields = {"request_id": request_id, "model_version_id": model["version_id"], "inference_device": device}
    if device == "gpu":
        return {**await route_gpu(state, body, headers), **response_fields}
    urls = state.settings.serving_urls
    if not urls:
        raise HTTPException(503, "Prediction replicas are unavailable.")
    start = next(ROUTE_COUNT) % len(urls)
    busy = False
    try:
        async with asyncio.timeout(state.settings.prediction_timeout):
            for url in urls[start:] + urls[:start]:
                try:
                    reply = await state.http.post(url + "/internal/predict", json=body, headers=headers)
                    if reply.status_code == 200:
                        return {**reply.json(), **response_fields}
                    if reply.status_code == 422:
                        raise HTTPException(422, reply.json()["detail"])
                    busy |= reply.status_code == 429
                except (httpx.HTTPError, ValueError, KeyError):
                    continue
    except TimeoutError:
        pass
    if busy:
        raise HTTPException(429, "The prediction queue is full.", headers={"Retry-After": "1"})
    raise HTTPException(503, "Prediction is temporarily unavailable.")


async def route_gpu(state, body, headers):
    socket = state.settings.gpu_serving_socket
    if not socket:
        raise HTTPException(503, "GPU inference is offline. Choose CPU in the endpoint settings.")
    transport = httpx.AsyncHTTPTransport(uds=socket)
    try:
        async with asyncio.timeout(state.settings.prediction_timeout):
            async with httpx.AsyncClient(transport=transport, timeout=state.settings.prediction_timeout) as client:
                reply = await client.post("http://gpu/internal/predict", json=body, headers=headers)
                if reply.status_code == 200:
                    return reply.json()
                if reply.status_code in {422, 503}:
                    raise HTTPException(reply.status_code, reply.json()["detail"])
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError):
        pass
    raise HTTPException(503, "GPU inference is unavailable. Choose CPU or try again later.")


async def predict(request, endpoint_id, playground):
    state = request.app.state
    request_id = new_id("req")
    model = await run_in_threadpool(admit, state, request, endpoint_id, request_id, playground)
    try:
        payload = await payload_for(request, model["task"])
        return await route_prediction(state, model, payload, request_id)
    finally:
        try:
            await run_in_threadpool(release, state, request_id)
        except psycopg.Error:
            # An admission expires in PostgreSQL if the replica cannot release it.
            pass


@router.post("/endpoints/{endpoint_id}/predict")
async def endpoint_predict(request: Request, endpoint_id: str):
    return await predict(request, endpoint_id, False)


@router.post("/endpoints/{endpoint_id}/playground")
async def playground_predict(request: Request, endpoint_id: str):
    return await predict(request, endpoint_id, True)
