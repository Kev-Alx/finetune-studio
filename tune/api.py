import asyncio
from contextlib import asynccontextmanager, suppress
from logging import getLogger

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from . import accounts, auth, control, devices, inference, internal, maintenance, privacy, ssh_devices
from .config import MAX_ARTIFACT_FILE, MAX_FILE, MAX_IMAGE, Settings
from .db import Database
from .store import ObjectStore

log = getLogger(__name__)


class LimitBody:
    def __init__(self, app, serving=False):
        self.app = app
        self.serving = serving

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        path = scope["path"]
        limit = 64 * 1024
        if self.serving:
            limit = MAX_IMAGE * 4 // 3 + 2048
        elif (path.startswith("/v1/device-worker/jobs/") and path.endswith("/complete")
              or path.startswith("/internal/jobs/") and path.endswith("/finalize")):
            limit = 256 * 1024
        elif path.startswith("/internal/") and "/artifacts/" in path:
            limit = MAX_ARTIFACT_FILE
        elif path.startswith("/v1/datasets/") and path.endswith("/files"):
            limit = MAX_FILE + 32 * 1024
        elif path.endswith(("/predict", "/playground")):
            multipart = any(name == b"content-type" and value.lower().startswith(b"multipart/form-data")
                            for name, value in scope["headers"])
            limit = MAX_IMAGE + 32 * 1024 if multipart else limit
        try:
            length = int(next((value for name, value in scope["headers"] if name == b"content-length"), b"0"))
            if length < 0:
                raise ValueError()
        except ValueError:
            return await JSONResponse({"detail": "Invalid content length."}, 400)(scope, receive, send)
        if length > limit:
            return await JSONResponse({"detail": "Request exceeds its size limit."}, 413)(scope, receive, send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise HTTPException(413, "Request exceeds its size limit.")
            return message

        return await self.app(scope, limited_receive, send)


class StandardHeaders:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def add_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("Cache-Control", "no-store")
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
            await send(message)

        await self.app(scope, receive, add_headers)


async def maintenance_loop(app):
    cycles = 0
    while True:
        try:
            collect = cycles % 30 == 0
            state = app.state
            await run_in_threadpool(maintenance.sweep, state.db, state.settings, state.store, collect)
            if cycles % 300 == 0:
                await run_in_threadpool(maintenance.orphans, state.db, state.store)
        except (psycopg.Error, OSError):
            log.warning("Storage or database maintenance will retry.")
        cycles += 1
        await asyncio.sleep(2)


def create_app(settings=None, run_maintenance=True):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        settings.check()
        await run_in_threadpool(app.state.db.initialize)
        app.state.store = ObjectStore(settings.object_root)
        async with httpx.AsyncClient(timeout=httpx.Timeout(settings.prediction_timeout, connect=1),
                                     limits=httpx.Limits(max_connections=32), trust_env=False) as client:
            app.state.http = client
            task = asyncio.create_task(maintenance_loop(app)) if run_maintenance else None
            try:
                yield
            finally:
                if task:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    app = FastAPI(title="Finetune Studio API", version="1.0", lifespan=lifespan, redoc_url=None)
    app.state.settings = settings
    app.state.db = Database(settings.database_url)
    app.add_middleware(LimitBody)
    app.add_middleware(StandardHeaders)
    app.include_router(auth.router)
    app.include_router(accounts.router)
    app.include_router(privacy.router)
    app.include_router(control.router)
    app.include_router(devices.router)
    app.include_router(ssh_devices.router)
    app.include_router(inference.router)
    app.include_router(internal.router)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error):
        fields = [".".join(str(part) for part in item["loc"]) for item in error.errors()[:4]]
        return JSONResponse({"detail": "Invalid request. Check " + ", ".join(fields) + "."}, 422)

    @app.exception_handler(psycopg.Error)
    async def database_error(request: Request, error):
        log.warning("A database operation failed.")
        return JSONResponse({"detail": "The database is temporarily unavailable."}, 503)

    @app.get("/healthz", include_in_schema=False)
    def health(request: Request):
        with request.app.state.db.transaction() as tx:
            tx.execute("SELECT 1")
        return {"status": "ok"}

    return app
