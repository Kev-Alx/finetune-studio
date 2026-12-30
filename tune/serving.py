import asyncio
import base64
import binascii
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import Field

from .api import LimitBody
from .auth import serving_auth
from .catalog import GENERATIVE, TASKS
from .config import MAX_ARTIFACT, MAX_IMAGE, MIB, Settings
from .contracts import Contract, Digest, Identifier
from .inference import manifest_digest
from .store import PART, checksum

log = getLogger(__name__)


class Unavailable(Exception):
    pass


class Prediction(Contract):
    version: Identifier
    digest: Digest
    task: Identifier
    payload: dict = Field(max_length=32)


def read_model_manifest(client, control_url, request):
    reply = client.get(f"{control_url}/internal/models/{request.version}")
    reply.raise_for_status()
    row = reply.json()
    if row["task"] != request.task or manifest_digest(row["manifest"]) != request.digest:
        raise Unavailable()
    return row


def stage_model_files(client, control_url, version, files, directory, check=None):
    if sum(part["size"] for part in files) > MAX_ARTIFACT:
        raise Unavailable()
    for part in files:
        name, size = part["name"], part["size"]
        if not PART.fullmatch(name):
            raise Unavailable()
        path = directory / name
        received = 0
        if check:
            check()
        url = f"{control_url}/internal/models/{version}/artifacts/{name}"
        with client.stream("GET", url) as reply, path.open("wb") as output:
            reply.raise_for_status()
            for block in reply.iter_bytes(256 * 1024):
                if check:
                    check()
                received += len(block)
                if received > size:
                    raise Unavailable()
                output.write(block)
        if received != size or checksum(path) != part["digest"]:
            raise Unavailable()


@dataclass
class CachedModel:
    model: object
    size: int
    users: int = 0


class ModelCache:
    def __init__(self, settings, client, control_url, budget):
        self.settings = settings
        self.client = client
        self.control_url = control_url
        self.budget = budget
        self.lock = threading.Condition()
        self.models = OrderedDict()
        self.reservations = {}

    def evict(self, extra=0):
        used = sum(entry.size for entry in self.models.values()) + sum(self.reservations.values()) + extra
        for key, entry in list(self.models.items()):
            if used <= self.budget:
                break
            if not entry.users:
                used -= entry.size
                del self.models[key]
        return used <= self.budget

    def load(self, request, row):
        from .neural import NeuralModel
        from .tabular import TabularModel

        with TemporaryDirectory(prefix="tune-cache-") as temporary:
            directory = Path(temporary)
            stage_model_files(self.client, self.control_url, request.version, row["manifest"], directory)
            metadata = row["metadata"]
            if TASKS[request.task]["family"] == "sklearn":
                return TabularModel(request.task, directory, metadata["schema"])
            return NeuralModel(request.task, metadata["schema"], metadata["preset"], directory, self.settings.base_root)

    @contextmanager
    def use(self, request):
        key = (request.version, request.digest)
        with self.lock:
            entry = self.models.get(key)
            if entry:
                entry.users += 1
                self.models.move_to_end(key)
        if not entry:
            try:
                row = read_model_manifest(self.client, self.control_url, request)
                size = 2100 * MIB if request.task == "llm" else max(32 * MIB, sum(file["size"] for file in row["manifest"]))
                entry = self.fill(key, request, row, size)
            except Exception as error:
                log.warning("A model cache load failed (%s).", type(error).__name__)
                raise Unavailable() from error
        try:
            yield entry.model
        finally:
            with self.lock:
                entry.users -= 1

    def fill(self, key, request, row, size):
        with self.lock:
            if not self.lock.wait_for(lambda: key not in self.reservations, timeout=15):
                raise Unavailable()
            existing = self.models.get(key)
            if existing:
                existing.users += 1
                self.models.move_to_end(key)
                return existing
            if not self.evict(size):
                raise Unavailable()
            self.reservations[key] = size
        try:
            entry = CachedModel(self.load(request, row), size, 1)
            with self.lock:
                self.models[key] = entry
            return entry
        finally:
            with self.lock:
                self.reservations.pop(key)
                self.lock.notify_all()


class Lane:
    def __init__(self, workers, capacity):
        self.pool = ThreadPoolExecutor(workers)
        self.capacity, self.pending = capacity, 0

    async def enqueue(self, fn, *args):
        if self.pending >= self.capacity:
            raise HTTPException(429, "The replica prediction queue is full.")
        self.pending += 1
        loop = asyncio.get_running_loop()
        work = self.pool.submit(fn, *args)
        work.add_done_callback(lambda _: loop.call_soon_threadsafe(self.done))
        try:
            async with asyncio.timeout(20):
                return await asyncio.wrap_future(work)
        except TimeoutError:
            raise Unavailable() from None

    def done(self):
        self.pending -= 1


def decode_payload(task, payload):
    if task == "image-classification":
        try:
            if set(payload) != {"image"} or not isinstance(payload["image"], str):
                raise ValueError()
            raw = base64.b64decode(payload["image"], validate=True)
            if not raw or len(raw) > MAX_IMAGE:
                raise ValueError()
            payload = {"image": raw}
        except (ValueError, binascii.Error):
            raise ValueError("Upload a JPEG or PNG image within the size limit.") from None
    return payload


def infer(cache, body):
    payload = decode_payload(body.task, body.payload)
    with cache.use(body) as model:
        return model.predict(payload)


def create_app(settings=None, control_url=None):
    settings = settings or Settings.from_env()
    control_url = control_url or os.getenv("TUNE_CONTROL_URL", "http://127.0.0.1:8001")

    @asynccontextmanager
    async def lifespan(app):
        import torch

        if len(settings.serving_token) < 24:
            raise RuntimeError("A serving service token is required.")
        torch.set_num_threads(int(os.getenv("TUNE_SERVING_THREADS", "2")))
        with httpx.Client(timeout=httpx.Timeout(15, connect=2), trust_env=False,
                          headers={"Authorization": f"Bearer {settings.serving_token}"}) as client:
            app.state.cache = ModelCache(settings, client, control_url,
                                         int(os.getenv("TUNE_SERVING_CACHE_MIB", "2700")) * MIB)
            app.state.short = Lane(2, 8)
            app.state.generative = Lane(1, 3)
            try:
                yield
            finally:
                app.state.short.pool.shutdown(wait=True, cancel_futures=True)
                app.state.generative.pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(LimitBody, serving=True)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.post("/internal/predict")
    async def prediction(request: Request, body: Prediction):
        serving_auth(request)
        if body.task not in TASKS or not PART.fullmatch(body.version):
            raise HTTPException(422, "Invalid prediction task or version.")
        state = app.state
        lane = state.generative if body.task in GENERATIVE else state.short
        try:
            return await lane.enqueue(infer, state.cache, body)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except Unavailable:
            raise HTTPException(503, "The selected model version is unavailable.") from None

    return app
