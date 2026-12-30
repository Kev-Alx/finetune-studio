import json
import stat
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request

from .api import LimitBody
from .auth import serving_auth
from .catalog import TASKS, inference_devices
from .config import GPU_PREDICTION_SECONDS, Settings
from .sandbox import RuntimeErrorState
from .serving import Prediction, Unavailable, read_model_manifest, stage_model_files


def run_gpu_prediction(supervisor, body, client):
    busy = "The GPU is busy or unavailable. Choose CPU in the endpoint settings or try again later."
    if not supervisor.gpu_lock.acquire(timeout=0.2):
        raise HTTPException(503, busy)
    deadline = time.monotonic() + GPU_PREDICTION_SECONDS
    claimed = False

    def check():
        if supervisor.shutdown.is_set() or time.monotonic() >= deadline:
            raise Unavailable()

    try:
        check()
        if not supervisor.reconcile_gpu():
            raise HTTPException(503, busy)
        container = f"tune-gpu-req_{uuid4().hex}-1"
        supervisor.report_gpu("serving", "prediction", container)
        claimed = True
        control_url = str(supervisor.client.base_url).rstrip("/")
        row = read_model_manifest(client, control_url, body)
        with tempfile.TemporaryDirectory(prefix="tune-prediction-", dir=supervisor.scratch) as temporary:
            work = Path(temporary)
            inputs, output = work / "input" / "files", work / "output"
            inputs.mkdir(parents=True)
            output.mkdir()
            stage_model_files(client, control_url, body.version, row["manifest"], inputs, check)
            metadata = row["metadata"]
            job = {"kind": "prediction", "task": body.task, "payload": body.payload,
                   "schema": metadata["schema"], "preset": metadata["preset"]}
            (work / "input" / "request.json").write_text(json.dumps(job), encoding="utf-8")
            check()
            process = supervisor.sandbox.launch({"container_id": container, "lane": "gpu"},
                                                work, supervisor.bases, check)
            try:
                while process.poll() is None:
                    check()
                    supervisor.shutdown.wait(0.1)
            finally:
                supervisor.sandbox.stop(process, container)
            report = output / "result.json"
            info = report.lstat()
            if process.returncode or not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024:
                raise Unavailable()
            result = json.loads(report.read_text())
            if result.get("invalid_input"):
                raise HTTPException(422, "Prediction inputs do not match this task.")
            return result["result"]
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 409:
            raise HTTPException(503, "The GPU is reserved for training. Choose CPU or try again later.") from None
        raise HTTPException(503, busy) from None
    except (httpx.HTTPError, OSError, RuntimeErrorState, Unavailable, ValueError, TypeError, KeyError):
        raise HTTPException(503, busy) from None
    finally:
        try:
            if claimed:
                with suppress(httpx.HTTPError):
                    supervisor.reconcile_gpu(shutdown=supervisor.shutdown.is_set())
        finally:
            supervisor.gpu_lock.release()


def create_gpu_app(supervisor, client, settings):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.add_middleware(LimitBody, serving=True)

    @app.post("/internal/predict")
    def predict(request: Request, body: Prediction):
        serving_auth(request)
        if body.task not in TASKS or "gpu" not in inference_devices(body.task):
            raise HTTPException(422, "This task serves predictions on CPU.")
        return run_gpu_prediction(supervisor, body, client)

    return app


@contextmanager
def serve_gpu(supervisor, socket):
    settings = Settings.from_env()
    if socket.is_socket():
        socket.unlink()
    elif socket.exists():
        raise RuntimeError("The GPU inference socket path is already in use.")
    socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with httpx.Client(timeout=4, trust_env=False, headers={"Authorization": f"Bearer {settings.serving_token}"}) as client:
        app = create_gpu_app(supervisor, client, settings)
        server = uvicorn.Server(uvicorn.Config(app, uds=str(socket), log_level="warning", access_log=False,
                                              proxy_headers=False, limit_concurrency=4, timeout_graceful_shutdown=3))
        thread = threading.Thread(target=server.run, name="gpu-inference")
        thread.start()
        try:
            yield
        finally:
            server.should_exit = True
            thread.join()
            if socket.is_socket():
                socket.unlink()
