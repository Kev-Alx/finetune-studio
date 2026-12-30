"""Pair a remote SSH server or Linux workstation with an opted-in Finetune Studio tabular project."""
import argparse
import getpass
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event
from urllib.parse import urlsplit

import httpx


def run(client, executor, job, stop):
    from .tabular import candidate_predictions

    prefix = f"/v1/device-worker/jobs/{job['job_id']}/{job['generation']}"
    complete = False
    try:
        payload = client.get(prefix + "/work").raise_for_status().json()
        strength = payload.get("strength")
        print(
            f"[worker] Claimed {job['job_id']} (attempt {job['generation']}, C/alpha={strength}) — fitting...",
            flush=True,
        )
        future = executor.submit(
            candidate_predictions,
            job["task"],
            payload["features"],
            payload["train"],
            payload["validation"],
            strength,
            payload["seed"],
            payload["labels"],
        )
        interval = max(1, job["lease_seconds"] / 3)
        while not stop.is_set():
            try:
                predictions = future.result(timeout=interval)
                client.post(prefix + "/complete", json={"result": {"predictions": predictions}}).raise_for_status()
                complete = True
                print(
                    f"[worker] Submitted {len(predictions)} predictions for {job['job_id']} (C/alpha={strength}) -> HTTP 200",
                    flush=True,
                )
                return
            except TimeoutError:
                client.post(prefix + "/heartbeat", json={"progress": 0.5}).raise_for_status()
    finally:
        if not complete:
            try:
                client.post(prefix + "/release")
            except httpx.HTTPError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Studio HTTPS origin (or loopback URL via SSH reverse tunnel)")
    parser.add_argument("--allow-local-http", action="store_true", help="Allow HTTP for loopback / SSH-tunneled dev")
    parser.add_argument("--code-env", default="", help="Optional env var name holding the one-time pairing code")
    parser.add_argument("--poll-seconds", type=float, default=1.0, help="Polling interval when idle")
    args = parser.parse_args()

    address = urlsplit(args.url)
    if (
        not address.hostname
        or address.username
        or address.password
        or address.query
        or address.fragment
        or address.path not in ("", "/")
    ):
        parser.error("Pass the Studio origin without credentials or a path.")
    if address.scheme != "https" and not (
        args.allow_local_http and address.scheme == "http" and address.hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        parser.error("Pair using HTTPS (or loopback with --allow-local-http).")

    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "2")

    code = os.environ.get(args.code_env, "").strip() if args.code_env else ""
    if not code:
        if sys.stdin.isatty():
            code = getpass.getpass("Pairing code from My Devices: ").strip()
        else:
            code = sys.stdin.readline().strip()

    stop = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())

    with httpx.Client(base_url=args.url, timeout=25, trust_env=False) as client, ThreadPoolExecutor(max_workers=1) as executor:
        try:
            response = client.post("/v1/device-worker/pair", json={"code": code, "kind": "laptop"}).raise_for_status()
        except httpx.HTTPError:
            raise SystemExit("Pairing failed. Check the Studio URL and use a fresh server/laptop pairing code.") from None
        device = response.json()
        client.headers["Authorization"] = "Bearer " + device["token"]
        print(f"[paired] {device['name']} connected to project '{device['project_name']}'. Waiting for candidate fits...", flush=True)
        while not stop.is_set():
            try:
                job = client.post("/v1/device-worker/claim").raise_for_status().json()
                if job:
                    run(client, executor, job, stop)
                    continue
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 401:
                    raise SystemExit("[revoked] Device access expired or was revoked. Pair again to continue.") from None
                print(f"[warn] Work request returned HTTP {error.response.status_code}. Retrying...", flush=True)
            except (httpx.RequestError, ValueError, FloatingPointError) as error:
                print(f"[warn] Work interrupted ({type(error).__name__}). Retrying...", flush=True)
            stop.wait(max(0.4, args.poll_seconds))


if __name__ == "__main__":
    main()
