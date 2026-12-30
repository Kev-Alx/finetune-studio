"""Remote Server over SSH compute-device enrollment and management for Finetune Studio."""

import ipaddress
import re
import secrets
import shlex
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from pydantic import Field, StringConstraints

from .auth import digest, session
from .contracts import Contract, Identifier, Name
from .db import account_lock, audit, new_id

router = APIRouter(prefix="/v1")

HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
SSH_USER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_.-]{0,31}$")
SAFE_DIR_RE = re.compile(r"^(?:~|/)?[A-Za-z0-9_./-]{1,120}$")

SshHost = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=253)]
SshUser = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)]
RemoteDir = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class NewSshDevice(Contract):
    project_id: Identifier
    name: Name
    ssh_host: SshHost
    ssh_port: int = Field(default=22, ge=1, le=65535)
    ssh_user: SshUser
    remote_dir: RemoteDir = "~/finetune-studio"


def validate_ssh_host(host: str) -> str:
    if host.startswith("-") or any(ch.isspace() for ch in host):
        raise HTTPException(422, "Enter a valid IP address or hostname.")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    if not HOSTNAME_RE.fullmatch(host):
        raise HTTPException(422, "Enter a valid IPv4/IPv6 address or DNS hostname.")
    return host


def validate_ssh_user(user: str) -> str:
    if not SSH_USER_RE.fullmatch(user):
        raise HTTPException(422, "Enter a valid SSH username (letters, digits, _, ., -).")
    return user


def validate_remote_dir(remote_dir: str) -> str:
    if ".." in remote_dir or not SAFE_DIR_RE.fullmatch(remote_dir):
        raise HTTPException(422, "Enter a safe remote project path without '..' or shell characters.")
    return remote_dir


def build_ssh_command(ssh_user: str, ssh_host: str, ssh_port: int, remote_dir: str, studio_origin: str) -> str:
    parsed = urlsplit(studio_origin)
    is_local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    worker_flags = f"--url {shlex.quote(studio_origin)}"
    if is_local:
        worker_flags += " --allow-local-http"
    remote_path = remote_dir if remote_dir.startswith("~/") else shlex.quote(remote_dir)
    remote_cmd = f"cd {remote_path} && python3 -m tune.device_worker {worker_flags}"
    tunnel_flag = ""
    if is_local and parsed.port:
        tunnel_flag = f" -R {parsed.port}:127.0.0.1:{parsed.port}"
    return (
        f"ssh -p {ssh_port}{tunnel_flag} -o StrictHostKeyChecking=accept-new "
        f"{ssh_user}@{ssh_host} {shlex.quote(remote_cmd)}"
    )


@router.post("/devices/ssh", status_code=201)
def enroll_ssh_server(request: Request, body: NewSshDevice):
    owner = session(request, csrf=True)["owner"]
    ssh_host = validate_ssh_host(body.ssh_host)
    ssh_user = validate_ssh_user(body.ssh_user)
    remote_dir = validate_remote_dir(body.remote_dir)
    state = request.app.state
    code = secrets.token_urlsafe(32)

    with state.db.transaction() as tx:
        account_lock(tx, owner)
        project = tx.execute(
            """SELECT id, task FROM projects WHERE id=%s AND owner=%s AND deleted_at IS NULL""",
            (body.project_id, owner),
        ).fetchone()
        if not project:
            raise HTTPException(404, "Project not found.")
        if not project["task"].startswith("tabular-"):
            raise HTTPException(422, "Paired compute servers support tabular projects.")
        count = tx.execute(
            """SELECT count(*) AS count FROM compute_devices
               WHERE project_id=%s AND revoked_at IS NULL
                 AND (pair_until > clock_timestamp() OR token_until > clock_timestamp())""",
            (body.project_id,),
        ).fetchone()["count"]
        if count >= 12:
            raise HTTPException(429, "This project already has 12 active or pending devices.")
        device = tx.execute(
            """INSERT INTO compute_devices(id, project_id, name, kind, pairing_digest, pair_until)
               VALUES (%s, %s, %s, 'laptop', %s, clock_timestamp() + interval '10 minutes')
               RETURNING id, pair_until""",
            (new_id("dev"), body.project_id, body.name, digest(state.settings.key_secret, code)),
        ).fetchone()
        tx.execute(
            """INSERT INTO device_ssh_configs(device_id, ssh_host, ssh_port, ssh_user, remote_dir)
               VALUES (%s, %s, %s, %s, %s)""",
            (device["id"], ssh_host, body.ssh_port, ssh_user, remote_dir),
        )
        audit(tx, owner, "device.ssh_enrollment_created", body.project_id, device["id"])

    origin = request.headers.get("origin") or state.settings.public_url
    return {
        **device,
        "code": code,
        "transport": "ssh",
        "ssh_host": ssh_host,
        "ssh_port": body.ssh_port,
        "ssh_user": ssh_user,
        "remote_dir": remote_dir,
        "ssh_target": f"{ssh_user}@{ssh_host}:{body.ssh_port}",
        "ssh_command": build_ssh_command(ssh_user, ssh_host, body.ssh_port, remote_dir, origin),
    }
