"""Multi-user account registration and username/password protection for Finetune Studio."""

import base64
import hashlib
import hmac
import os
import re
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import Field, StringConstraints

from . import queue
from .auth import COOKIE, allowed_origin, digest, session, set_session
from .contracts import Contract
from .db import account_lock, audit, new_id
from .privacy import (
    PRIVACY_NOTICE_VERSION,
    decrypt_pii,
    encrypt_pii,
    mask_email,
    record_consent,
)

router = APIRouter()

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_LEN = 32
MAX_USER_FAILURES = 5
MAX_IP_FAILURES = 15
LOCKOUT_SECONDS = 300

Username = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=32, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$"),
]
DisplayName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$"),
]
Password = Annotated[str, StringConstraints(min_length=1, max_length=128)]
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}$")


class RegisterBody(Contract):
    username: Username
    password: Password
    display_name: DisplayName | None = None
    email: str | None = Field(default=None, max_length=160)
    consent_accepted: bool
    consent_version: str = Field(min_length=1, max_length=40)


class PasswordLoginBody(Contract):
    username: Username
    password: Password


class PasswordChangeBody(Contract):
    current_password: Password
    new_password: Password


class AccountDeleteBody(Contract):
    password: Password | None = None
    confirm_erasure: bool = False


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    hash_b64 = base64.urlsafe_b64encode(derived).decode("ascii")
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_b64}${hash_b64}"


_DUMMY_HASH = hash_password("Dummy-Check-Password-99!")


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n_s, r_s, p_s, salt_b64, hash_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(hash_b64.encode("ascii"))
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except (ValueError, TypeError):
        return False


def validate_password_strength(password: str) -> None:
    if any(ord(ch) < 32 for ch in password):
        raise HTTPException(422, "Password cannot contain control characters.")
    if len(password) < 10:
        raise HTTPException(422, "Password must be at least 10 characters long.")
    if not (any(ch.islower() for ch in password) and any(ch.isupper() for ch in password) and any(ch.isdigit() for ch in password)):
        raise HTTPException(422, "Password must include uppercase, lowercase, and numeric characters.")


def _normalize_email(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not EMAIL_RE.fullmatch(cleaned):
        raise HTTPException(422, "Enter a valid email address or leave it blank.")
    return cleaned.lower()


def _client_key(request: Request) -> str:
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def _check_rate_limit(tx, actors: list[tuple[str, int]]) -> None:
    for actor, max_failures in actors:
        row = tx.execute(
            """SELECT failures, window_start + (%s * interval '1 second') > clock_timestamp() AS active,
                      locked_until IS NOT NULL AND locked_until > clock_timestamp() AS locked
               FROM auth_attempts WHERE actor=%s FOR UPDATE""",
            (LOCKOUT_SECONDS, actor),
        ).fetchone()
        if row and (row["locked"] or (row["active"] and row["failures"] >= max_failures)):
            raise HTTPException(
                429,
                "Too many failed sign-in attempts. Wait before trying again.",
                headers={"Retry-After": str(LOCKOUT_SECONDS)},
            )


def _record_failure(tx, actors: list[tuple[str, int]]) -> None:
    for actor, max_failures in actors:
        tx.execute("INSERT INTO auth_attempts(actor) VALUES (%s) ON CONFLICT DO NOTHING", (actor,))
        row = tx.execute(
            """SELECT failures, window_start + (%s * interval '1 second') > clock_timestamp() AS active
               FROM auth_attempts WHERE actor=%s FOR UPDATE""",
            (LOCKOUT_SECONDS, actor),
        ).fetchone()
        failures = (row["failures"] + 1) if row["active"] else 1
        lock_expr = "clock_timestamp() + (%s * interval '1 second')" if failures >= max_failures else "NULL"
        params = (failures, row["active"], LOCKOUT_SECONDS, actor) if failures >= max_failures else (failures, row["active"], actor)
        tx.execute(
            f"""UPDATE auth_attempts
                SET failures=%s,
                    window_start=CASE WHEN %s THEN window_start ELSE clock_timestamp() END,
                    locked_until={lock_expr}
                WHERE actor=%s""",
            params,
        )


def _clear_failures(tx, actor: str) -> None:
    tx.execute("DELETE FROM auth_attempts WHERE actor=%s", (actor,))


@router.get("/auth/methods")
def auth_methods(request: Request):
    settings = request.app.state.settings
    return {
        "password_auth": True,
        "registration_enabled": True,
        "oidc_enabled": bool(settings.oidc_issuer),
        "dev_auth": bool(settings.dev_auth),
        "privacy_notice_version": PRIVACY_NOTICE_VERSION,
    }


@router.post("/auth/register", status_code=201)
def register(request: Request, response: Response, body: RegisterBody):
    if not allowed_origin(request):
        raise HTTPException(403, "The request origin could not be verified.")
    if not body.consent_accepted:
        raise HTTPException(422, "You must read and accept the privacy and data collection notice before registering.")
    if body.consent_version != PRIVACY_NOTICE_VERSION:
        raise HTTPException(422, f"Review and accept the current privacy notice version ({PRIVACY_NOTICE_VERSION}).")
    validate_password_strength(body.password)
    email = _normalize_email(body.email)
    username = body.username
    username_lower = username.lower()
    display_name = body.display_name or username
    user_id = new_id("usr")
    pw_hash = hash_password(body.password)
    state = request.app.state
    email_ciphertext = encrypt_pii(state.settings.key_secret, user_id, email) if email else None

    with state.db.transaction() as tx:
        existing = tx.execute("SELECT 1 FROM users WHERE username_lower=%s", (username_lower,)).fetchone()
        if existing:
            raise HTTPException(409, "That username is already registered.")
        tx.execute(
            """INSERT INTO users(id, username, username_lower, display_name, email_encrypted,
                                 password_hash, consent_version)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (user_id, username, username_lower, display_name, email_ciphertext, pw_hash, body.consent_version),
        )
        record_consent(
            tx,
            user_id,
            "account_registration",
            body.consent_version,
            True,
            subject_id=user_id,
            details={"email_provided": bool(email)},
        )
        audit(tx, user_id, "user.registered", None, user_id)

    sess = set_session(state, response, user_id, display_name)
    return {
        **sess,
        "username": username,
        "email_masked": mask_email(email),
        "consent_version": body.consent_version,
    }


@router.post("/auth/login-password")
def login_password(request: Request, response: Response, body: PasswordLoginBody):
    if not allowed_origin(request):
        raise HTTPException(403, "The request origin could not be verified.")
    state = request.app.state
    username_lower = body.username.lower()
    actors = [(f"user:{username_lower}", MAX_USER_FAILURES), (_client_key(request), MAX_IP_FAILURES)]

    authenticated_user = None
    with state.db.transaction() as tx:
        _check_rate_limit(tx, actors)
        user = tx.execute(
            """SELECT id, username, display_name, password_hash, consent_version
               FROM users WHERE username_lower=%s""",
            (username_lower,),
        ).fetchone()
        if not user:
            verify_password(body.password, _DUMMY_HASH)
            _record_failure(tx, actors)
        elif not verify_password(body.password, user["password_hash"]):
            _record_failure(tx, actors)
            audit(tx, user["id"], "auth.password_failed", None, user["id"])
        else:
            _clear_failures(tx, f"user:{username_lower}")
            audit(tx, user["id"], "auth.password_succeeded", None, user["id"])
            authenticated_user = user

    if not authenticated_user:
        raise HTTPException(401, "Invalid username or password.")

    sess = set_session(state, response, authenticated_user["id"], authenticated_user["display_name"])
    return {**sess, "username": authenticated_user["username"], "consent_version": authenticated_user["consent_version"]}


@router.get("/auth/account")
def get_account(request: Request):
    current = session(request)
    owner = current["owner"]
    state = request.app.state
    with state.db.transaction() as tx:
        user = tx.execute(
            """SELECT id, username, display_name, email_encrypted, consent_version,
                      consent_accepted_at, created_at
               FROM users WHERE id=%s""",
            (owner,),
        ).fetchone()
        consents = tx.execute(
            """SELECT id, scope, consent_version, accepted, subject_id, recorded_at
               FROM user_consents WHERE owner=%s ORDER BY recorded_at DESC LIMIT 25""",
            (owner,),
        ).fetchall()
    email_masked = None
    if user and user["email_encrypted"]:
        email_plain = decrypt_pii(state.settings.key_secret, user["id"], user["email_encrypted"])
        email_masked = mask_email(email_plain)
    if not user:
        return {
            "owner": owner,
            "username": None,
            "display_name": current["name"],
            "auth_type": "sso_or_local",
            "email_masked": None,
            "consent_version": None,
            "consent_accepted_at": None,
            "consents": consents,
        }
    return {
        "owner": user["id"],
        "username": user["username"],
        "display_name": user["display_name"],
        "auth_type": "password",
        "email_masked": email_masked,
        "consent_version": user["consent_version"],
        "consent_accepted_at": user["consent_accepted_at"],
        "created_at": user["created_at"],
        "consents": consents,
    }


@router.post("/auth/password")
def change_password(request: Request, body: PasswordChangeBody):
    current = session(request, csrf=True)
    owner = current["owner"]
    validate_password_strength(body.new_password)
    state = request.app.state
    current_cookie_digest = digest(state.settings.key_secret, request.cookies[COOKIE])
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        user = tx.execute("SELECT id, password_hash FROM users WHERE id=%s FOR UPDATE", (owner,)).fetchone()
        if not user:
            raise HTTPException(400, "Password management is available for registered password accounts.")
        if not verify_password(body.current_password, user["password_hash"]):
            raise HTTPException(401, "Current password is incorrect.")
        new_hash = hash_password(body.new_password)
        tx.execute("UPDATE users SET password_hash=%s, updated_at=clock_timestamp() WHERE id=%s", (new_hash, owner))
        tx.execute("DELETE FROM sessions WHERE owner=%s AND digest<>%s", (owner, current_cookie_digest))
        audit(tx, owner, "user.password_changed", None, owner)
    return {"updated": True}


@router.delete("/auth/account", status_code=202)
@router.post("/auth/account/delete", status_code=202)
def delete_account(request: Request, response: Response, body: AccountDeleteBody):
    current = session(request, csrf=True)
    owner = current["owner"]
    if not body.confirm_erasure:
        raise HTTPException(422, "Confirm account and personal data erasure to continue.")
    state = request.app.state
    with state.db.transaction() as tx:
        account_lock(tx, owner)
        user = tx.execute("SELECT id, username_lower, password_hash FROM users WHERE id=%s FOR UPDATE", (owner,)).fetchone()
        if user:
            if not body.password or not verify_password(body.password, user["password_hash"]):
                raise HTTPException(401, "Verify your password before deleting your account.")
        projects = tx.execute(
            "SELECT id FROM projects WHERE owner=%s AND deleted_at IS NULL FOR UPDATE", (owner,)
        ).fetchall()
        for proj in projects:
            pid = proj["id"]
            tx.execute("UPDATE projects SET deleted_at=clock_timestamp() WHERE id=%s", (pid,))
            jobs = tx.execute(
                """SELECT * FROM jobs WHERE project_id=%s AND parent_job_id IS NULL
                   AND status IN ('queued', 'running') ORDER BY id FOR UPDATE""",
                (pid,),
            ).fetchall()
            for row in jobs:
                queue.cancel(tx, row, "The owner erased their account.", owner)
            tx.execute(
                """UPDATE inference_keys SET revoked_at=clock_timestamp()
                   WHERE revoked_at IS NULL AND endpoint_id IN (SELECT id FROM endpoints WHERE project_id=%s)""",
                (pid,),
            )
            tx.execute(
                """UPDATE compute_devices SET revoked_at=clock_timestamp(), pairing_digest=NULL, token_digest=NULL
                   WHERE project_id=%s AND revoked_at IS NULL""",
                (pid,),
            )
        tx.execute("DELETE FROM sessions WHERE owner=%s", (owner,))
        tx.execute("DELETE FROM user_consents WHERE owner=%s", (owner,))
        if user:
            tx.execute("DELETE FROM auth_attempts WHERE actor=%s", (f"user:{user['username_lower']}",))
            tx.execute("DELETE FROM users WHERE id=%s", (owner,))
        audit(tx, owner, "user.erased", None, owner)
    response.delete_cookie(COOKIE, secure=state.settings.secure_cookies, httponly=True, samesite="lax")
    return {"status": "erased"}
