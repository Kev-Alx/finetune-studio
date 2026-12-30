"""User consent enforcement and personal information (PII) protection for Finetune Studio."""

import base64
import os
import re
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import APIRouter, HTTPException, Request
from pydantic import Field
from psycopg.types.json import Jsonb

from .auth import session
from .contracts import Contract, Identifier
from .control import dataset_for
from .db import audit, new_id

router = APIRouter()

PRIVACY_NOTICE_VERSION = "2026-12-v1"
PRIVACY_NOTICE = {
    "version": PRIVACY_NOTICE_VERSION,
    "title": "Finetune Studio Privacy & Personal Data Collection Notice",
    "summary": (
        "Before creating an account or uploading data that may contain personal information, "
        "you must review and explicitly consent to how Finetune Studio collects, protects, and deletes your data."
    ),
    "data_collected": [
        "Account identity: username, display name, and salted scrypt password digest (never plaintext).",
        "Optional contact email: encrypted at rest with AES-256-GCM and shown only in masked form.",
        "Consent & security records: consent version/timestamp, session digests, and PII-free audit events.",
        "User-uploaded datasets and trained model artifacts: stored privately per user account and project.",
    ],
    "protections": [
        "Authenticated encryption at rest (AES-256-GCM with HKDF-SHA256 derived key and per-record 96-bit nonce) for optional personal contact fields.",
        "Salted scrypt password hashing, constant-time login checks, and brute-force rate limiting.",
        "Strict owner-level isolation across projects, datasets, jobs, models, API keys, and paired devices.",
        "HttpOnly, SameSite=Lax (Secure over HTTPS) session cookies, CSRF tokens, and no-store cache headers.",
        "BYOD data minimization: paired phones/tablets receive only integer validation predictions/labels, never raw features or test splits.",
        "Automated preview PII scanner to flag accidental emails, phone numbers, SSNs, or payment card numbers before training.",
        "No raw personal data, passwords, or API secrets are written to audit logs or error payloads.",
    ],
    "rights": [
        "View recorded consents and masked profile data at any time.",
        "Update consent preferences or change your password (invalidating other sessions).",
        "Delete individual projects or erase your entire account and associated data.",
    ],
    "dataset_consent_text": (
        "I confirm that I have lawful consent and authority to process any personal information "
        "in this dataset (or that it contains no unauthorized personal information) and acknowledge "
        "Finetune Studio's private storage and PII safeguards."
    ),
    "byod_consent_text": (
        "Paired devices participate only when explicitly opted in per training run. Phones and tablets "
        "receive only integer validation predictions and reference labels."
    ),
}

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "ipv4": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
}


class ConsentSubmission(Contract):
    scope: str = Field(pattern=r"^(account_registration|dataset_upload|byod_compute)$")
    consent_version: str = Field(min_length=1, max_length=40)
    accepted: bool
    subject_id: Identifier | None = None


class DatasetConsentSubmission(Contract):
    consent_version: str = Field(min_length=1, max_length=40)
    consent_accepted: bool
    contains_personal_data: bool = False
    pii_protection_acknowledged: bool = True


class PiiScanRequest(Contract):
    dataset_id: Identifier | None = None
    rows: list[dict[str, Any]] | None = Field(default=None, max_length=50)


def _derive_pii_key(secret: str) -> bytes:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"finetune-studio-salt",
        info=b"finetune-studio-pii-aesgcm",
    )
    return hkdf.derive(secret.encode("utf-8"))


def encrypt_pii(secret: str, owner_id: str, plaintext: str) -> str:
    """Encrypt a personal information field with AES-256-GCM bound to owner_id AAD."""
    key = _derive_pii_key(secret)
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), owner_id.encode("utf-8"))
    return "v1:" + base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")


def decrypt_pii(secret: str, owner_id: str, token: str) -> str:
    """Decrypt a previously AES-256-GCM encrypted personal information field."""
    if not token or not token.startswith("v1:"):
        raise ValueError("Unsupported encrypted payload format.")
    raw = base64.urlsafe_b64decode(token[3:].encode("ascii"))
    if len(raw) < 28:
        raise ValueError("Malformed encrypted payload.")
    nonce, ciphertext = raw[:12], raw[12:]
    key = _derive_pii_key(secret)
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, owner_id.encode("utf-8")).decode("utf-8")
    except InvalidTag as exc:
        raise ValueError("Encrypted personal information failed integrity verification.") from exc


def mask_email(email: str | None) -> str | None:
    """Mask an email address to prevent accidental disclosure in UI or API payloads."""
    if not email or "@" not in email:
        return None
    local, _, domain = email.partition("@")
    if len(local) <= 1:
        masked_local = "*"
    elif len(local) == 2:
        masked_local = local[0] + "*"
    else:
        masked_local = local[0] + "***" + local[-1]
    return f"{masked_local}@{domain}"


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def redact_pii(text: str) -> str:
    """Redact common personal identifiers from diagnostic or error strings."""
    if not text:
        return text
    redacted = PII_PATTERNS["email"].sub("[REDACTED_EMAIL]", text)
    redacted = PII_PATTERNS["ssn"].sub("[REDACTED_SSN]", redacted)

    def _mask_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return "[REDACTED_CARD]" if _passes_luhn(digits) else match.group(0)

    redacted = PII_PATTERNS["credit_card"].sub(_mask_card, redacted)
    redacted = PII_PATTERNS["phone"].sub("[REDACTED_PHONE]", redacted)
    return redacted


def scan_records_for_pii(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Scan preview rows for potential PII patterns without returning any raw values."""
    findings: dict[str, dict[str, int]] = {}
    total_matches = 0
    for row in rows[:50]:
        if not isinstance(row, dict):
            continue
        for column, value in row.items():
            if value is None:
                continue
            text = str(value)
            if not text:
                continue
            for kind, pattern in PII_PATTERNS.items():
                matches = pattern.findall(text)
                if kind == "credit_card":
                    matches = [m for m in matches if _passes_luhn(re.sub(r"\D", "", m))]
                if matches:
                    col_map = findings.setdefault(str(column), {})
                    col_map[kind] = col_map.get(kind, 0) + len(matches)
                    total_matches += len(matches)
    return {
        "rows_scanned": min(len(rows), 50),
        "has_potential_pii": total_matches > 0,
        "total_matches": total_matches,
        "columns": [
            {"column": col, "types": sorted(types.keys()), "match_count": sum(types.values())}
            for col, types in sorted(findings.items())
        ],
        "recommendation": (
            "Potential personal identifiers were detected in preview rows. Exclude or anonymize "
            "those columns before training or sharing validation tasks with paired devices."
            if total_matches > 0
            else "No common personal identifier patterns were detected in the scanned preview rows."
        ),
    }


def record_consent(tx, owner: str, scope: str, version: str, accepted: bool,
                   subject_id: str | None = None, details: dict | None = None) -> dict:
    row = tx.execute(
        """INSERT INTO user_consents(id, owner, scope, consent_version, accepted, subject_id, details)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           RETURNING id, scope, consent_version, accepted, subject_id, recorded_at""",
        (new_id("cns"), owner, scope, version, accepted, subject_id, Jsonb(details or {})),
    ).fetchone()
    audit(tx, owner, "privacy.consent_recorded", None, f"{scope}:{version}:{accepted}")
    return row


@router.get("/auth/privacy-notice")
def privacy_notice():
    return PRIVACY_NOTICE


@router.get("/v1/privacy/status")
def privacy_status(request: Request):
    current = session(request)
    owner = current["owner"]
    with request.app.state.db.transaction() as tx:
        consents = tx.execute(
            """SELECT id, scope, consent_version, accepted, subject_id, recorded_at
               FROM user_consents WHERE owner=%s ORDER BY recorded_at DESC LIMIT 50""",
            (owner,),
        ).fetchall()
    return {
        "notice_version": PRIVACY_NOTICE_VERSION,
        "owner": owner,
        "consents": consents,
    }


@router.post("/v1/privacy/consent", status_code=201)
def submit_consent(request: Request, body: ConsentSubmission):
    current = session(request, csrf=True)
    if body.consent_version != PRIVACY_NOTICE_VERSION:
        raise HTTPException(422, f"Review and accept the current privacy notice version ({PRIVACY_NOTICE_VERSION}).")
    with request.app.state.db.transaction() as tx:
        return record_consent(tx, current["owner"], body.scope, body.consent_version, body.accepted, body.subject_id)


@router.post("/v1/datasets/{dataset_id}/consent", status_code=201)
def record_dataset_consent(request: Request, dataset_id: str, body: DatasetConsentSubmission):
    current = session(request, csrf=True)
    if not body.consent_accepted or not body.pii_protection_acknowledged:
        raise HTTPException(422, "Explicit data-collection and privacy consent is required before processing this dataset.")
    if body.consent_version != PRIVACY_NOTICE_VERSION:
        raise HTTPException(422, f"Review and accept the current privacy notice version ({PRIVACY_NOTICE_VERSION}).")
    with request.app.state.db.transaction() as tx:
        dataset = dataset_for(tx, dataset_id, current["owner"], lock=True)
        row = tx.execute(
            """INSERT INTO dataset_consents(dataset_id, owner, consent_version, contains_personal_data,
                                            pii_protection_acknowledged)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (dataset_id) DO UPDATE
               SET consent_version=EXCLUDED.consent_version,
                   contains_personal_data=EXCLUDED.contains_personal_data,
                   pii_protection_acknowledged=EXCLUDED.pii_protection_acknowledged,
                   recorded_at=clock_timestamp()
               RETURNING dataset_id, consent_version, contains_personal_data,
                         pii_protection_acknowledged, recorded_at""",
            (dataset["id"], current["owner"], body.consent_version,
             body.contains_personal_data, body.pii_protection_acknowledged),
        ).fetchone()
        record_consent(
            tx,
            current["owner"],
            "dataset_upload",
            body.consent_version,
            True,
            subject_id=dataset["id"],
            details={"contains_personal_data": body.contains_personal_data},
        )
    return row


@router.get("/v1/datasets/{dataset_id}/consent")
def get_dataset_consent(request: Request, dataset_id: str):
    current = session(request)
    with request.app.state.db.transaction() as tx:
        dataset_for(tx, dataset_id, current["owner"])
        row = tx.execute(
            """SELECT dataset_id, consent_version, contains_personal_data,
                      pii_protection_acknowledged, pii_scan_summary, recorded_at
               FROM dataset_consents WHERE dataset_id=%s""",
            (dataset_id,),
        ).fetchone()
    return row or {"dataset_id": dataset_id, "recorded": False}


@router.post("/v1/privacy/scan")
def scan_pii(request: Request, body: PiiScanRequest):
    current = session(request, csrf=True)
    rows = body.rows
    if body.dataset_id:
        with request.app.state.db.transaction() as tx:
            dataset = dataset_for(tx, body.dataset_id, current["owner"])
            preview = dataset.get("preview") or {}
            rows = preview.get("rows") or []
            report = scan_records_for_pii(rows)
            tx.execute(
                """UPDATE dataset_consents SET pii_scan_summary=%s WHERE dataset_id=%s""",
                (Jsonb(report), body.dataset_id),
            )
            audit(tx, current["owner"], "privacy.dataset_scanned", dataset["project_id"], body.dataset_id)
        return report
    if rows is None:
        raise HTTPException(422, "Provide either a dataset_id or preview rows to scan.")
    return scan_records_for_pii(rows)
