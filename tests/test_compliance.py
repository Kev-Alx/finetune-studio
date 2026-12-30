"""Compliance test suite for Finetune Studio: multi-user registration, password auth, consent, and PII protection."""

import csv
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tune.api import create_app
from tune.config import Settings
from tune.privacy import PRIVACY_NOTICE_VERSION, decrypt_pii, encrypt_pii, mask_email, redact_pii, scan_records_for_pii

from test_coordination import call, register, submit, worker


@pytest.fixture
def stack(postgres, tmp_path):
    settings = Settings(
        database_url=postgres,
        object_root=tmp_path / "objects",
        base_root=tmp_path / "bases",
        key_secret=secrets.token_hex(32),
        cpu_token=secrets.token_hex(32),
        gpu_token=secrets.token_hex(32),
        serving_token=secrets.token_hex(32),
        serving_urls=("http://replica-a", "http://replica-b"),
        dev_auth=True,
        retry_delay=0,
        gpu_tasks=frozenset({"text-classification"}),
    )
    app = create_app(settings, run_maintenance=False)
    with TestClient(app) as client:
        with app.state.db.transaction() as tx:
            tx.execute(
                "TRUNCATE device_ssh_configs, auth_attempts, dataset_consents, user_consents, users, "
                "audit_log, predictions_in_flight, prediction_limits, sessions, login_flows, projects CASCADE"
            )
            tx.execute("UPDATE gpu_slot SET state='offline',job_id=NULL,generation=NULL,container_id=NULL,reason='Offline'")
        yield client, app.state


def register_user(client, username, password, email=None, display_name=None):
    payload = {
        "username": username,
        "password": password,
        "consent_accepted": True,
        "consent_version": PRIVACY_NOTICE_VERSION,
    }
    if email is not None:
        payload["email"] = email
    if display_name is not None:
        payload["display_name"] = display_name
    resp = client.post("/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    cookie = resp.cookies["tune_session"]
    body = resp.json()
    headers = {"Cookie": f"tune_session={cookie}", "X-CSRF-Token": body["csrf"]}
    return body, headers


def test_registration_requires_explicit_consent_and_protects_pii(stack):
    client, state = stack

    # Unauthenticated identity check before serving
    assert client.get("/v1/projects").status_code == 401
    assert client.get("/auth/account").status_code == 401
    assert client.get("/v1/devices").status_code == 401

    # Public privacy notice is readable before registration
    notice = call(client, "GET", "/auth/privacy-notice", 200)
    assert notice["version"] == PRIVACY_NOTICE_VERSION
    assert notice["protections"] and notice["data_collected"]

    # Reject registration without consent
    call(client, "POST", "/auth/register", 422, json={
        "username": "kevin_ndhu",
        "password": "StrongPassword123",
        "email": "kevin@ndhu.edu.tw",
        "consent_accepted": False,
        "consent_version": PRIVACY_NOTICE_VERSION,
    })
    # Reject stale consent version
    call(client, "POST", "/auth/register", 422, json={
        "username": "kevin_ndhu",
        "password": "StrongPassword123",
        "consent_accepted": True,
        "consent_version": "old-version",
    })
    # Reject weak password
    call(client, "POST", "/auth/register", 422, json={
        "username": "kevin_ndhu",
        "password": "short",
        "consent_accepted": True,
        "consent_version": PRIVACY_NOTICE_VERSION,
    })

    # Valid registration with explicit consent and optional PII email
    raw_email = "kevin@ndhu.edu.tw"
    raw_password = "StrongPassword123"
    body, headers = register_user(client, "Kevin_NDHU", raw_password, email=raw_email, display_name="Kevin NDHU")
    assert body["username"] == "Kevin_NDHU"
    assert body["email_masked"] == mask_email(raw_email) == "k***n@ndhu.edu.tw"
    assert raw_email not in str(body)
    assert raw_password not in str(body)

    # Duplicate username (case-insensitive) rejected
    call(client, "POST", "/auth/register", 409, json={
        "username": "kevin_ndhu",
        "password": "AnotherPassword456",
        "consent_accepted": True,
        "consent_version": PRIVACY_NOTICE_VERSION,
    })

    # Verify cryptographic protections directly in PostgreSQL
    with state.db.transaction() as tx:
        user_row = tx.execute("SELECT * FROM users WHERE id=%s", (body["owner"],)).fetchone()
        assert user_row["password_hash"].startswith("scrypt$16384$8$1$")
        assert raw_password not in user_row["password_hash"]
        assert user_row["email_encrypted"].startswith("v1:")
        assert raw_email not in user_row["email_encrypted"]
        assert "ndhu.edu.tw" not in user_row["email_encrypted"]
        # Decrypt with matching AAD succeeds; wrong owner AAD fails
        assert decrypt_pii(state.settings.key_secret, body["owner"], user_row["email_encrypted"]) == raw_email
        with pytest.raises(ValueError):
            decrypt_pii(state.settings.key_secret, "usr_wrong_owner", user_row["email_encrypted"])
        # Consent audit record exists
        consents = tx.execute("SELECT * FROM user_consents WHERE owner=%s", (body["owner"],)).fetchall()
        assert len(consents) == 1 and consents[0]["scope"] == "account_registration" and consents[0]["accepted"] is True
        # Audit log never leaks raw email or password
        audits = tx.execute("SELECT * FROM audit_log").fetchall()
        audit_blob = str(audits)
        assert raw_email not in audit_blob and raw_password not in audit_blob

    # Profile endpoint returns masked email and consent trail
    profile = call(client, "GET", "/auth/account", 200, headers)
    assert profile["email_masked"] == "k***n@ndhu.edu.tw"
    assert profile["consent_version"] == PRIVACY_NOTICE_VERSION
    assert len(profile["consents"]) == 1


def test_password_login_bruteforce_protection_and_anti_enumeration(stack):
    client, _ = stack
    register_user(client, "bob_student", "SecurePass2026!")

    # Non-existent user vs wrong password produce identical generic error
    missing = client.post("/auth/login-password", json={"username": "nonexistent_user", "password": "WrongPassword9"})
    wrong = client.post("/auth/login-password", json={"username": "bob_student", "password": "WrongPassword9"})
    assert missing.status_code == 401 and wrong.status_code == 401
    assert missing.json()["detail"] == wrong.json()["detail"] == "Invalid username or password."

    # 4 more wrong attempts hit the 5-failure lockout threshold -> 429
    for _ in range(4):
        resp = client.post("/auth/login-password", json={"username": "bob_student", "password": "WrongPassword9"})
        assert resp.status_code == 401
    locked = client.post("/auth/login-password", json={"username": "bob_student", "password": "SecurePass2026!"})
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) >= 60

    # Different user still signs in cleanly
    register_user(client, "carol_student", "CarolStrong99")
    ok = client.post("/auth/login-password", json={"username": "CAROL_STUDENT", "password": "CarolStrong99"})
    assert ok.status_code == 200
    assert ok.json()["username"] == "carol_student"


def test_multi_user_isolation_between_registered_accounts(stack, tmp_path):
    client, state = stack
    alice_body, alice = register_user(client, "student_a", "AliceSecure2026")
    _, bob = register_user(client, "student_b", "BobSecure2026")

    # Alice creates a project, uploads sample dataset, records dataset consent, validates, trains, publishes
    project = call(client, "POST", "/v1/projects", 201, alice, json={"name": "Alice Churn", "task": "tabular-classification"})["id"]
    dataset_id = call(client, "POST", f"/v1/projects/{project}/datasets/sample", 201, alice)["id"]
    call(client, "POST", f"/v1/datasets/{dataset_id}/consent", 201, alice, json={
        "consent_version": PRIVACY_NOTICE_VERSION,
        "consent_accepted": True,
        "contains_personal_data": False,
        "pii_protection_acknowledged": True,
    })
    call(client, "POST", f"/v1/datasets/{dataset_id}/complete", 202, alice,
         json={"features": {"monthly_usage": "numeric", "plan": "categorical"}})

    auth = worker(state)
    attempt = call(client, "POST", "/internal/claim", 200, auth)
    from test_coordination import attempt_url, commit
    from tune.data import validate
    import json

    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    for entry in attempt["inputs"]:
        resp = client.get(attempt_url(attempt) + "/inputs/" + entry["name"], headers=auth)
        assert resp.status_code == 200
        (raw / entry["name"]).write_bytes(resp.content)
    val_result = validate(raw, out, state.settings.base_root, "tabular-classification", attempt["config"])
    version_id, _ = commit(client, attempt, auth, out, val_result)
    document = json.loads((out / "dataset.json").read_bytes())

    job_id = call(client, "POST", "/v1/jobs", 202, {**alice, "Idempotency-Key": "alice-run"},
                  json={"dataset_version_id": version_id, "preset_id": "light"})["job_id"]
    train_attempt = call(client, "POST", "/internal/claim", 200, auth)
    model_id, _ = register(client, auth, train_attempt, tmp_path / "model", document)
    endpoint_id = call(client, "POST", f"/v1/projects/{project}/endpoints", 201, alice,
                       json={"name": "Alice API", "model_version_id": model_id})["id"]
    device = call(client, "POST", "/v1/devices", 201, alice,
                  json={"project_id": project, "name": "Alice Phone", "kind": "browser"})

    # Bob cannot read or mutate ANY of Alice's resources (all return 404 to prevent existence disclosure)
    assert call(client, "GET", "/v1/projects", 200, bob) == []
    call(client, "GET", f"/v1/projects/{project}", 404, bob)
    call(client, "GET", f"/v1/datasets/{dataset_id}", 404, bob)
    call(client, "GET", f"/v1/datasets/{dataset_id}/consent", 404, bob)
    call(client, "GET", f"/v1/jobs/{job_id}", 404, bob)
    call(client, "GET", f"/v1/endpoints/{endpoint_id}", 404, bob)
    call(client, "DELETE", f"/v1/devices/{device['id']}", 404, bob)
    call(client, "POST", "/v1/devices", 404, bob, json={"project_id": project, "name": "Intruder", "kind": "browser"})
    assert alice_body["owner"] != ""


def test_dataset_consent_pii_scanner_and_redaction(stack):
    client, state = stack
    _, alice = register_user(client, "privacy_tester", "PrivacyPass2026")
    project = call(client, "POST", "/v1/projects", 201, alice, json={"name": "PII Check", "task": "tabular-classification"})["id"]
    dataset_id = call(client, "POST", f"/v1/projects/{project}/datasets/sample", 201, alice)["id"]

    # Consent rejection when not accepted
    call(client, "POST", f"/v1/datasets/{dataset_id}/consent", 422, alice, json={
        "consent_version": PRIVACY_NOTICE_VERSION,
        "consent_accepted": False,
        "contains_personal_data": True,
        "pii_protection_acknowledged": True,
    })

    # Consent accepted
    recorded = call(client, "POST", f"/v1/datasets/{dataset_id}/consent", 201, alice, json={
        "consent_version": PRIVACY_NOTICE_VERSION,
        "consent_accepted": True,
        "contains_personal_data": True,
        "pii_protection_acknowledged": True,
    })
    assert recorded["contains_personal_data"] is True

    # PII scanner flags sensitive identifiers without returning raw PII values
    sensitive_rows = [
        {"customer_email": "jane.doe@example.org", "phone": "0912-345-678", "notes": "SSN 123-45-6789 IP 192.168.1.42", "target": "active"},
        {"customer_email": "john@company.com", "phone": "+1 415-555-0199", "notes": "Normal order 1024", "target": "inactive"},
    ]
    report = call(client, "POST", "/v1/privacy/scan", 200, alice, json={"rows": sensitive_rows})
    assert report["has_potential_pii"] is True
    assert report["total_matches"] >= 5
    flagged_cols = {item["column"]: set(item["types"]) for item in report["columns"]}
    assert "email" in flagged_cols["customer_email"]
    assert "phone" in flagged_cols["phone"]
    assert {"ssn", "ipv4"} <= flagged_cols["notes"]
    # Raw PII must never be echoed back in scan output
    report_str = str(report)
    assert "jane.doe@example.org" not in report_str
    assert "123-45-6789" not in report_str
    assert "192.168.1.42" not in report_str

    # Real demo CSV has zero PII
    demo_csv = Path(__file__).resolve().parent.parent / "data" / "customer-activity-demo.csv"
    with demo_csv.open(encoding="utf-8") as fh:
        demo_rows = list(csv.DictReader(fh))
    clean_report = scan_records_for_pii(demo_rows)
    assert clean_report["has_potential_pii"] is False
    assert clean_report["total_matches"] == 0

    # Text redaction helper scrubs emails, SSNs, and phones
    redacted = redact_pii("Contact jane.doe@example.org or 123-45-6789 at 415-555-0199 for order #42")
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "order #42" in redacted
    assert "jane.doe@example.org" not in redacted

    # Encryption round-trip smoke check
    token = encrypt_pii(state.settings.key_secret, "usr_demo", "secret@ndhu.edu.tw")
    assert decrypt_pii(state.settings.key_secret, "usr_demo", token) == "secret@ndhu.edu.tw"


def test_password_change_session_revocation_and_account_erasure(stack):
    client, state = stack
    body, session_1 = register_user(client, "erasure_user", "InitialPass2026", email="erase@ndhu.edu.tw")

    # Open a second session via password login
    login_resp = client.post("/auth/login-password", json={"username": "erasure_user", "password": "InitialPass2026"})
    assert login_resp.status_code == 200
    session_2 = {
        "Cookie": f"tune_session={login_resp.cookies['tune_session']}",
        "X-CSRF-Token": login_resp.json()["csrf"],
    }

    # Create a project + paired device under this account
    project = call(client, "POST", "/v1/projects", 201, session_1, json={"name": "Disposable", "task": "tabular-classification"})["id"]
    invite = call(client, "POST", "/v1/devices", 201, session_1, json={"project_id": project, "name": "My Phone", "kind": "browser"})
    paired = call(client, "POST", "/v1/device-worker/pair", 200, json={"code": invite["code"], "kind": "browser"})
    dev_auth = {"Authorization": "Bearer " + paired["token"]}

    # Change password from session_1 -> invalidates session_2
    call(client, "POST", "/auth/password", 401, session_1,
         json={"current_password": "WrongPassword1", "new_password": "UpdatedPass2026"})
    call(client, "POST", "/auth/password", 200, session_1,
         json={"current_password": "InitialPass2026", "new_password": "UpdatedPass2026"})
    call(client, "GET", "/auth/session", 200, session_1)
    call(client, "GET", "/auth/session", 401, session_2)
    assert client.post("/auth/login-password", json={"username": "erasure_user", "password": "InitialPass2026"}).status_code == 401
    assert client.post("/auth/login-password", json={"username": "erasure_user", "password": "UpdatedPass2026"}).status_code == 200

    # Account erasure requires confirmation + current password
    call(client, "POST", "/auth/account/delete", 422, session_1, json={"password": "UpdatedPass2026", "confirm_erasure": False})
    call(client, "POST", "/auth/account/delete", 401, session_1, json={"password": "WrongPassword1", "confirm_erasure": True})
    call(client, "POST", "/auth/account/delete", 202, session_1, json={"password": "UpdatedPass2026", "confirm_erasure": True})

    # Verify complete erasure: session invalid, login rejected, paired device revoked, user & consent rows removed
    call(client, "GET", "/auth/session", 401, session_1)
    call(client, "POST", "/v1/device-worker/claim", 401, dev_auth)
    assert client.post("/auth/login-password", json={"username": "erasure_user", "password": "UpdatedPass2026"}).status_code == 401
    with state.db.transaction() as tx:
        assert tx.execute("SELECT 1 FROM users WHERE id=%s", (body["owner"],)).fetchone() is None
        assert tx.execute("SELECT 1 FROM user_consents WHERE owner=%s", (body["owner"],)).fetchone() is None
        proj = tx.execute("SELECT deleted_at FROM projects WHERE id=%s", (project,)).fetchone()
        assert proj["deleted_at"] is not None


def test_ssh_server_enrollment_validation_pairing_and_candidate_fit(stack, tmp_path):
    client, state = stack
    _, kevin = register_user(client, "kevin_ssh", "KevinSsh2026!", email="kevin@ndhu.edu.tw", display_name="Kevin NDHU")
    _, intruder = register_user(client, "other_user", "OtherUser2026!")

    project = call(client, "POST", "/v1/projects", 201, kevin,
                   json={"name": "SSH Tabular Demo", "task": "tabular-classification"})["id"]

    # Reject shell injection / invalid host / invalid port / invalid user / cross-user access
    call(client, "POST", "/v1/devices/ssh", 422, kevin, json={
        "project_id": project, "name": "Bad Host", "ssh_host": "134.208.3.83;rm -rf /", "ssh_port": 22481, "ssh_user": "kevin",
    })
    call(client, "POST", "/v1/devices/ssh", 422, kevin, json={
        "project_id": project, "name": "Bad Flag", "ssh_host": "-oProxyCommand=evil", "ssh_port": 22481, "ssh_user": "kevin",
    })
    call(client, "POST", "/v1/devices/ssh", 422, kevin, json={
        "project_id": project, "name": "Bad Port", "ssh_host": "134.208.3.83", "ssh_port": 70000, "ssh_user": "kevin",
    })
    call(client, "POST", "/v1/devices/ssh", 422, kevin, json={
        "project_id": project, "name": "Bad Dir", "ssh_host": "134.208.3.83", "ssh_port": 22481, "ssh_user": "kevin",
        "remote_dir": "~/a;id",
    })
    call(client, "POST", "/v1/devices/ssh", 404, intruder, json={
        "project_id": project, "name": "Cross User", "ssh_host": "134.208.3.83", "ssh_port": 22481, "ssh_user": "kevin",
    })

    # Enroll real remote SSH server at 134.208.3.83:22481
    enrolled = call(client, "POST", "/v1/devices/ssh", 201, kevin, json={
        "project_id": project,
        "name": "NDHU SSH Server",
        "ssh_host": "134.208.3.83",
        "ssh_port": 22481,
        "ssh_user": "kevin",
        "remote_dir": "~/finetune-studio",
    })
    assert enrolled["transport"] == "ssh"
    assert enrolled["ssh_target"] == "kevin@134.208.3.83:22481"
    assert "ssh -p 22481" in enrolled["ssh_command"]
    assert "kevin@134.208.3.83" in enrolled["ssh_command"]
    assert "tune.device_worker" in enrolled["ssh_command"]

    # Pair with single-use code (replay rejected with 404)
    paired = call(client, "POST", "/v1/device-worker/pair", 200, json={"code": enrolled["code"], "kind": "laptop"})
    call(client, "POST", "/v1/device-worker/pair", 404, json={"code": enrolled["code"], "kind": "laptop"})
    ssh_auth = {"Authorization": "Bearer " + paired["token"]}

    # Validate dataset & submit distributed sweep with paired devices enabled
    ds = call(client, "POST", f"/v1/projects/{project}/datasets/sample", 201, kevin)["id"]
    call(client, "POST", f"/v1/datasets/{ds}/complete", 202, kevin,
         json={"features": {"monthly_usage": "numeric", "plan": "categorical"}})
    srv = worker(state)
    val_att = call(client, "POST", "/internal/claim", 200, srv)
    from test_coordination import attempt_url, commit
    from tune.data import validate
    from tune.tabular import candidate_predictions

    raw, out = tmp_path / "ssh_raw", tmp_path / "ssh_out"
    raw.mkdir()
    out.mkdir()
    for entry in val_att["inputs"]:
        resp = client.get(attempt_url(val_att) + "/inputs/" + entry["name"], headers=srv)
        assert resp.status_code == 200
        (raw / entry["name"]).write_bytes(resp.content)
    version_id, _ = commit(client, val_att, srv, out, validate(raw, out, state.settings.base_root, "tabular-classification", val_att["config"]))

    call(client, "POST", "/v1/jobs", 202, {**kevin, "Idempotency-Key": "ssh-sweep"},
         json={"dataset_version_id": version_id, "preset_id": "balanced", "distributed": True, "use_devices": True})

    # SSH server claims and executes a real candidate fit without seeing test split or validation targets
    claimed = call(client, "POST", "/v1/device-worker/claim", 200, ssh_auth)
    assert claimed["kind"] == "candidate"
    work = call(client, "GET", f"/v1/device-worker/jobs/{claimed['job_id']}/{claimed['generation']}/work", 200, ssh_auth)
    assert "test" not in work and all("target" not in row for row in work["validation"])
    preds = candidate_predictions(claimed["task"], work["features"], work["train"], work["validation"],
                                  work["strength"], work["seed"], work["labels"])
    call(client, "POST", f"/v1/device-worker/jobs/{claimed['job_id']}/{claimed['generation']}/complete", 200, ssh_auth,
         json={"result": {"predictions": preds}})

    # devices list reports SSH metadata and online status
    devices = call(client, "GET", "/v1/devices", 200, kevin)
    assert len(devices) == 1
    assert devices[0]["transport"] == "ssh"
    assert devices[0]["ssh_host"] == "134.208.3.83"
    assert devices[0]["ssh_port"] == 22481
    assert devices[0]["status"] == "online"
    assert call(client, "GET", "/v1/devices", 200, intruder) == []
