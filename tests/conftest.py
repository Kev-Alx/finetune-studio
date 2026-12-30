import secrets

import pytest
from fastapi.testclient import TestClient
from pgserver import get_server

from tune.api import create_app
from tune.auth import COOKIE, digest
from tune.config import Settings


@pytest.fixture(scope="session")
def postgres(tmp_path_factory):
    return get_server(tmp_path_factory.mktemp("postgres")).get_uri()


@pytest.fixture
def stack(postgres, tmp_path):
    settings = Settings(
        database_url=postgres, object_root=tmp_path / "objects", base_root=tmp_path / "bases",
        key_secret=secrets.token_hex(32), cpu_token=secrets.token_hex(32),
        gpu_token=secrets.token_hex(32), serving_token=secrets.token_hex(32),
        serving_urls=("http://replica-a", "http://replica-b"),
        dev_auth=True, retry_delay=0, gpu_tasks=frozenset({"text-classification"}),
    )
    app = create_app(settings, run_maintenance=False)
    with TestClient(app) as client:
        with app.state.db.transaction() as tx:
            tx.execute("TRUNCATE audit_log, predictions_in_flight, prediction_limits, sessions, login_flows, projects CASCADE")
            tx.execute("UPDATE gpu_slot SET state='offline',job_id=NULL,generation=NULL,container_id=NULL,reason='Offline'")
        identities = {}
        for who in ("alice", "bob"):
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
            with app.state.db.transaction() as tx:
                tx.execute("INSERT INTO sessions(digest,owner,name,csrf,expires_at) VALUES (%s,%s,%s,%s,clock_timestamp()+interval '1 day')",
                           (digest(settings.key_secret, token), who, who, csrf))
            identities[who] = {"Cookie": f"{COOKIE}={token}", "X-CSRF-Token": csrf}
        yield client, app.state, identities
