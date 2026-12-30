import base64
import hashlib
import secrets
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from tune.api import create_app
from tune.config import Settings


def test_oidc_sign_in_checks_pkce_nonce_and_sets_secure_session(postgres, tmp_path, monkeypatch):
    settings = Settings(database_url=postgres, object_root=tmp_path, public_url="https://finetune.test",
                        oidc_issuer="https://login.test/realms/finetune", key_secret=secrets.token_hex(),
                        cpu_token=secrets.token_hex(), gpu_token=secrets.token_hex(), serving_token=secrets.token_hex())
    app = create_app(settings, run_maintenance=False)
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with TestClient(app, base_url=settings.public_url) as client:
        login = client.get("/auth/login", follow_redirects=False)
        assert login.status_code == 303
        params = {field: values[0] for field, values in parse_qs(urlparse(login.headers["location"]).query).items()}
        assert params["code_challenge_method"] == "S256"

        def token_exchange(url, data, **kwargs):
            assert url == settings.oidc_issuer + "/protocol/openid-connect/token"
            challenge = base64.urlsafe_b64encode(hashlib.sha256(data["code_verifier"].encode()).digest()).decode().rstrip("=")
            assert challenge == params["code_challenge"]
            now = int(time.time())
            claims = {"iss": settings.oidc_issuer, "sub": "course-user", "aud": "finetune",
                      "iat": now, "exp": now + 60, "nonce": params["nonce"], "name": "Course user"}
            return httpx.Response(200, json={"id_token": jwt.encode(claims, private, algorithm="RS256")},
                                  request=httpx.Request("POST", url))

        monkeypatch.setattr("tune.auth.httpx.post", token_exchange)
        monkeypatch.setattr(jwt.PyJWKClient, "get_signing_key_from_jwt", lambda self, _: SimpleNamespace(key=private.public_key()))
        reply = client.get("/auth/callback", params={"code": "provider-code", "state": params["state"]}, follow_redirects=False)
        assert reply.status_code == 303
        cookies = next(item.lower() for item in reply.headers.get_list("Set-Cookie") if item.startswith("tune_session="))
        assert all(attribute in cookies for attribute in ("secure", "httponly", "samesite=lax"))
        assert client.get("/auth/session").json()["owner"] == "course-user"
        assert client.get("/auth/callback", params={"code": "provider-code", "state": params["state"]}).status_code == 400
        assert client.post("/auth/local").status_code == 404
