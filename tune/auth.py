import base64
import hashlib
import hmac
import secrets
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import RedirectResponse

from .db import audit
from .store import PART

router = APIRouter()
COOKIE = "tune_session"
FLOW_COOKIE = "tune_login"
SESSION_SECONDS = 8 * 3600


def digest(secret, value):
    return hmac.new(secret.encode(), value.encode(), hashlib.sha256).hexdigest()


def bearer(request):
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token if scheme.lower() == "bearer" and len(token) <= 200 else ""


def allowed_origin(request):
    origin = request.headers.get("origin")
    settings = request.app.state.settings
    if not origin or origin == settings.public_url:
        return True
    if settings.dev_auth and request.client and request.client.host in {"127.0.0.1", "::1"}:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        return (parsed.scheme in {"http", "https"} and not (parsed.path or parsed.query or parsed.fragment)
                and parsed.username is None and parsed.netloc.lower() == request.headers.get("host", "").lower())
    return False


def session(request, csrf=False):
    state = request.app.state
    cookie = request.cookies.get(COOKIE, "")
    if not cookie or len(cookie) > 120:
        raise HTTPException(401, "Sign in to continue.")
    with state.db.transaction() as tx:
        row = tx.execute("SELECT owner,name,csrf FROM sessions WHERE digest=%s AND expires_at>clock_timestamp()",
                         (digest(state.settings.key_secret, cookie),)).fetchone()
    if not row:
        raise HTTPException(401, "Sign in to continue.")
    if csrf:
        if not allowed_origin(request):
            raise HTTPException(403, "The request origin could not be verified.")
        if not hmac.compare_digest(row["csrf"], request.headers.get("x-csrf-token", "")):
            raise HTTPException(403, "The browser session could not be verified. Refresh and try again.")
    return row


def set_session(state, response, owner, name):
    token = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(24)
    with state.db.transaction() as tx:
        tx.execute("""INSERT INTO sessions(digest,owner,name,csrf,expires_at)
                       VALUES (%s,%s,%s,%s,clock_timestamp()+(%s*interval '1 second'))""",
                   (digest(state.settings.key_secret, token), owner, name, csrf, SESSION_SECONDS))
        audit(tx, owner, "session.created")
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, secure=state.settings.secure_cookies,
                        httponly=True, samesite="lax")
    return {"owner": owner, "name": name, "csrf": csrf}


def worker_auth(request, gpu_only=False):
    settings = request.app.state.settings
    token = bearer(request)
    worker = request.headers.get("x-worker-id", "")
    if PART.fullmatch(worker):
        if hmac.compare_digest(settings.gpu_token, token):
            return "gpu", worker
        if not gpu_only and hmac.compare_digest(settings.cpu_token, token):
            return "cpu", worker
    raise HTTPException(401, "Worker credentials are required.")


def serving_auth(request):
    if not hmac.compare_digest(request.app.state.settings.serving_token, bearer(request)):
        raise HTTPException(401, "Serving credentials are required.")


@router.get("/auth/session")
def get_session(request: Request):
    return session(request)


@router.post("/auth/local")
def local_login(request: Request, response: Response):
    state = request.app.state
    if not state.settings.dev_auth or not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(404, "Local login is disabled.")
    if not allowed_origin(request):
        raise HTTPException(403, "The request origin could not be verified.")
    return set_session(state, response, "local-demo", "Local workspace")


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response):
    session(request, csrf=True)
    state = request.app.state
    with state.db.transaction() as tx:
        tx.execute("DELETE FROM sessions WHERE digest=%s",
                   (digest(state.settings.key_secret, request.cookies[COOKIE]),))
    response.delete_cookie(COOKIE, secure=state.settings.secure_cookies, httponly=True, samesite="lax")


@router.get("/auth/login")
def login(request: Request):
    state = request.app.state
    settings = state.settings
    if not settings.oidc_issuer:
        raise HTTPException(404, "Single sign-on is not configured.")
    flow, verifier, nonce = (secrets.token_urlsafe(48) for _ in range(3))
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    with state.db.transaction() as tx:
        tx.execute("""INSERT INTO login_flows(state,challenge_secret,nonce,expires_at)
                      VALUES (%s,%s,%s,clock_timestamp()+interval '5 minutes')""", (flow, verifier, nonce))
    query = urlencode({
        "client_id": settings.oidc_client, "response_type": "code",
        "scope": "openid profile", "redirect_uri": settings.public_url + "/auth/callback",
        "state": flow, "nonce": nonce, "code_challenge": challenge, "code_challenge_method": "S256",
    })
    response = RedirectResponse(settings.oidc_issuer + "/protocol/openid-connect/auth?" + query, status_code=303)
    response.set_cookie(FLOW_COOKIE, flow, max_age=300, secure=settings.secure_cookies, httponly=True, samesite="lax")
    return response


@router.get("/auth/callback")
def callback(request: Request, code: str = "", state: str = ""):
    app = request.app.state
    settings = app.settings
    if not (settings.oidc_issuer and code and 0 < len(state) <= 120
            and hmac.compare_digest(state, request.cookies.get(FLOW_COOKIE, ""))):
        raise HTTPException(400, "The sign-in request has expired. Start sign-in again.")
    with app.db.transaction() as tx:
        flow = tx.execute("DELETE FROM login_flows WHERE state=%s AND expires_at>clock_timestamp() RETURNING *",
                          (state,)).fetchone()
    if not flow:
        raise HTTPException(400, "The sign-in request has expired. Start sign-in again.")
    oidc = (settings.oidc_internal or settings.oidc_issuer) + "/protocol/openid-connect"
    fields = {
        "grant_type": "authorization_code", "code": code, "client_id": settings.oidc_client,
        "redirect_uri": settings.public_url + "/auth/callback", "code_verifier": flow["challenge_secret"],
    }
    if settings.oidc_secret:
        fields["client_secret"] = settings.oidc_secret
    try:
        reply = httpx.post(oidc + "/token", data=fields, timeout=8, trust_env=False)
        reply.raise_for_status()
        token = reply.json()["id_token"]
        signing_key = jwt.PyJWKClient(oidc + "/certs", timeout=8).get_signing_key_from_jwt(token)
        claims = jwt.decode(token, signing_key.key, algorithms=["RS256"], issuer=settings.oidc_issuer,
                            audience=settings.oidc_client, options={"require": ["exp", "iat", "sub", "nonce"]})
        if not hmac.compare_digest(claims["nonce"], flow["nonce"]) or claims.get("azp", settings.oidc_client) != settings.oidc_client:
            raise ValueError()
    except (httpx.HTTPError, jwt.PyJWTError, KeyError, ValueError, TypeError):
        raise HTTPException(401, "Sign-in could not be verified. Start sign-in again.") from None
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(FLOW_COOKIE, secure=settings.secure_cookies, httponly=True, samesite="lax")
    set_session(app, response, claims["sub"], str(claims.get("name") or claims.get("preferred_username") or "Workspace user")[:100])
    return response
