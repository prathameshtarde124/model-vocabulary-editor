import base64
import hashlib
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from backend.app.api.auth import GoogleAuth, SESSION_COOKIE, STATE_COOKIE
from backend.app.main import create_app


@pytest.fixture
def private_app(tmp_path, monkeypatch):
    for name, value in {
        "GOOGLE_CLIENT_ID": "test-client",
        "GOOGLE_CLIENT_SECRET": "test-secret",
        "MVE_AUTH_SECRET": "fixture-session-signing-key-at-least-32-characters",
        "MVE_AUTH_ORIGIN": "https://mve.example",
        "MVE_AUTH_ALLOWED_EMAILS": "owner@example.com, reviewer@example.com",
    }.items():
        monkeypatch.setenv(name, value)
    with TestClient(create_app(data_dir=tmp_path), base_url="https://mve.example") as client:
        yield client


def start(client, email=None):
    response = client.get(
        "/api/auth/google", params={"email": email} if email else None, follow_redirects=False,
    )
    location = urlsplit(response.headers["location"])
    assert location.hostname == "accounts.google.com"
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "Secure" in response.headers["set-cookie"]
    return {key: values[0] for key, values in parse_qs(location.query).items()}


def test_sign_in_validates_google_and_protects_workspace(private_app, monkeypatch):
    client = private_app
    assert client.get("/api/auth/status").json() == {"configured": True, "required": True, "user": None}
    signed_out = client.get("/api/workspace")
    assert signed_out.status_code == 401
    assert signed_out.headers["cache-control"] == "no-store"
    assert client.post("/api/dataset/demo").status_code == 401

    flow = start(client, "OWNER@example.com")
    assert flow["login_hint"] == "OWNER@example.com"
    assert flow["redirect_uri"] == "https://mve.example/api/auth/callback"
    assert flow["code_challenge_method"] == "S256"
    assert flow["scope"] == "openid email profile"

    def exchange(_auth, code, verifier):
        assert code == "google-code"
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        assert flow["code_challenge"] == challenge
        return {"email": "OWNER@example.com", "email_verified": True, "sub": "subject-123",
                "nonce": flow["nonce"], "name": "Workspace Owner"}

    monkeypatch.setattr(GoogleAuth, "exchange_code", exchange)
    callback = client.get(
        "/api/auth/callback", params={"code": "google-code", "state": flow["state"]}, follow_redirects=False,
    )
    assert callback.headers["location"] == "/"
    assert client.cookies.get(STATE_COOKIE) is None
    assert client.cookies.get(SESSION_COOKIE)
    assert client.get("/api/auth/status").json()["user"]["email"] == "owner@example.com"
    workspace = client.get("/api/workspace")
    assert workspace.status_code == 200
    assert workspace.headers["cache-control"] == "no-store"
    client.post("/api/auth/logout")
    assert client.get("/api/workspace").status_code == 401


@pytest.mark.parametrize(
    ("claim_update", "expected"),
    [({"nonce": "wrong-nonce"}, "expired"), ({"email": "other@example.com"}, "denied"),
     ({"email_verified": False}, "denied")],
)
def test_invalid_google_identity_stays_signed_out(private_app, monkeypatch, claim_update, expected):
    client = private_app
    flow = start(client)
    claims = {"email": "owner@example.com", "email_verified": True, "sub": "subject-123", "nonce": flow["nonce"]}
    monkeypatch.setattr(GoogleAuth, "exchange_code", lambda *_: {**claims, **claim_update})
    callback = client.get(
        "/api/auth/callback", params={"code": "code", "state": flow["state"]}, follow_redirects=False,
    )
    assert callback.headers["location"] == f"/login?signin={expected}"
    assert client.get("/api/workspace").status_code == 401


def test_mismatched_state_never_exchanges_the_code(private_app, monkeypatch):
    client = private_app
    start(client)
    monkeypatch.setattr(GoogleAuth, "exchange_code", lambda *_: pytest.fail("No code exchange is allowed."))
    response = client.get("/api/auth/callback", params={"code": "code", "state": "mismatch✓"}, follow_redirects=False)
    assert response.headers["location"] == "/login?signin=expired"
    assert client.get("/api/workspace").status_code == 401


def test_unconfigured_demo_and_required_setup_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("MVE_REQUIRE_LOGIN", raising=False)
    with TestClient(create_app(data_dir=tmp_path / "demo")) as client:
        assert client.get("/api/auth/status").json() == {"configured": False, "required": False, "user": None}
        assert client.get("/api/workspace").status_code == 200
        assert client.get("/api/auth/google", follow_redirects=False).headers["location"] == "/login?signin=unavailable"

    monkeypatch.setenv("MVE_REQUIRE_LOGIN", "1")
    with TestClient(create_app(data_dir=tmp_path / "required")) as client:
        assert client.get("/api/auth/status").json()["required"]
        assert client.get("/api/workspace").status_code == 503
