import base64
import hashlib
import os
import re
import secrets
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from google.auth import exceptions as google_errors
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2 import id_token
from itsdangerous import BadData, URLSafeTimedSerializer

GOOGLE_AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
STATE_COOKIE = "mve_oauth_state"
SESSION_COOKIE = "mve_session"
STATE_AGE = 600
SESSION_AGE = 8 * 60 * 60
PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def valid_origin(origin: str) -> bool:
    try:
        url = urlsplit(origin)
        return (
            bool(url.hostname) and not any((url.username, url.password, url.path, url.query, url.fragment))
            and (url.scheme == "https" or url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost"})
        )
    except ValueError:
        return False


class GoogleAuth:
    """Sign in a trusted set of people to the same model workspace."""

    def __init__(self):
        self.client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
        self.client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
        self.origin = os.getenv("MVE_AUTH_ORIGIN", "").strip().rstrip("/")
        secret = os.getenv("MVE_AUTH_SECRET", "")
        self.allowed_emails = {
            address.strip().casefold()
            for address in os.getenv("MVE_AUTH_ALLOWED_EMAILS", "").split(",")
            if EMAIL.fullmatch(address.strip())
        }
        self.configured = bool(
            self.client_id and self.client_secret and len(secret) >= 32
            and self.allowed_emails and valid_origin(self.origin)
        )
        self.required = self.configured or os.getenv("MVE_REQUIRE_LOGIN") == "1"
        self.secure = self.origin.startswith("https://")
        self.redirect_uri = f"{self.origin}/api/auth/callback"
        self.serializer = URLSafeTimedSerializer(secret, signer_kwargs={"digest_method": hashlib.sha256}) if self.configured else None

    def load_cookie(self, request: Request, name: str, max_age: int):
        value = request.cookies.get(name)
        if not self.serializer or not value:
            return None
        try:
            payload = self.serializer.loads(value, salt=name, max_age=max_age)
            return payload if isinstance(payload, dict) else None
        except BadData:
            return None

    def user(self, request: Request):
        session = self.load_cookie(request, SESSION_COOKIE, SESSION_AGE)
        if session and session.get("email") in self.allowed_emails:
            return session
        return None

    def require_user(self, request: Request, response: Response):
        if not self.required:
            return
        if not self.user(request):
            status = 401 if self.configured else 503
            detail = "Sign in to access the workspace." if self.configured else "The workspace sign-in is not configured."
            raise HTTPException(status, detail, headers=PRIVATE_HEADERS)
        response.headers.update(PRIVATE_HEADERS)

    def set_cookie(self, response, name: str, payload: dict, max_age: int):
        response.set_cookie(
            name, self.serializer.dumps(payload, salt=name), max_age=max_age,
            secure=self.secure, httponly=True, samesite="lax", path="/",
        )

    def sign_in(self, email_hint: str | None):
        if not self.configured:
            return self.redirect_to_login("unavailable")
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
        parameters = {
            "client_id": self.client_id, "redirect_uri": self.redirect_uri, "response_type": "code",
            "scope": "openid email profile", "state": state, "nonce": nonce,
            "code_challenge": challenge, "code_challenge_method": "S256",
        }
        if email_hint and EMAIL.fullmatch(email_hint.strip()):
            parameters["login_hint"] = email_hint.strip()
        response = RedirectResponse(f"{GOOGLE_AUTHORIZE}?{urlencode(parameters)}", headers=PRIVATE_HEADERS)
        self.set_cookie(response, STATE_COOKIE, {"state": state, "nonce": nonce, "verifier": verifier}, STATE_AGE)
        return response

    def exchange_code(self, code: str, verifier: str) -> dict:
        response = httpx.post(
            GOOGLE_TOKEN,
            data={
                "code": code, "client_id": self.client_id, "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri, "grant_type": "authorization_code",
                "code_verifier": verifier,
            },
            timeout=15.0,
        )
        response.raise_for_status()
        return id_token.verify_oauth2_token(response.json()["id_token"], GoogleRequest(), self.client_id)

    @staticmethod
    def redirect_to_login(reason: str):
        return RedirectResponse(f"/login?signin={reason}", headers=PRIVATE_HEADERS)

    def finish(self, request: Request, code: str | None, state: str | None, error: str | None):
        flow = self.load_cookie(request, STATE_COOKIE, STATE_AGE)
        if not flow or not state or not secrets.compare_digest(state.encode(), flow["state"].encode()):
            return self.redirect_to_login("expired")
        if error or not code:
            response = self.redirect_to_login("cancelled")
        else:
            try:
                claims = self.exchange_code(code, flow["verifier"])
                email = str(claims.get("email", "")).casefold()
                subject = claims.get("sub")
                if claims.get("nonce") != flow["nonce"] or not isinstance(subject, str) or not subject:
                    response = self.redirect_to_login("expired")
                elif claims.get("email_verified") is not True or email not in self.allowed_emails:
                    response = self.redirect_to_login("denied")
                else:
                    response = RedirectResponse("/", headers=PRIVATE_HEADERS)
                    self.set_cookie(
                        response, SESSION_COOKIE,
                        {"sub": subject, "email": email, "name": str(claims.get("name") or "")[:100]},
                        SESSION_AGE,
                    )
            except (httpx.HTTPError, google_errors.GoogleAuthError, ValueError, KeyError):
                response = self.redirect_to_login("failed")
        response.delete_cookie(STATE_COOKIE, path="/", secure=self.secure, httponly=True, samesite="lax")
        return response

    def router(self):
        router = APIRouter(prefix="/api/auth", include_in_schema=False)

        @router.get("/status")
        def status(request: Request):
            return JSONResponse(
                {"configured": self.configured, "required": self.required, "user": self.user(request)},
                headers=PRIVATE_HEADERS,
            )

        @router.get("/google")
        def google(email: str | None = Query(default=None, max_length=254)):
            return self.sign_in(email)

        @router.get("/callback")
        def callback(
            request: Request,
            code: str | None = Query(default=None, max_length=4096),
            state: str | None = Query(default=None, max_length=128),
            error: str | None = Query(default=None, max_length=128),
        ):
            return self.finish(request, code, state, error)

        @router.post("/logout")
        def logout():
            response = JSONResponse({"user": None}, headers=PRIVATE_HEADERS)
            response.delete_cookie(SESSION_COOKIE, path="/", secure=self.secure, httponly=True, samesite="lax")
            return response

        return router
