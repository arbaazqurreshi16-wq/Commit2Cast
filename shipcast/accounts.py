"""Account connections: credential status, saving tokens to the local ``.env``, and OAuth
login flows for YouTube (Google), LinkedIn and X.

Secrets are only ever written to the local ``.env`` (which is forced into ``.gitignore``) and the
running process environment; no API response ever echoes a secret value back.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
import urllib.parse
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from shipcast.models import Platform
from shipcast.publishers.base import HttpClient, UrllibHttpClient
from shipcast.publishers.registry import PUBLISHER_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# Extra, optional settings per platform (shown in the Configure modal).
OPTIONAL_ENV: dict[Platform, tuple[str, ...]] = {
    Platform.X: ("X_CLIENT_ID", "X_CLIENT_SECRET"),
    Platform.LINKEDIN: ("LINKEDIN_CLIENT_ID", "LINKEDIN_CLIENT_SECRET", "LINKEDIN_VERSION"),
    Platform.YOUTUBE: ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_PRIVACY"),
    Platform.INSTAGRAM: ("INSTAGRAM_GRAPH_HOST", "INSTAGRAM_API_VERSION"),
    Platform.GITHUB: ("GITHUB_REPO", "GITHUB_RELEASE_TAG", "GITHUB_RELEASE_DRAFT"),
    Platform.DEVTO: ("DEVTO_PUBLISHED",),
    Platform.HASHNODE: (),
    Platform.HUGGINGFACE: ("HF_REPO_TYPE",),
}
_SECRET_HINTS = ("TOKEN", "SECRET", "KEY")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

DOCS = {
    Platform.X: "https://developer.x.com/en/portal/dashboard",
    Platform.LINKEDIN: "https://www.linkedin.com/developers/apps",
    Platform.YOUTUBE: "https://console.cloud.google.com/apis/credentials",
    Platform.INSTAGRAM: "https://developers.facebook.com/apps/",
    Platform.GITHUB: "https://github.com/settings/personal-access-tokens",
    Platform.DEVTO: "https://dev.to/settings/extensions",
    Platform.HASHNODE: "https://hashnode.com/settings/developer",
    Platform.HUGGINGFACE: "https://huggingface.co/settings/tokens",
}


def is_secret(name: str) -> bool:
    return any(h in name for h in _SECRET_HINTS)


def allowed_env(platform: Platform) -> tuple[str, ...]:
    return PUBLISHER_CLASSES[platform].required_env + OPTIONAL_ENV.get(platform, ())


# --------------------------------------------------------------------------- status


class FieldInfo(BaseModel):
    name: str
    required: bool
    secret: bool
    is_set: bool


class AccountStatus(BaseModel):
    platform: Platform
    connected: bool
    missing: list[str]
    fields: list[FieldInfo]
    oauth_supported: bool
    oauth_ready: bool  # client id/secret configured, so /auth/{platform}/login works
    login_url: str | None
    docs_url: str


def account_status(platform: Platform, env: Mapping[str, str]) -> AccountStatus:
    required = PUBLISHER_CLASSES[platform].required_env
    fields = [FieldInfo(name=n, required=n in required, secret=is_secret(n), is_set=bool(env.get(n)))
              for n in allowed_env(platform)]
    missing = [n for n in required if not env.get(n)]
    flow = OAUTH_FLOWS.get(platform)
    return AccountStatus(
        platform=platform, connected=not missing, missing=missing, fields=fields,
        oauth_supported=flow is not None,
        oauth_ready=bool(flow and flow.client_ready(env)),
        login_url=f"/auth/{platform.value}/login" if flow else None,
        docs_url=DOCS[platform],
    )


def all_account_status(env: Mapping[str, str]) -> list[AccountStatus]:
    return [account_status(p, env) for p in PUBLISHER_CLASSES]


# --------------------------------------------------------------------------- .env file


def ensure_gitignored(env_file: Path) -> None:
    gi = env_file.parent / ".gitignore"
    lines = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    if not any(line.strip() in (".env", "/.env") for line in lines):
        with gi.open("a", encoding="utf-8") as fh:
            fh.write(("\n" if lines and lines[-1] else "") + "# local secrets\n.env\n")


def _quote(value: str) -> str:
    return f'"{value}"' if re.search(r"[\s#'\"]", value) else value


def write_env(env_file: Path, updates: Mapping[str, str | None]) -> None:
    """Upsert (or delete, when value is None) keys in a .env file, keeping other lines."""
    for k, v in updates.items():
        if not _ENV_NAME_RE.match(k):
            raise ValueError(f"invalid variable name {k!r}")
        if v is not None and ("\n" in v or "\r" in v):
            raise ValueError(f"{k} must be a single line")
    env_file.parent.mkdir(parents=True, exist_ok=True)
    ensure_gitignored(env_file)
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    remaining = dict(updates)
    out = []
    for line in lines:
        m = re.match(r"^\s*(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=", line)
        if m and m.group(1) in remaining:
            value = remaining.pop(m.group(1))
            if value is not None:
                out.append(f"{m.group(1)}={_quote(value)}")
            continue
        out.append(line)
    for k, v in remaining.items():
        if v is not None:
            out.append(f"{k}={_quote(v)}")
    tmp = env_file.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(tmp, env_file)
    try:
        os.chmod(env_file, 0o600)
    except OSError:  # e.g. Windows
        pass


def save_credentials(platform: Platform, values: Mapping[str, str], env: MutableMapping[str, str],
                     env_file: Path) -> AccountStatus:
    allowed = set(allowed_env(platform))
    bad = [k for k in values if k not in allowed]
    if bad:
        raise ValueError(f"not a {platform.value} setting: {', '.join(bad)}")
    clean = {k: v.strip() for k, v in values.items() if isinstance(v, str) and v.strip()}
    write_env(env_file, clean)
    env.update(clean)
    return account_status(platform, env)


def disconnect(platform: Platform, env: MutableMapping[str, str], env_file: Path) -> AccountStatus:
    keys = [k for k in allowed_env(platform) if is_secret(k) or k in PUBLISHER_CLASSES[platform].required_env]
    keys = [k for k in keys if not k.endswith(("_CLIENT_ID", "_CLIENT_SECRET"))]  # keep app config
    write_env(env_file, {k: None for k in keys})
    for k in keys:
        env.pop(k, None)
    return account_status(platform, env)


# --------------------------------------------------------------------------- OAuth


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    return verifier, challenge


@dataclass(frozen=True)
class OAuthFlow:
    platform: Platform
    authorize_url: str
    token_url: str
    scopes: str
    client_id_env: str
    client_secret_env: str
    token_env: str
    secret_required: bool = True
    basic_auth: bool = False  # send client credentials as HTTP Basic (X confidential clients)
    extra_auth_params: tuple[tuple[str, str], ...] = ()

    def client_ready(self, env: Mapping[str, str]) -> bool:
        return bool(env.get(self.client_id_env)) and (
            not self.secret_required or bool(env.get(self.client_secret_env)))


OAUTH_FLOWS: dict[Platform, OAuthFlow] = {
    Platform.YOUTUBE: OAuthFlow(
        Platform.YOUTUBE, "https://accounts.google.com/o/oauth2/v2/auth",
        "https://oauth2.googleapis.com/token", "https://www.googleapis.com/auth/youtube.upload",
        "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_ACCESS_TOKEN",
        extra_auth_params=(("access_type", "offline"), ("prompt", "consent")),
    ),
    Platform.LINKEDIN: OAuthFlow(
        Platform.LINKEDIN, "https://www.linkedin.com/oauth/v2/authorization",
        "https://www.linkedin.com/oauth/v2/accessToken", "openid profile w_member_social",
        "LINKEDIN_CLIENT_ID", "LINKEDIN_CLIENT_SECRET", "LINKEDIN_ACCESS_TOKEN",
    ),
    Platform.X: OAuthFlow(
        Platform.X, "https://x.com/i/oauth2/authorize", "https://api.x.com/2/oauth2/token",
        "tweet.read tweet.write users.read media.write offline.access",
        "X_CLIENT_ID", "X_CLIENT_SECRET", "X_USER_ACCESS_TOKEN",
        secret_required=False, basic_auth=True,
    ),
}


class OAuthError(Exception):
    pass


class OAuthManager:
    """Holds pending login states in memory (single local user, short-lived)."""

    STATE_TTL = 600

    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or UrllibHttpClient()
        self.pending: dict[str, dict] = {}

    def start(self, platform: Platform, redirect_uri: str, env: Mapping[str, str]) -> str:
        flow = OAUTH_FLOWS.get(platform)
        if flow is None:
            raise OAuthError(f"{platform.value} has no OAuth login; paste a token instead")
        if not flow.client_ready(env):
            need = [flow.client_id_env] + ([flow.client_secret_env] if flow.secret_required else [])
            raise OAuthError(
                f"Set {' and '.join(need)} first (create an OAuth app at {DOCS[platform]} with "
                f"redirect URI {redirect_uri})")
        now = time.time()
        self.pending = {k: v for k, v in self.pending.items() if now - v["at"] < self.STATE_TTL}
        state = secrets.token_urlsafe(24)
        verifier, challenge = _pkce()
        self.pending[state] = {"platform": platform, "verifier": verifier,
                               "redirect_uri": redirect_uri, "at": now}
        params = {
            "response_type": "code", "client_id": env[flow.client_id_env],
            "redirect_uri": redirect_uri, "scope": flow.scopes, "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256",
            **dict(flow.extra_auth_params),
        }
        return f"{flow.authorize_url}?{urllib.parse.urlencode(params)}"

    def finish(self, platform: Platform, code: str, state: str, env: MutableMapping[str, str],
               env_file: Path) -> AccountStatus:
        pending = self.pending.pop(state, None)
        if not pending or pending["platform"] is not platform:
            raise OAuthError("login session expired or invalid state; start again")
        if time.time() - pending["at"] > self.STATE_TTL:
            raise OAuthError("login session expired; start again")
        flow = OAUTH_FLOWS[platform]
        form = {"grant_type": "authorization_code", "code": code,
                "redirect_uri": pending["redirect_uri"], "code_verifier": pending["verifier"],
                "client_id": env[flow.client_id_env]}
        headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
        secret = env.get(flow.client_secret_env)
        if secret and flow.basic_auth:
            raw = f"{env[flow.client_id_env]}:{secret}".encode()
            headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
        elif secret:
            form["client_secret"] = secret
        resp = self.http.request("POST", flow.token_url, headers=headers,
                                 data=urllib.parse.urlencode(form).encode())
        data = resp.json() or {}
        if resp.status != 200 or not data.get("access_token"):
            detail = data.get("error_description") or data.get("error") or resp.text[:200]
            raise OAuthError(f"{platform.value} token exchange failed (HTTP {resp.status}): {detail}")

        updates = {flow.token_env: data["access_token"]}
        prefix = flow.token_env.rsplit("_ACCESS_TOKEN", 1)[0]
        if data.get("refresh_token"):
            updates[f"{prefix}_REFRESH_TOKEN"] = data["refresh_token"]
        if platform is Platform.LINKEDIN and not env.get("LINKEDIN_AUTHOR_URN"):
            me = self.http.request("GET", "https://api.linkedin.com/v2/userinfo",
                                   headers={"Authorization": f"Bearer {data['access_token']}"})
            sub = (me.json() or {}).get("sub") if me.status == 200 else None
            if sub:
                updates["LINKEDIN_AUTHOR_URN"] = f"urn:li:person:{sub}"
        write_env(env_file, updates)
        env.update(updates)
        return account_status(platform, env)


def redact(obj: object) -> str:
    """JSON dump helper for logs that never includes secret-looking keys."""
    if isinstance(obj, Mapping):
        obj = {k: ("***" if is_secret(str(k)) else v) for k, v in obj.items()}
    return json.dumps(obj, default=str)
