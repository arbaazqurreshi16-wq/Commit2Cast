"""Publisher interface, result model and a tiny injectable HTTP client.

Every adapter follows the same contract:

* ``publish(draft, campaign, media_item, dry_run=True) -> PublishResult`` never raises.
* With ``dry_run=True`` **or** missing credentials it returns a simulated result containing the
  request it *would* send (secrets masked) and makes no network call.
* Live mode builds real HTTP requests through ``self.http`` (stdlib ``urllib`` by default, so no
  extra dependency), checks status codes, and turns every failure into
  ``PublishResult(success=False, error_message=..., status_code=...)``.
"""

from __future__ import annotations

import json as jsonlib
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field

from shipcast.generator import full_post_text
from shipcast.models import Campaign, MediaItem, Platform, PlatformPostDraft

USER_AGENT = "Commit2Cast/0.1 (+https://github.com)"


# --------------------------------------------------------------------------- result


class PublishResult(BaseModel):
    platform: Platform
    success: bool
    dry_run: bool
    published_url: str | None = None
    external_id: str | None = None
    error_message: str | None = None
    status_code: int | None = None
    missing_credentials: list[str] = Field(default_factory=list)
    request_preview: dict[str, Any] | None = None
    notes: list[str] = Field(default_factory=list)


class PublishError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------------------------------- HTTP


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    def json(self) -> Any:
        try:
            return jsonlib.loads(self.body or b"null")
        except ValueError:
            return None

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())


class HttpClient(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        data: bytes | None = None,
        timeout: float = 60.0,
    ) -> HttpResponse: ...


class UrllibHttpClient:
    """Minimal stdlib client. HTTP error statuses are returned, not raised."""

    def request(self, method, url, *, headers=None, params=None, json=None, data=None,
                timeout=60.0) -> HttpResponse:
        if params:
            url = f"{url}{'&' if '?' in url else '?'}{urllib.parse.urlencode(params)}"
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        if json is not None:
            data = jsonlib.dumps(json).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                return HttpResponse(resp.status, {k.lower(): v for k, v in resp.headers.items()},
                                    resp.read())
        except urllib.error.HTTPError as exc:
            return HttpResponse(exc.code, {k.lower(): v for k, v in exc.headers.items()},
                                exc.read() or b"")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PublishError(f"network error calling {urllib.parse.urlsplit(url).netloc}: {exc}") from exc


# --------------------------------------------------------------------------- base class


def _mask(value: str) -> str:
    return value[:3] + "…" if len(value) > 6 else "***"


class BasePublisher(ABC):
    platform: Platform
    #: env vars that must be set for a live publish
    required_env: tuple[str, ...] = ()
    #: human-readable description of what a live publish does
    action: str = ""

    def __init__(
        self,
        http: HttpClient | None = None,
        env: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.http: HttpClient = http or UrllibHttpClient()
        self.env: Mapping[str, str] = os.environ if env is None else env
        self.sleep = sleep

    # ---- helpers

    def cfg(self, name: str, default: str | None = None) -> str | None:
        value = self.env.get(name)
        return value if value else default

    def missing_credentials(self) -> list[str]:
        return [name for name in self.required_env if not self.env.get(name)]

    @staticmethod
    def text_for(draft: PlatformPostDraft) -> str:
        return full_post_text(draft)

    def check(self, resp: HttpResponse, ok: tuple[int, ...] = (200, 201), what: str = "") -> Any:
        if resp.status not in ok:
            detail = resp.text.strip().replace("\n", " ")[:300]
            label = f"{self.platform.value} {what}".strip()
            raise PublishError(f"{label} failed: HTTP {resp.status}: {detail}", resp.status)
        return resp.json()

    def masked(self, headers: Mapping[str, str]) -> dict[str, str]:
        secret = {"authorization", "api-key", "x-api-key"}
        return {k: (_mask(v) if k.lower() in secret else v) for k, v in headers.items()}

    # ---- contract

    def publish(
        self,
        draft: PlatformPostDraft,
        campaign: Campaign | None = None,
        media_item: MediaItem | None = None,
        dry_run: bool = True,
    ) -> PublishResult:
        if draft.platform is not self.platform:
            return PublishResult(platform=self.platform, success=False, dry_run=dry_run,
                                 error_message=f"draft is for {draft.platform.value}")
        try:
            preview = self.preview(draft, campaign, media_item)
        except Exception as exc:  # a broken preview must not crash the queue
            preview = {"error": f"could not build request preview: {exc}"}

        missing = self.missing_credentials()
        if dry_run or missing:
            notes = ["dry run: no network call made"]
            if missing and not dry_run:
                notes = [f"live publish simulated: missing credentials {', '.join(missing)}"]
            return PublishResult(
                platform=self.platform, success=True, dry_run=True,
                external_id=f"dryrun-{self.platform.value}-{draft.draft_id}",
                missing_credentials=missing, request_preview=preview, notes=notes,
            )

        try:
            problem = self.precheck(draft, campaign, media_item)
            if problem:
                raise PublishError(problem)
            result = self.publish_live(draft, campaign, media_item)
            result.request_preview = result.request_preview or preview
            return result
        except PublishError as exc:
            return PublishResult(platform=self.platform, success=False, dry_run=False,
                                 error_message=str(exc), status_code=exc.status_code,
                                 request_preview=preview)
        except Exception as exc:  # never let an adapter bug crash the queue
            return PublishResult(platform=self.platform, success=False, dry_run=False,
                                 error_message=f"unexpected {type(exc).__name__}: {exc}",
                                 request_preview=preview)

    def precheck(self, draft: PlatformPostDraft, campaign: Campaign | None,
                 media: MediaItem | None) -> str | None:
        """Return a blocking problem before any network call, or None."""
        return None

    @abstractmethod
    def preview(self, draft: PlatformPostDraft, campaign: Campaign | None,
                media: MediaItem | None) -> dict[str, Any]:
        """Describe the request(s) a live publish would make. Must not do I/O."""

    @abstractmethod
    def publish_live(self, draft: PlatformPostDraft, campaign: Campaign | None,
                     media: MediaItem | None) -> PublishResult:
        """Perform the real publish. Raise PublishError on failure."""

    def ok(self, url: str | None, external_id: str | None, **notes: Any) -> PublishResult:
        return PublishResult(platform=self.platform, success=True, dry_run=False,
                             published_url=url, external_id=external_id,
                             notes=[f"{k}: {v}" for k, v in notes.items()])


def read_bytes(media: MediaItem) -> bytes:
    try:
        with open(media.local_path, "rb") as fh:
            return fh.read()
    except OSError as exc:
        raise PublishError(f"cannot read media file {media.local_path}: {exc}") from exc


def guess_mime(media: MediaItem) -> str:
    fmt = (media.format or "").lower()
    return {
        "jpeg": "image/jpeg", "jpg": "image/jpeg", "png": "image/png", "gif": "image/gif",
        "webp": "image/webp", "mp4": "video/mp4", "mov": "video/quicktime",
    }.get(fmt, "application/octet-stream")
