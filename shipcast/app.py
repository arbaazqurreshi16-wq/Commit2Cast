"""FastAPI review service + one-click approval dashboard.

Run with ``uv run python -m shipcast.cli serve --port 8000`` and open http://127.0.0.1:8000/.
"""

from __future__ import annotations

import html
import os
from collections.abc import MutableMapping
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator

from shipcast import __version__, db
from shipcast.accounts import (
    DEFAULT_ENV_FILE,
    AccountStatus,
    OAuthError,
    OAuthManager,
    account_status,
    all_account_status,
    disconnect,
    save_credentials,
)
from shipcast.generator import generate_campaign_drafts, revalidate_draft
from shipcast.media_studio import generate_campaign_media, link_generated_media
from shipcast.models import Campaign, MediaItem, Platform, PlatformPostDraft, ProjectBrief
from shipcast.publish_queue import QUEUEABLE, QueueResult, queue_approved_drafts
from shipcast.publishers.base import HttpClient
from shipcast.publishers.registry import Registry, build_registry, credential_status

DASHBOARD_HTML = Path(__file__).parent / "static" / "dashboard.html"
APPROVABLE = ("pending_approval", "failed")
LOCKED = ("publishing", "published")


# --------------------------------------------------------------------------- schemas


class GenerateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=5000)
    key_features: list[str] = Field(default_factory=list)
    metrics: dict[str, str] = Field(default_factory=dict)
    repo_url: str | None = None
    demo_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    platforms: list[Platform] | None = None
    use_llm: bool = False
    is_x_premium: bool = False
    auto_media: bool = True  # render the promo card + narrated Short and attach them
    enable_tts: bool = True  # edge-tts voiceover (silent track if offline)

    @field_validator("repo_url", "demo_url", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        return v.strip() or None if isinstance(v, str) else v

    @field_validator("key_features", "tags")
    @classmethod
    def _strip_list(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]

    @field_validator("metrics")
    @classmethod
    def _strip_metrics(cls, v: dict[str, str]) -> dict[str, str]:
        return {k.strip(): str(val).strip() for k, val in v.items() if k.strip()}


class DraftPatch(BaseModel):
    title: str | None = None
    caption: str | None = Field(default=None, min_length=1)
    hashtags: list[str] | None = None
    status: Literal["pending_approval", "approved"] | None = None


class PublishRequest(BaseModel):
    dry_run: bool = True
    # Live mode refuses unconnected platforms unless the caller accepts simulating them.
    allow_partial: bool = False


class MediaRequest(BaseModel):
    enable_tts: bool = True
    overwrite: bool = False  # replace media already attached to drafts


class CredentialsRequest(BaseModel):
    values: dict[str, str]


class CampaignView(Campaign):
    visual_prompts: dict[str, str] = Field(default_factory=dict)
    backend: str | None = None
    brief: ProjectBrief | None = None
    status_counts: dict[str, int] = Field(default_factory=dict)
    media: dict[str, MediaItem] = Field(default_factory=dict)
    media_notes: list[str] = Field(default_factory=list)


class ApproveAllResponse(BaseModel):
    approved: list[str]
    skipped: list[str]
    campaign: CampaignView


# --------------------------------------------------------------------------- app factory


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    staging_dir: str | os.PathLike[str] | None = None,
    registry: Registry | None = None,
    env: MutableMapping[str, str] | None = None,
    env_file: str | os.PathLike[str] | None = None,
    oauth_http: HttpClient | None = None,
    media_options: dict | None = None,
) -> FastAPI:
    """Build the app.

    ``registry`` overrides the env-configured publishers, ``env``/``env_file`` choose where
    credentials are read and saved (default: ``os.environ`` and ``<project>/.env``),
    ``oauth_http`` and ``media_options`` (extra kwargs for ``generate_campaign_media``) exist
    mainly for tests.
    """
    app = FastAPI(title="ShipCast review service", version=__version__)
    app.state.db_path = db.resolve_db_path(db_path)
    app.state.staging_dir = staging_dir
    app.state.db_ready = False
    app.state.registry = registry
    app.state.env = os.environ if env is None else env
    app.state.env_file = Path(env_file) if env_file else DEFAULT_ENV_FILE
    app.state.oauth = OAuthManager(oauth_http)
    app.state.media_options = media_options or {}

    def registry_for(request: Request) -> Registry:
        reg = request.app.state.registry
        return reg if reg is not None else build_registry(env=request.app.state.env)

    def render_media(campaign_id: str, brief: ProjectBrief, path: Path, request: Request,
                     enable_tts: bool) -> tuple[dict[str, MediaItem], list[str]]:
        notes: list[str] = []
        try:
            media = generate_campaign_media(
                brief, campaign_id, enable_tts, db_path=path,
                staging_dir=request.app.state.staging_dir, on_note=notes.append,
                **request.app.state.media_options)
        except Exception as exc:  # media is a bonus; never block draft generation
            return {}, [f"media_generation_failed: {type(exc).__name__}: {exc}"]
        notes += [f"generated: {k} ({m.media_id})" for k, m in media.items()]
        return media, notes

    def attach_media(campaign_id: str, brief: ProjectBrief, path: Path, request: Request,
                     enable_tts: bool, overwrite: bool = False) -> list[str]:
        """Render media and link it to drafts that have none (or all, with overwrite)."""
        media, notes = render_media(campaign_id, brief, path, request, enable_tts)
        campaign = load(campaign_id, path)
        opts = db.get_campaign_assets(campaign_id, path)["options"]
        for old, new in zip(campaign.drafts, link_generated_media(campaign.drafts, media,
                                                                   overwrite=overwrite)):
            if new.media_id != old.media_id:
                fresh = revalidate_draft(new, db.get_media(new.media_id, path),
                                         bool(opts.get("is_x_premium")),
                                         request.app.state.staging_dir)
                db.update_draft(new.draft_id, media_id=new.media_id, warnings=fresh.warnings,
                                db_path=path)
        return notes

    def dbp(request: Request) -> Path:
        state = request.app.state
        if not state.db_ready:
            db.init_db(state.db_path)
            state.db_ready = True
        return state.db_path

    def view(campaign: Campaign, path: Path) -> CampaignView:
        assets = db.get_campaign_assets(campaign.campaign_id, path)
        counts: dict[str, int] = {}
        for d in campaign.drafts:
            counts[d.status] = counts.get(d.status, 0) + 1
        media = {}
        for d in campaign.drafts:
            if d.media_id and d.media_id not in media:
                m = db.get_media(d.media_id, path)
                if m:
                    media[d.media_id] = m
        return CampaignView(
            **campaign.model_dump(),
            visual_prompts=assets["visual_prompts"],
            backend=assets["backend"],
            brief=assets["brief"],
            status_counts=counts,
            media=media,
            media_notes=assets["options"].get("media_notes", []),
        )

    def load(campaign_id: str, path: Path) -> Campaign:
        campaign = db.get_campaign(campaign_id, path)
        if campaign is None:
            raise HTTPException(404, f"campaign {campaign_id} not found")
        return campaign

    # ---- pages

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))

    @app.get("/health")
    def health(request: Request) -> dict:
        path = dbp(request)
        return {"status": "ok", "version": __version__, "db_path": str(path)}

    # ---- campaigns

    @app.get("/api/campaigns", response_model=list[CampaignView])
    def list_campaigns(request: Request, limit: int = 50, offset: int = 0):
        path = dbp(request)
        return [view(c, path) for c in db.list_campaigns(limit, offset, db_path=path)]

    @app.get("/api/campaigns/{campaign_id}", response_model=CampaignView)
    def get_campaign(campaign_id: str, request: Request):
        path = dbp(request)
        return view(load(campaign_id, path), path)

    @app.post("/api/campaigns/generate", response_model=CampaignView, status_code=201)
    def generate(req: GenerateRequest, request: Request):
        path = dbp(request)
        brief = ProjectBrief(
            title=req.title, summary=req.summary, key_features=req.key_features,
            metrics=req.metrics, repo_url=req.repo_url, demo_url=req.demo_url, tags=req.tags,
        )
        campaign_id = f"camp_{uuid4().hex[:12]}"
        media, media_notes = ({}, [])
        if req.auto_media:  # render first so drafts are written for the real media (Short/Reel)
            media, media_notes = render_media(campaign_id, brief, path, request, req.enable_tts)
        pkg = generate_campaign_drafts(
            brief, campaign_id, platforms=req.platforms, media_items=list(media.values()),
            use_llm=req.use_llm, is_x_premium=req.is_x_premium,
            staging_dir=request.app.state.staging_dir,
        )
        campaign = Campaign(campaign_id=campaign_id, source_topic=brief.title,
                            project_repo_url=brief.repo_url, drafts=pkg.drafts)
        db.save_campaign(campaign, path)
        db.save_campaign_assets(
            campaign_id, brief=brief.model_dump(), visual_prompts=pkg.visual_prompts,
            options={"is_x_premium": req.is_x_premium, "use_llm": req.use_llm,
                     "media_notes": media_notes},
            backend=pkg.backend, db_path=path,
        )
        return view(load(campaign_id, path), path)

    @app.post("/api/campaigns/{campaign_id}/media", response_model=CampaignView)
    def regenerate_media(campaign_id: str, request: Request,
                         body: MediaRequest | None = Body(default=None)):
        """(Re)render the card + Short and attach them to drafts that have no media yet."""
        path = dbp(request)
        load(campaign_id, path)
        body = body or MediaRequest()
        assets = db.get_campaign_assets(campaign_id, path)
        if not assets["brief"]:
            raise HTTPException(409, "campaign has no stored brief to render media from")
        notes = attach_media(campaign_id, ProjectBrief(**assets["brief"]), path, request,
                             body.enable_tts, body.overwrite)
        options = {**assets["options"], "media_notes": notes}
        db.save_campaign_assets(campaign_id, brief=assets["brief"],
                                visual_prompts=assets["visual_prompts"], options=options,
                                backend=assets["backend"], db_path=path)
        return view(load(campaign_id, path), path)

    @app.get("/media/{media_id}", include_in_schema=False)
    def media_file(media_id: str, request: Request):
        """Serve a registered media file (only ids known to SQLite, never arbitrary paths)."""
        path = dbp(request)
        m = db.get_media(media_id, path)
        if m is None or not Path(m.local_path).is_file():
            raise HTTPException(404, "media not found")
        types = {"JPEG": "image/jpeg", "PNG": "image/png", "mp4": "video/mp4", "mov": "video/quicktime"}
        return FileResponse(m.local_path, media_type=types.get(m.format or "", None))

    @app.post("/api/campaigns/{campaign_id}/approve-all", response_model=ApproveAllResponse)
    def approve_all(campaign_id: str, request: Request):
        path = dbp(request)
        campaign = load(campaign_id, path)
        approved, skipped = [], []
        for d in campaign.drafts:
            if d.status in APPROVABLE:
                db.update_draft(d.draft_id, status="approved", db_path=path)
                approved.append(d.draft_id)
            elif d.status not in ("approved", "dry_run_ready"):
                skipped.append(d.draft_id)
        return ApproveAllResponse(approved=approved, skipped=skipped,
                                  campaign=view(load(campaign_id, path), path))

    @app.post("/api/campaigns/{campaign_id}/publish", response_model=QueueResult)
    def publish(campaign_id: str, request: Request,
                body: PublishRequest | None = Body(default=None)):
        path = dbp(request)
        load(campaign_id, path)
        body = body or PublishRequest()
        registry = registry_for(request)
        if not body.dry_run and not body.allow_partial:
            campaign = load(campaign_id, path)
            blocked = []
            for p in dict.fromkeys(d.platform for d in campaign.drafts if d.status in QUEUEABLE):
                pub = registry.get(p)
                missing = pub.missing_credentials() if pub else ["(no adapter)"]
                if missing:
                    blocked.append({"platform": p.value, "missing": missing,
                                    "login_url": account_status(p, request.app.state.env).login_url})
            if blocked:
                names = ", ".join(b["platform"] for b in blocked)
                raise HTTPException(409, {
                    "message": f"Live mode needs connected accounts. Connect {names} first, "
                               "or publish only the connected platforms.",
                    "unauthenticated": blocked,
                })
        return queue_approved_drafts(campaign_id, dry_run=body.dry_run, db_path=path,
                                     registry=registry)

    @app.get("/api/publishers")
    def publishers_status(request: Request) -> dict:
        """Which platforms are live-ready (credentials present). Never exposes secret values."""
        return credential_status(env=request.app.state.env)

    # ---- accounts & connections

    @app.get("/api/accounts", response_model=list[AccountStatus])
    def accounts(request: Request):
        return all_account_status(request.app.state.env)

    @app.post("/api/accounts/{platform}", response_model=AccountStatus)
    def save_account(platform: Platform, body: CredentialsRequest, request: Request):
        """Save tokens/settings to the local .env (git-ignored). Values are never echoed back."""
        try:
            return save_credentials(platform, body.values, request.app.state.env,
                                    request.app.state.env_file)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/accounts/{platform}", response_model=AccountStatus)
    def remove_account(platform: Platform, request: Request):
        return disconnect(platform, request.app.state.env, request.app.state.env_file)

    def _redirect_uri(request: Request, platform: Platform) -> str:
        base = request.app.state.env.get("SHIPCAST_PUBLIC_BASE_URL") or str(request.base_url)
        return f"{base.rstrip('/')}/auth/{platform.value}/callback"

    def _auth_page(title: str, message: str, status: int) -> HTMLResponse:
        body = (f"<!DOCTYPE html><meta charset=utf-8><title>{html.escape(title)}</title>"
                "<body style='font-family:system-ui;background:#0f1115;color:#e6e8ee;padding:40px'>"
                f"<h2>{html.escape(title)}</h2><p>{html.escape(message)}</p>"
                "<p><a style='color:#6ea8fe' href='/'>Back to the dashboard</a></p></body>")
        return HTMLResponse(body, status_code=status)

    @app.get("/auth/{platform}/login", include_in_schema=False)
    def oauth_login(platform: Platform, request: Request):
        try:
            url = request.app.state.oauth.start(platform, _redirect_uri(request, platform),
                                                request.app.state.env)
        except OAuthError as exc:
            return _auth_page(f"Can't start {platform.value} login", str(exc), 400)
        return RedirectResponse(url, status_code=302)

    @app.get("/auth/{platform}/callback", include_in_schema=False)
    def oauth_callback(platform: Platform, request: Request, code: str | None = None,
                       state: str | None = None, error: str | None = None):
        if error or not code or not state:
            return _auth_page(f"{platform.value} login cancelled", error or "missing code", 400)
        try:
            request.app.state.oauth.finish(platform, code, state, request.app.state.env,
                                           request.app.state.env_file)
        except OAuthError as exc:
            return _auth_page(f"{platform.value} login failed", str(exc), 400)
        return RedirectResponse(f"/?connected={platform.value}", status_code=302)

    # ---- drafts

    @app.patch("/api/drafts/{draft_id}", response_model=PlatformPostDraft)
    def patch_draft(draft_id: str, patch: DraftPatch, request: Request):
        path = dbp(request)
        draft = db.get_draft(draft_id, path)
        if draft is None:
            raise HTTPException(404, f"draft {draft_id} not found")
        if draft.status in LOCKED:
            raise HTTPException(409, f"draft is {draft.status} and can no longer be edited")

        fields = patch.model_fields_set
        content: dict = {}
        if "title" in fields:
            content["title"] = (patch.title or "").strip() or None
        if "caption" in fields:
            if patch.caption is None:
                raise HTTPException(422, "caption cannot be null")
            content["caption"] = patch.caption
        if "hashtags" in fields:
            tags = [t.strip() for t in patch.hashtags or [] if t.strip()]
            content["hashtags"] = list(dict.fromkeys(tags))

        changed = {k: v for k, v in content.items() if getattr(draft, k) != v}
        updates: dict = dict(changed)
        if changed:
            # Re-run constraint checks on the edited text so warnings stay truthful.
            edited = draft.model_copy(update=changed)
            media = db.get_media(draft.media_id, path) if draft.media_id else None
            opts = db.get_campaign_assets(draft.campaign_id, path)["options"]
            updates["warnings"] = revalidate_draft(
                edited, media, bool(opts.get("is_x_premium")), request.app.state.staging_dir
            ).warnings
            if draft.status in ("approved", "dry_run_ready") and "status" not in fields:
                updates["status"] = "pending_approval"  # edited content needs re-approval
        if "status" in fields and patch.status is not None:
            updates["status"] = patch.status
        if not updates:
            return draft
        return db.update_draft(draft_id, db_path=path, **updates)

    @app.get("/api/drafts/{draft_id}/attempts")
    def draft_attempts(draft_id: str, request: Request) -> list[dict]:
        path = dbp(request)
        if db.get_draft(draft_id, path) is None:
            raise HTTPException(404, f"draft {draft_id} not found")
        return db.list_publish_attempts(draft_id, path)

    return app


app = create_app()
