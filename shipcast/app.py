"""FastAPI review service + one-click approval dashboard.

Run with ``uv run python -m shipcast.cli serve --port 8000`` and open http://127.0.0.1:8000/.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from shipcast import __version__, db
from shipcast.generator import generate_campaign_drafts, revalidate_draft
from shipcast.models import Campaign, Platform, PlatformPostDraft, ProjectBrief
from shipcast.publish_queue import QueueResult, queue_approved_drafts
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


class CampaignView(Campaign):
    visual_prompts: dict[str, str] = Field(default_factory=dict)
    backend: str | None = None
    brief: ProjectBrief | None = None
    status_counts: dict[str, int] = Field(default_factory=dict)


class ApproveAllResponse(BaseModel):
    approved: list[str]
    skipped: list[str]
    campaign: CampaignView


# --------------------------------------------------------------------------- app factory


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    staging_dir: str | os.PathLike[str] | None = None,
    registry: Registry | None = None,
) -> FastAPI:
    """``registry`` overrides the env-configured publishers (used by tests)."""
    app = FastAPI(title="ShipCast review service", version=__version__)
    app.state.db_path = db.resolve_db_path(db_path)
    app.state.staging_dir = staging_dir
    app.state.db_ready = False
    app.state.registry = registry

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
        return CampaignView(
            **campaign.model_dump(),
            visual_prompts=assets["visual_prompts"],
            backend=assets["backend"],
            brief=assets["brief"],
            status_counts=counts,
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
        pkg = generate_campaign_drafts(
            brief, campaign_id, platforms=req.platforms, use_llm=req.use_llm,
            is_x_premium=req.is_x_premium, staging_dir=request.app.state.staging_dir,
        )
        campaign = Campaign(campaign_id=campaign_id, source_topic=brief.title,
                            project_repo_url=brief.repo_url, drafts=pkg.drafts)
        db.save_campaign(campaign, path)
        db.save_campaign_assets(
            campaign_id, brief=brief.model_dump(), visual_prompts=pkg.visual_prompts,
            options={"is_x_premium": req.is_x_premium, "use_llm": req.use_llm},
            backend=pkg.backend, db_path=path,
        )
        return view(load(campaign_id, path), path)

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
        dry_run = True if body is None else body.dry_run
        registry = request.app.state.registry
        if registry is None:
            registry = build_registry()
        return queue_approved_drafts(campaign_id, dry_run=dry_run, db_path=path, registry=registry)

    @app.get("/api/publishers")
    def publishers_status() -> dict:
        """Which platforms are live-ready (credentials present). Never exposes secret values."""
        return credential_status()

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
