"""Core domain models for ShipCast."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Platform(str, Enum):
    LINKEDIN = "linkedin"
    X = "x"
    YOUTUBE = "youtube"
    INSTAGRAM = "instagram"
    GITHUB = "github"
    DEVTO = "devto"
    HASHNODE = "hashnode"
    HUGGINGFACE = "huggingface"


MediaType = Literal["image", "video", "markdown", "none"]
DraftStatus = Literal[
    "pending_approval", "approved", "dry_run_ready", "publishing", "published", "failed"
]


class MediaItem(BaseModel):
    media_id: str = Field(default_factory=lambda: _new_id("media"))
    local_path: str
    media_type: MediaType
    public_url: str | None = None
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    format: str | None = None

    @property
    def aspect_ratio(self) -> float | None:
        if self.width and self.height:
            return self.width / self.height
        return None


class PlatformPostDraft(BaseModel):
    model_config = ConfigDict(use_enum_values=False)

    draft_id: str = Field(default_factory=lambda: _new_id("draft"))
    campaign_id: str
    platform: Platform
    title: str | None = None
    caption: str
    hashtags: list[str] = Field(default_factory=list)
    media_id: str | None = None
    status: DraftStatus = "pending_approval"
    published_url: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)


class Campaign(BaseModel):
    campaign_id: str = Field(default_factory=lambda: _new_id("camp"))
    source_topic: str
    project_repo_url: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    drafts: list[PlatformPostDraft] = Field(default_factory=list)


class ProjectBrief(BaseModel):
    """The only source of truth the generator may use. Nothing outside it is claimed."""

    title: str
    summary: str
    key_features: list[str] = Field(default_factory=list)
    metrics: dict[str, str] = Field(default_factory=dict)
    repo_url: str | None = None
    demo_url: str | None = None
    tags: list[str] = Field(default_factory=list)


class GeneratedPackage(BaseModel):
    brief: ProjectBrief
    drafts: list[PlatformPostDraft] = Field(default_factory=list)
    visual_prompts: dict[str, str] = Field(default_factory=dict)
    backend: str = "template"  # "template", "anthropic:<model>" or "openai:<model>"
