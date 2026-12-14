"""Publish queue: routes approved drafts to platform publishers and records every attempt.

Statuses after a run:
* dry run (or live without credentials) -> draft ``dry_run_ready``; a ``dry_run`` attempt holds
  the exact request preview. Nothing leaves the machine.
* live success -> ``published`` (+ ``published_url``); ``success`` attempt. Never re-published.
* live failure / blocking validation error -> ``failed`` (+ ``error_message``); ``failed`` attempt.
  Failed drafts can be re-approved and retried.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from shipcast import db
from shipcast.generator import blocking_errors
from shipcast.models import Platform
from shipcast.publishers.base import PublishResult
from shipcast.publishers.registry import Registry, build_registry

QUEUEABLE = ("approved", "dry_run_ready")

Outcome = Literal["dry_run", "published", "failed", "blocked", "already_published", "skipped_no_adapter"]


class QueueItemResult(BaseModel):
    draft_id: str
    platform: Platform
    outcome: Outcome
    status: str | None = None  # draft status after processing
    detail: str | None = None
    published_url: str | None = None
    external_id: str | None = None
    payload: dict | None = None


class QueueResult(BaseModel):
    campaign_id: str
    dry_run: bool
    items: list[QueueItemResult] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self.items:
            out[item.outcome] = out.get(item.outcome, 0) + 1
        return out


def queue_approved_drafts(
    campaign_id: str,
    dry_run: bool = True,
    *,
    db_path: str | os.PathLike[str] | None = None,
    registry: Registry | None = None,
) -> QueueResult:
    """Publish (or dry-run) every approved / dry_run_ready draft. KeyError for unknown campaigns."""
    campaign = db.get_campaign(campaign_id, db_path)
    if campaign is None:
        raise KeyError(campaign_id)
    registry = build_registry() if registry is None else registry
    result = QueueResult(campaign_id=campaign_id, dry_run=dry_run)

    for draft in campaign.drafts:
        if draft.status not in QUEUEABLE:
            continue
        item = QueueItemResult(draft_id=draft.draft_id, platform=draft.platform, outcome="dry_run")
        result.items.append(item)
        publisher = registry.get(draft.platform)
        errors = blocking_errors(draft)

        if db.has_been_published(draft.draft_id, draft.platform, db_path):
            item.outcome, item.detail = "already_published", "duplicate publish prevented"
            continue
        if publisher is None:
            item.outcome = "skipped_no_adapter"
            item.detail = f"no publisher registered for {draft.platform.value}"
            continue

        media = db.get_media(draft.media_id, db_path) if draft.media_id else None
        simulate = dry_run or bool(publisher.missing_credentials())

        if errors:
            item.outcome, item.detail = "blocked", "; ".join(errors)
            if simulate:  # record it, but leave the draft approved for fixing
                db.log_publish_attempt(draft.draft_id, draft.platform, "dry_run",
                                       error_message=item.detail, db_path=db_path)
            else:
                db.log_publish_attempt(draft.draft_id, draft.platform, "failed",
                                       error_message=item.detail, db_path=db_path)
            item.status = db.get_draft(draft.draft_id, db_path).status
            continue

        if simulate:
            res = publisher.publish(draft, campaign, media, dry_run=True)
            if not dry_run:
                res.notes.insert(0, "requested live publish but credentials are missing")
            _record_dry_run(draft.draft_id, draft.platform, res, db_path)
            item.payload = res.request_preview
            item.external_id = res.external_id
            item.detail = "; ".join(res.notes)
            item.status = "dry_run_ready"
            continue

        started = db.log_publish_attempt(draft.draft_id, draft.platform, "started", db_path=db_path)
        if not started.accepted:
            item.outcome, item.detail = "already_published", started.reason
            continue
        res = publisher.publish(draft, campaign, media, dry_run=False)
        item.payload = res.request_preview
        item.external_id = res.external_id
        if res.success and not res.dry_run:
            db.log_publish_attempt(draft.draft_id, draft.platform, "success",
                                   published_url=res.published_url or res.external_id,
                                   payload=_meta(res), db_path=db_path)
            item.outcome, item.published_url, item.status = "published", res.published_url, "published"
        else:
            msg = res.error_message or "publisher returned no result"
            db.log_publish_attempt(draft.draft_id, draft.platform, "failed",
                                   error_message=msg, payload=_meta(res), db_path=db_path)
            item.outcome, item.detail, item.status = "failed", msg, "failed"
    return result


def _meta(res: PublishResult) -> dict:
    return res.model_dump(mode="json", exclude_none=True)


def _record_dry_run(draft_id: str, platform: Platform, res: PublishResult, db_path) -> None:
    db.log_publish_attempt(draft_id, platform, "dry_run", payload=_meta(res), db_path=db_path)
    db.update_draft(draft_id, status="dry_run_ready", error_message=None, db_path=db_path)
