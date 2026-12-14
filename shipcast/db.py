"""SQLite persistence for campaigns, drafts, media and publish attempts.

All writes are idempotent:
- ``save_campaign`` upserts the campaign and its drafts (saving twice never duplicates rows,
  and re-saving a stale in-memory copy never rolls back a draft that is already published).
- ``log_publish_attempt`` refuses a second successful publish of the same draft, enforced by a
  partial UNIQUE index so the guarantee also holds across processes.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel

from shipcast.models import Campaign, DraftStatus, MediaItem, Platform, PlatformPostDraft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "shipcast.db"

PublishAttemptStatus = Literal["started", "success", "failed", "dry_run"]


class _Unset:
    """Sentinel so ``update_draft`` can tell "not given" apart from "set to None"."""

    def __repr__(self) -> str:  # pragma: no cover
        return "UNSET"


UNSET: Any = _Unset()


class PublishAttemptResult(BaseModel):
    accepted: bool
    attempt_id: int | None = None
    idempotency_key: str
    reason: str | None = None


def resolve_db_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env = os.environ.get("SHIPCAST_DB_PATH")
    return Path(env) if env else DEFAULT_DB_PATH


@contextmanager
def connect(db_path: str | os.PathLike[str] | None = None) -> Iterator[sqlite3.Connection]:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id      TEXT PRIMARY KEY,
    source_topic     TEXT NOT NULL,
    project_repo_url TEXT,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_items (
    media_id     TEXT PRIMARY KEY,
    local_path   TEXT NOT NULL,
    media_type   TEXT NOT NULL,
    public_url   TEXT,
    width        INTEGER,
    height       INTEGER,
    duration_sec REAL,
    format       TEXT
);

CREATE TABLE IF NOT EXISTS drafts (
    draft_id      TEXT PRIMARY KEY,
    campaign_id   TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    platform      TEXT NOT NULL,
    title         TEXT,
    caption       TEXT NOT NULL,
    hashtags      TEXT NOT NULL DEFAULT '[]',
    media_id      TEXT,
    status        TEXT NOT NULL DEFAULT 'pending_approval',
    published_url TEXT,
    error_message TEXT,
    warnings      TEXT NOT NULL DEFAULT '[]',
    position      INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_drafts_campaign ON drafts(campaign_id);

CREATE TABLE IF NOT EXISTS publish_attempts (
    attempt_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id        TEXT NOT NULL REFERENCES drafts(draft_id) ON DELETE CASCADE,
    platform        TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('started', 'success', 'failed', 'dry_run')),
    published_url   TEXT,
    error_message   TEXT,
    payload         TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_key ON publish_attempts(idempotency_key);
-- At most one successful publish per idempotency key: the hard duplicate-publish guard.
CREATE UNIQUE INDEX IF NOT EXISTS uq_attempts_success
    ON publish_attempts(idempotency_key) WHERE status = 'success';

-- Generation context per campaign: the brief, visual prompts and options (e.g. is_x_premium).
CREATE TABLE IF NOT EXISTS campaign_assets (
    campaign_id    TEXT PRIMARY KEY REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    brief          TEXT,
    visual_prompts TEXT NOT NULL DEFAULT '{}',
    options        TEXT NOT NULL DEFAULT '{}',
    backend        TEXT
);
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """Upgrade a Step 1 database: publish_attempts gains 'dry_run' status and a payload column."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'publish_attempts'"
    ).fetchone()
    if row is None or "dry_run" in row["sql"]:
        return
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")  # copying history must not trip FK checks
    conn.executescript(
        """
        ALTER TABLE publish_attempts RENAME TO publish_attempts_old;
        DROP INDEX IF EXISTS idx_attempts_key;
        DROP INDEX IF EXISTS uq_attempts_success;
        """
    )
    conn.executescript(_SCHEMA)
    conn.execute(
        """INSERT INTO publish_attempts (attempt_id, draft_id, platform, idempotency_key, status,
                                         published_url, error_message, created_at)
           SELECT attempt_id, draft_id, platform, idempotency_key, status,
                  published_url, error_message, created_at FROM publish_attempts_old"""
    )
    conn.execute("DROP TABLE publish_attempts_old")
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Create tables if needed. Safe to call any number of times."""
    path = resolve_db_path(db_path)
    with connect(path) as conn:
        _migrate(conn)
        conn.executescript(_SCHEMA)
    return path


# --------------------------------------------------------------------------- campaigns


def _upsert_draft(conn: sqlite3.Connection, draft: PlatformPostDraft, position: int) -> None:
    conn.execute(
        """
        INSERT INTO drafts (draft_id, campaign_id, platform, title, caption, hashtags, media_id,
                            status, published_url, error_message, warnings, position, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(draft_id) DO UPDATE SET
            campaign_id   = excluded.campaign_id,
            platform      = excluded.platform,
            title         = excluded.title,
            caption       = excluded.caption,
            hashtags      = excluded.hashtags,
            media_id      = excluded.media_id,
            -- never roll a published draft back from a stale in-memory copy
            status        = CASE WHEN drafts.status = 'published'
                                 THEN drafts.status ELSE excluded.status END,
            published_url = COALESCE(drafts.published_url, excluded.published_url),
            error_message = excluded.error_message,
            warnings      = excluded.warnings,
            position      = excluded.position,
            updated_at    = excluded.updated_at
        """,
        (
            draft.draft_id,
            draft.campaign_id,
            draft.platform.value,
            draft.title,
            draft.caption,
            json.dumps(draft.hashtags),
            draft.media_id,
            draft.status,
            draft.published_url,
            draft.error_message,
            json.dumps(draft.warnings),
            position,
            _now(),
        ),
    )


def save_campaign(campaign: Campaign, db_path: str | os.PathLike[str] | None = None) -> Campaign:
    """Insert or update a campaign and all of its drafts. Idempotent."""
    for draft in campaign.drafts:
        if draft.campaign_id != campaign.campaign_id:
            raise ValueError(
                f"draft {draft.draft_id} belongs to campaign {draft.campaign_id}, "
                f"not {campaign.campaign_id}"
            )
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO campaigns (campaign_id, source_topic, project_repo_url, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(campaign_id) DO UPDATE SET
                source_topic     = excluded.source_topic,
                project_repo_url = excluded.project_repo_url
            """,
            (
                campaign.campaign_id,
                campaign.source_topic,
                campaign.project_repo_url,
                campaign.created_at.isoformat(),
            ),
        )
        for position, draft in enumerate(campaign.drafts):
            _upsert_draft(conn, draft, position)
    saved = get_campaign(campaign.campaign_id, db_path)
    assert saved is not None
    return saved


def _row_to_draft(row: sqlite3.Row) -> PlatformPostDraft:
    return PlatformPostDraft(
        draft_id=row["draft_id"],
        campaign_id=row["campaign_id"],
        platform=Platform(row["platform"]),
        title=row["title"],
        caption=row["caption"],
        hashtags=json.loads(row["hashtags"]),
        media_id=row["media_id"],
        status=row["status"],
        published_url=row["published_url"],
        error_message=row["error_message"],
        warnings=json.loads(row["warnings"]),
    )


def _load_campaign(conn: sqlite3.Connection, row: sqlite3.Row) -> Campaign:
    drafts = conn.execute(
        "SELECT * FROM drafts WHERE campaign_id = ? ORDER BY position, draft_id",
        (row["campaign_id"],),
    ).fetchall()
    return Campaign(
        campaign_id=row["campaign_id"],
        source_topic=row["source_topic"],
        project_repo_url=row["project_repo_url"],
        created_at=datetime.fromisoformat(row["created_at"]),
        drafts=[_row_to_draft(d) for d in drafts],
    )


def get_campaign(
    campaign_id: str, db_path: str | os.PathLike[str] | None = None
) -> Campaign | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)
        ).fetchone()
        return _load_campaign(conn, row) if row else None


def list_campaigns(
    limit: int = 50, offset: int = 0, db_path: str | os.PathLike[str] | None = None
) -> list[Campaign]:
    """Newest first."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM campaigns ORDER BY created_at DESC, campaign_id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_load_campaign(conn, r) for r in rows]


# --------------------------------------------------------------------------- drafts


def get_draft(
    draft_id: str, db_path: str | os.PathLike[str] | None = None
) -> PlatformPostDraft | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        return _row_to_draft(row) if row else None


def update_draft(
    draft_id: str,
    *,
    caption: str = UNSET,
    title: str | None = UNSET,
    hashtags: list[str] = UNSET,
    status: DraftStatus = UNSET,
    published_url: str | None = UNSET,
    error_message: str | None = UNSET,
    warnings: list[str] = UNSET,
    media_id: str | None = UNSET,
    db_path: str | os.PathLike[str] | None = None,
) -> PlatformPostDraft:
    """Update only the given fields. Pass ``None`` to clear an optional field.

    Raises ``KeyError`` if the draft does not exist and ``ValueError`` on an invalid status.
    """
    fields: dict[str, Any] = {}
    if caption is not UNSET:
        if caption is None:
            raise ValueError("caption cannot be None")
        fields["caption"] = caption
    if title is not UNSET:
        fields["title"] = title
    if hashtags is not UNSET:
        fields["hashtags"] = json.dumps(list(hashtags or []))
    if status is not UNSET:
        if status not in get_args(DraftStatus):
            raise ValueError(f"invalid status {status!r}")
        fields["status"] = status
    if published_url is not UNSET:
        fields["published_url"] = published_url
    if error_message is not UNSET:
        fields["error_message"] = error_message
    if warnings is not UNSET:
        fields["warnings"] = json.dumps(list(warnings or []))
    if media_id is not UNSET:
        fields["media_id"] = media_id

    with connect(db_path) as conn:
        if fields:
            fields["updated_at"] = _now()
            assignments = ", ".join(f"{col} = ?" for col in fields)
            cur = conn.execute(
                f"UPDATE drafts SET {assignments} WHERE draft_id = ?",
                (*fields.values(), draft_id),
            )
            if cur.rowcount == 0:
                raise KeyError(draft_id)
        row = conn.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        if row is None:
            raise KeyError(draft_id)
        return _row_to_draft(row)


# --------------------------------------------------------------------------- media


def save_media(media: MediaItem, db_path: str | os.PathLike[str] | None = None) -> MediaItem:
    """Upsert a MediaItem. Idempotent."""
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO media_items (media_id, local_path, media_type, public_url,
                                     width, height, duration_sec, format)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(media_id) DO UPDATE SET
                local_path = excluded.local_path, media_type = excluded.media_type,
                public_url = excluded.public_url, width = excluded.width,
                height = excluded.height, duration_sec = excluded.duration_sec,
                format = excluded.format
            """,
            (
                media.media_id,
                media.local_path,
                media.media_type,
                media.public_url,
                media.width,
                media.height,
                media.duration_sec,
                media.format,
            ),
        )
    return media


def get_media(media_id: str, db_path: str | os.PathLike[str] | None = None) -> MediaItem | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM media_items WHERE media_id = ?", (media_id,)).fetchone()
        return MediaItem(**dict(row)) if row else None


# --------------------------------------------------------------------------- publishing


def make_idempotency_key(draft_id: str, platform: Platform | str) -> str:
    plat = platform.value if isinstance(platform, Platform) else Platform(platform).value
    return f"{plat}:{draft_id}"


def has_been_published(
    draft_id: str, platform: Platform | str, db_path: str | os.PathLike[str] | None = None
) -> bool:
    key = make_idempotency_key(draft_id, platform)
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM publish_attempts WHERE idempotency_key = ? AND status = 'success'",
            (key,),
        ).fetchone()
        return row is not None


def log_publish_attempt(
    draft_id: str,
    platform: Platform | str,
    status: PublishAttemptStatus,
    *,
    published_url: str | None = None,
    error_message: str | None = None,
    payload: dict[str, Any] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> PublishAttemptResult:
    """Record a publish attempt and keep the draft row in sync.

    Returns ``accepted=False`` (and writes nothing) when the draft was already published
    successfully, so callers check ``result.accepted`` before calling a platform API.

    - ``started``  -> draft.status = "publishing"
    - ``success``  -> draft.status = "published", published_url set
    - ``failed``   -> draft.status = "failed", error_message set (retries are allowed)
    - ``dry_run``  -> logged only; draft status is untouched, so a real publish can follow
    """
    if status not in get_args(PublishAttemptStatus):
        raise ValueError(f"invalid publish attempt status {status!r}")
    key = make_idempotency_key(draft_id, platform)
    plat = key.split(":", 1)[0]

    with connect(db_path) as conn:
        draft_row = conn.execute(
            "SELECT platform FROM drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
        if draft_row is None:
            raise KeyError(draft_id)
        if draft_row["platform"] != plat:
            raise ValueError(f"draft {draft_id} is for {draft_row['platform']}, not {plat}")

        already = conn.execute(
            "SELECT 1 FROM publish_attempts WHERE idempotency_key = ? AND status = 'success'",
            (key,),
        ).fetchone()
        if already:
            return PublishAttemptResult(
                accepted=False, idempotency_key=key, reason="already_published"
            )

        try:
            cur = conn.execute(
                """
                INSERT INTO publish_attempts
                    (draft_id, platform, idempotency_key, status, published_url,
                     error_message, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (draft_id, plat, key, status, published_url, error_message,
                 json.dumps(payload) if payload is not None else None, _now()),
            )
        except sqlite3.IntegrityError:
            # Lost a race with a concurrent successful publish.
            return PublishAttemptResult(
                accepted=False, idempotency_key=key, reason="already_published"
            )

        if status == "started":
            conn.execute(
                "UPDATE drafts SET status = 'publishing', updated_at = ? WHERE draft_id = ?",
                (_now(), draft_id),
            )
        elif status == "dry_run":
            pass
        elif status == "success":
            conn.execute(
                """UPDATE drafts SET status = 'published', published_url = ?,
                       error_message = NULL, updated_at = ? WHERE draft_id = ?""",
                (published_url, _now(), draft_id),
            )
        else:
            conn.execute(
                """UPDATE drafts SET status = 'failed', error_message = ?, updated_at = ?
                   WHERE draft_id = ?""",
                (error_message, _now(), draft_id),
            )
        return PublishAttemptResult(accepted=True, attempt_id=cur.lastrowid, idempotency_key=key)


def list_publish_attempts(
    draft_id: str, db_path: str | os.PathLike[str] | None = None
) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM publish_attempts WHERE draft_id = ? ORDER BY attempt_id", (draft_id,)
        ).fetchall()
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------- campaign assets


def save_campaign_assets(
    campaign_id: str,
    *,
    brief: dict[str, Any] | None = None,
    visual_prompts: dict[str, str] | None = None,
    options: dict[str, Any] | None = None,
    backend: str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    """Upsert the generation context for a campaign (campaign must already exist)."""
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO campaign_assets (campaign_id, brief, visual_prompts, options, backend)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(campaign_id) DO UPDATE SET
                brief = excluded.brief, visual_prompts = excluded.visual_prompts,
                options = excluded.options, backend = excluded.backend
            """,
            (
                campaign_id,
                json.dumps(brief) if brief is not None else None,
                json.dumps(visual_prompts or {}),
                json.dumps(options or {}),
                backend,
            ),
        )


def get_campaign_assets(
    campaign_id: str, db_path: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM campaign_assets WHERE campaign_id = ?", (campaign_id,)
        ).fetchone()
    if row is None:
        return {"brief": None, "visual_prompts": {}, "options": {}, "backend": None}
    return {
        "brief": json.loads(row["brief"]) if row["brief"] else None,
        "visual_prompts": json.loads(row["visual_prompts"]),
        "options": json.loads(row["options"]),
        "backend": row["backend"],
    }
