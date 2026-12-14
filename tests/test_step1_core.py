"""Step 1 tests: models, SQLite idempotency, and media prep/validation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from shipcast import db, media_prep
from shipcast.media_prep import prepare_and_validate_media, x_weighted_length
from shipcast.models import Campaign, MediaItem, Platform, PlatformPostDraft

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# --------------------------------------------------------------------------- fixtures


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "shipcast.db"
    db.init_db(path)
    return path


@pytest.fixture()
def staging(tmp_path: Path) -> Path:
    return tmp_path / "media_staging"


def make_campaign() -> Campaign:
    camp = Campaign(
        campaign_id="camp_test",
        source_topic="Released v0.2: 3x faster RAG indexing",
        project_repo_url="https://github.com/example/rag-indexer",
    )
    camp.drafts = [
        PlatformPostDraft(
            draft_id="draft_x",
            campaign_id=camp.campaign_id,
            platform=Platform.X,
            caption="Shipped v0.2 of rag-indexer",
            hashtags=["#AI", "#RAG"],
        ),
        PlatformPostDraft(
            draft_id="draft_li",
            campaign_id=camp.campaign_id,
            platform=Platform.LINKEDIN,
            title="rag-indexer v0.2",
            caption="Longer LinkedIn write-up",
        ),
    ]
    return camp


def make_image(path: Path, size: tuple[int, int], fmt: str, mode: str = "RGB") -> Path:
    color = (30, 120, 200, 128) if mode == "RGBA" else (30, 120, 200)
    Image.new(mode, size, color).save(path, format=fmt)
    return path


# --------------------------------------------------------------------------- models


def test_platform_enum_values():
    assert {p.value for p in Platform} == {
        "linkedin", "x", "youtube", "instagram", "github", "devto", "hashnode", "huggingface",
    }


def test_model_defaults_and_validation():
    draft = PlatformPostDraft(campaign_id="c", platform="x", caption="hi", hashtags=[])
    assert draft.status == "pending_approval"
    assert draft.warnings == []
    assert draft.platform is Platform.X
    with pytest.raises(ValidationError):
        PlatformPostDraft(campaign_id="c", platform="myspace", caption="hi", hashtags=[])
    with pytest.raises(ValidationError):
        PlatformPostDraft(campaign_id="c", platform="x", caption="hi", hashtags=[], status="done")
    with pytest.raises(ValidationError):
        MediaItem(local_path="a.gif", media_type="audio")
    # mutable defaults are not shared between instances
    a, b = Campaign(source_topic="a"), Campaign(source_topic="b")
    a.drafts.append(draft)
    assert b.drafts == []


# --------------------------------------------------------------------------- db


def test_init_db_is_idempotent(db_path: Path):
    db.init_db(db_path)
    db.init_db(db_path)
    assert db.list_campaigns(db_path=db_path) == []


def test_save_campaign_is_idempotent(db_path: Path):
    camp = make_campaign()
    db.save_campaign(camp, db_path)
    db.save_campaign(camp, db_path)
    db.save_campaign(camp, db_path)

    campaigns = db.list_campaigns(db_path=db_path)
    assert len(campaigns) == 1
    loaded = db.get_campaign("camp_test", db_path)
    assert loaded is not None
    assert [d.draft_id for d in loaded.drafts] == ["draft_x", "draft_li"]
    assert loaded.drafts[0].hashtags == ["#AI", "#RAG"]
    assert loaded.drafts[0].platform is Platform.X
    assert loaded.created_at == camp.created_at


def test_get_missing_campaign_returns_none(db_path: Path):
    assert db.get_campaign("nope", db_path) is None


def test_list_campaigns_newest_first(db_path: Path):
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(3):
        db.save_campaign(
            Campaign(campaign_id=f"c{i}", source_topic=f"t{i}", created_at=t0 + timedelta(days=i)),
            db_path,
        )
    assert [c.campaign_id for c in db.list_campaigns(db_path=db_path)] == ["c2", "c1", "c0"]
    assert [c.campaign_id for c in db.list_campaigns(limit=1, db_path=db_path)] == ["c2"]


def test_update_draft_fields(db_path: Path):
    db.save_campaign(make_campaign(), db_path)
    updated = db.update_draft(
        "draft_x",
        caption="Edited caption",
        hashtags=["#Shipped"],
        status="approved",
        db_path=db_path,
    )
    assert updated.caption == "Edited caption"
    assert updated.hashtags == ["#Shipped"]
    assert updated.status == "approved"
    assert updated.title is None  # untouched

    cleared = db.update_draft("draft_li", title=None, error_message="boom", db_path=db_path)
    assert cleared.title is None and cleared.error_message == "boom"
    assert cleared.caption == "Longer LinkedIn write-up"

    with pytest.raises(KeyError):
        db.update_draft("missing", caption="x", db_path=db_path)
    with pytest.raises(ValueError):
        db.update_draft("draft_x", status="exploded", db_path=db_path)


def test_publish_attempt_prevents_duplicate_publish(db_path: Path):
    db.save_campaign(make_campaign(), db_path)

    first = db.log_publish_attempt("draft_x", Platform.X, "started", db_path=db_path)
    assert first.accepted
    assert db.get_draft("draft_x", db_path).status == "publishing"

    failed = db.log_publish_attempt(
        "draft_x", Platform.X, "failed", error_message="429 rate limited", db_path=db_path
    )
    assert failed.accepted
    d = db.get_draft("draft_x", db_path)
    assert d.status == "failed" and d.error_message == "429 rate limited"

    # retry after a failure is allowed
    ok = db.log_publish_attempt(
        "draft_x", "x", "success", published_url="https://x.com/i/status/1", db_path=db_path
    )
    assert ok.accepted
    d = db.get_draft("draft_x", db_path)
    assert d.status == "published"
    assert d.published_url == "https://x.com/i/status/1"
    assert d.error_message is None
    assert db.has_been_published("draft_x", Platform.X, db_path)

    # any further attempt is refused and nothing new is written
    for status in ("started", "success", "failed"):
        dup = db.log_publish_attempt(
            "draft_x", Platform.X, status, published_url="https://x.com/i/status/2", db_path=db_path
        )
        assert not dup.accepted
        assert dup.reason == "already_published"
    attempts = db.list_publish_attempts("draft_x", db_path)
    assert [a["status"] for a in attempts] == ["started", "failed", "success"]
    assert db.get_draft("draft_x", db_path).published_url == "https://x.com/i/status/1"

    # other drafts are unaffected
    assert not db.has_been_published("draft_li", Platform.LINKEDIN, db_path)


def test_unique_index_blocks_second_success_even_bypassing_api(db_path: Path):
    import sqlite3

    db.save_campaign(make_campaign(), db_path)
    db.log_publish_attempt("draft_x", Platform.X, "success", db_path=db_path)
    with db.connect(db_path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO publish_attempts (draft_id, platform, idempotency_key, status, created_at)"
            " VALUES ('draft_x', 'x', 'x:draft_x', 'success', 'now')"
        )


def test_resaving_stale_campaign_does_not_unpublish(db_path: Path):
    camp = make_campaign()
    db.save_campaign(camp, db_path)
    db.log_publish_attempt(
        "draft_x", Platform.X, "success", published_url="https://x.com/i/status/9", db_path=db_path
    )
    db.save_campaign(camp, db_path)  # in-memory copy still says pending_approval
    d = db.get_draft("draft_x", db_path)
    assert d.status == "published"
    assert d.published_url == "https://x.com/i/status/9"


def test_publish_attempt_rejects_wrong_platform_or_unknown_draft(db_path: Path):
    db.save_campaign(make_campaign(), db_path)
    with pytest.raises(ValueError):
        db.log_publish_attempt("draft_x", Platform.LINKEDIN, "started", db_path=db_path)
    with pytest.raises(KeyError):
        db.log_publish_attempt("ghost", Platform.X, "started", db_path=db_path)


def test_save_and_get_media(db_path: Path):
    m = MediaItem(media_id="m1", local_path="a.jpg", media_type="image", width=10, height=10)
    db.save_media(m, db_path)
    db.save_media(m.model_copy(update={"public_url": "https://cdn.example.com/a.jpg"}), db_path)
    got = db.get_media("m1", db_path)
    assert got.public_url == "https://cdn.example.com/a.jpg"


# --------------------------------------------------------------------------- instagram images


def test_instagram_png_is_converted_to_jpeg_in_staging(tmp_path: Path, staging: Path):
    src = make_image(tmp_path / "screenshot.png", (1080, 1350), "PNG", mode="RGBA")
    res = prepare_and_validate_media(str(src), Platform.INSTAGRAM, "New release!",
                                     staging_dir=staging)
    assert res.ok, res.errors
    assert res.post_kind == "feed_image"
    staged = Path(res.staged_path)
    assert staged.parent == staging
    assert staged.suffix == ".jpg"
    with Image.open(staged) as im:
        assert im.format == "JPEG"
        assert im.mode == "RGB"
        assert im.size == (1080, 1350)
    assert res.media.local_path == str(staged)
    assert res.media.format == "JPEG"
    assert src.exists()  # original untouched
    assert any("public_url" in w for w in res.warnings)

    # staging is idempotent: same input -> same file, no duplicates
    again = prepare_and_validate_media(str(src), Platform.INSTAGRAM, staging_dir=staging)
    assert again.staged_path == res.staged_path
    assert len(list(staging.glob("*.jpg"))) == 1


def test_instagram_webp_is_converted(tmp_path: Path, staging: Path):
    src = make_image(tmp_path / "demo.webp", (1200, 1200), "WEBP")
    res = prepare_and_validate_media(str(src), Platform.INSTAGRAM, staging_dir=staging)
    assert res.ok, res.errors
    assert res.staged_path and res.staged_path.endswith(".jpg")


def test_instagram_jpeg_passes_without_staging(tmp_path: Path, staging: Path):
    src = make_image(tmp_path / "photo.jpg", (1080, 1080), "JPEG")
    res = prepare_and_validate_media(str(src), Platform.INSTAGRAM, staging_dir=staging)
    assert res.ok, res.errors
    assert res.staged_path is None
    assert res.media.local_path == str(src)
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.parametrize("size", [(1000, 2000), (2000, 1000), (1080, 1920)])
def test_instagram_rejects_bad_aspect_ratio(tmp_path: Path, staging: Path, size):
    src = make_image(tmp_path / "bad.png", size, "PNG")
    res = prepare_and_validate_media(str(src), Platform.INSTAGRAM, staging_dir=staging)
    assert not res.ok
    assert any("aspect ratio" in e for e in res.errors)
    # rejected images are not staged
    assert res.staged_path is None
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.parametrize("size", [(1080, 1350), (1910, 1000)])
def test_instagram_accepts_aspect_ratio_bounds(tmp_path: Path, staging: Path, size):
    src = make_image(tmp_path / "edge.jpg", size, "JPEG")
    assert prepare_and_validate_media(str(src), Platform.INSTAGRAM, staging_dir=staging).ok


def test_instagram_requires_media_and_caption_limit(tmp_path: Path, staging: Path):
    res = prepare_and_validate_media(None, Platform.INSTAGRAM, "text only", staging_dir=staging)
    assert not res.ok
    src = make_image(tmp_path / "p.jpg", (1080, 1080), "JPEG")
    res = prepare_and_validate_media(str(src), Platform.INSTAGRAM, "a" * 2201, staging_dir=staging)
    assert not res.ok and any("2,200" in e for e in res.errors)


def test_missing_file_is_an_error(staging: Path):
    res = prepare_and_validate_media("/nope/missing.png", Platform.X, "hi", staging_dir=staging)
    assert not res.ok and "not found" in res.errors[0]


# --------------------------------------------------------------------------- X


def test_x_weighted_length_counts_urls_as_23():
    assert x_weighted_length("hello") == 5
    assert x_weighted_length("see https://github.com/example/a-very-long-repo-name/tree/main") == 4 + 23
    assert x_weighted_length("a http://x.co b https://y.io/z") == len("a  b ") + 46


def test_x_280_limit_enforced(staging: Path):
    ok = prepare_and_validate_media(None, Platform.X, "a" * 280, staging_dir=staging)
    assert ok.ok and ok.caption_length == 280

    too_long = prepare_and_validate_media(None, Platform.X, "a" * 281, staging_dir=staging)
    assert not too_long.ok
    assert any("280" in e for e in too_long.errors)


def test_x_url_counting_affects_limit(staging: Path):
    url = "https://github.com/example/" + "r" * 200  # 227 raw chars, counts as 23
    caption = "a" * 257 + url  # 257 + 23 = 280
    assert len(caption) > 280
    assert prepare_and_validate_media(None, Platform.X, caption, staging_dir=staging).ok
    assert not prepare_and_validate_media(None, Platform.X, "a" + caption, staging_dir=staging).ok


def test_x_premium_allows_long_posts(staging: Path):
    long_post = "a" * 5000
    assert not prepare_and_validate_media(None, Platform.X, long_post, staging_dir=staging).ok
    assert prepare_and_validate_media(None, Platform.X, long_post, is_x_premium=True,
                                      staging_dir=staging).ok
    assert not prepare_and_validate_media(None, Platform.X, "a" * 25_001, is_x_premium=True,
                                          staging_dir=staging).ok


def test_x_image_format_check(tmp_path: Path, staging: Path):
    png = make_image(tmp_path / "s.png", (800, 600), "PNG")
    assert prepare_and_validate_media(str(png), Platform.X, "hi", staging_dir=staging).ok
    bmp = make_image(tmp_path / "s.bmp", (800, 600), "BMP")
    res = prepare_and_validate_media(str(bmp), Platform.X, "hi", staging_dir=staging)
    assert not res.ok


# --------------------------------------------------------------------------- YouTube / video


def _fake_video(path: Path, brand: bytes = b"isom") -> Path:
    path.write_bytes(b"\x00\x00\x00\x18ftyp" + brand + b"\x00" * 64)
    return path


@pytest.fixture()
def fake_probe(monkeypatch):
    """Patch probe_video so video tests don't depend on ffmpeg being installed."""
    def install(width, height, duration, fmt="mp4"):
        monkeypatch.setattr(
            media_prep,
            "probe_video",
            lambda p: {"format": fmt, "width": width, "height": height,
                       "duration_sec": duration, "probed_with": "test"},
        )
    return install


def test_youtube_vertical_short_is_flagged(tmp_path: Path, staging: Path, fake_probe):
    fake_probe(1080, 1920, 42.0)
    vid = _fake_video(tmp_path / "demo.mp4")
    res = prepare_and_validate_media(str(vid), Platform.YOUTUBE, "Demo", staging_dir=staging)
    assert res.ok, res.errors
    assert res.post_kind == "youtube_short"
    assert any("youtube_short" in w for w in res.warnings)


@pytest.mark.parametrize("w,h,d", [(1920, 1080, 30.0), (1080, 1920, 61.0), (1080, 1080, 20.0)])
def test_youtube_non_shorts_not_flagged(tmp_path: Path, staging: Path, fake_probe, w, h, d):
    fake_probe(w, h, d)
    vid = _fake_video(tmp_path / "demo.mp4")
    res = prepare_and_validate_media(str(vid), Platform.YOUTUBE, staging_dir=staging)
    assert res.ok
    assert res.post_kind == "youtube_video"
    assert not any("youtube_short" in w for w in res.warnings)


def test_youtube_requires_mp4_or_mov(tmp_path: Path, staging: Path):
    img = make_image(tmp_path / "thumb.png", (1280, 720), "PNG")
    assert not prepare_and_validate_media(str(img), Platform.YOUTUBE, staging_dir=staging).ok
    assert not prepare_and_validate_media(None, Platform.YOUTUBE, staging_dir=staging).ok


def test_fake_extension_video_is_rejected(tmp_path: Path, staging: Path):
    bogus = tmp_path / "not_really.mp4"
    bogus.write_bytes(b"this is text, not a video")
    res = prepare_and_validate_media(str(bogus), Platform.YOUTUBE, staging_dir=staging)
    assert not res.ok


def test_header_sniffing_detects_mov(tmp_path: Path):
    assert media_prep._sniff_video_container(_fake_video(tmp_path / "a.mov", b"qt  ")) == "mov"
    assert media_prep._sniff_video_container(_fake_video(tmp_path / "a.mp4")) == "mp4"


def test_instagram_reel_rules(tmp_path: Path, staging: Path, fake_probe):
    vid = _fake_video(tmp_path / "reel.mp4")
    fake_probe(1080, 1920, 30.0)
    res = prepare_and_validate_media(str(vid), Platform.INSTAGRAM, "reel", staging_dir=staging)
    assert res.ok and res.post_kind == "reel"
    assert not any("9:16" in w for w in res.warnings)

    fake_probe(1920, 1080, 30.0)
    res = prepare_and_validate_media(str(vid), Platform.INSTAGRAM, staging_dir=staging)
    assert res.ok and any("9:16" in w for w in res.warnings)

    fake_probe(1080, 1920, 2.0)
    assert not prepare_and_validate_media(str(vid), Platform.INSTAGRAM, staging_dir=staging).ok
    fake_probe(1080, 1920, 16 * 60.0)
    assert not prepare_and_validate_media(str(vid), Platform.INSTAGRAM, staging_dir=staging).ok


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_real_ffprobe_short_detection(tmp_path: Path, staging: Path):
    out = tmp_path / "real_short.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=180x320:d=2",
         "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )
    res = prepare_and_validate_media(str(out), Platform.YOUTUBE, staging_dir=staging)
    assert res.ok, res.errors
    assert res.media.width == 180 and res.media.height == 320
    assert res.media.duration_sec == pytest.approx(2.0, abs=0.2)
    assert res.post_kind == "youtube_short"


# --------------------------------------------------------------------------- LinkedIn


def test_linkedin_text_limit_and_attachments(tmp_path: Path, staging: Path, fake_probe):
    assert prepare_and_validate_media(None, Platform.LINKEDIN, "a" * 3000, staging_dir=staging).ok
    assert not prepare_and_validate_media(None, Platform.LINKEDIN, "a" * 3001,
                                          staging_dir=staging).ok
    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    assert prepare_and_validate_media(str(pdf), Platform.LINKEDIN, "deck", staging_dir=staging).ok
    fake_probe(1920, 1080, 30.0, fmt="mov")
    mov = _fake_video(tmp_path / "clip.mov", b"qt  ")
    assert not prepare_and_validate_media(str(mov), Platform.LINKEDIN, staging_dir=staging).ok


# --------------------------------------------------------------------------- dev platforms


@pytest.mark.parametrize(
    "platform", [Platform.GITHUB, Platform.DEVTO, Platform.HASHNODE, Platform.HUGGINGFACE]
)
def test_dev_platforms_markdown_readiness(tmp_path: Path, staging: Path, platform):
    md = tmp_path / "README.md"
    md.write_text("# rag-indexer\n\nRepo: https://github.com/example/rag-indexer\n", "utf-8")
    res = prepare_and_validate_media(str(md), platform, staging_dir=staging)
    assert res.ok, res.errors
    assert res.post_kind == "markdown_article"

    empty = prepare_and_validate_media(None, platform, "   ", staging_dir=staging)
    assert not empty.ok


def test_dev_platform_url_and_fence_checks(staging: Path):
    body = "# T\n\nDemo: http://demo.example.com\nBad: https://nodot\n```python\nprint(1)\n"
    res = prepare_and_validate_media(None, Platform.DEVTO, body, staging_dir=staging)
    assert not res.ok
    assert any("malformed URL" in e for e in res.errors)
    assert any("non-HTTPS" in w for w in res.warnings)
    assert any("code fence" in w for w in res.warnings)


def test_huggingface_front_matter_hint(staging: Path):
    res = prepare_and_validate_media(None, Platform.HUGGINGFACE, "# Model\n", staging_dir=staging)
    assert res.ok and any("front matter" in w for w in res.warnings)
    res = prepare_and_validate_media(None, Platform.HUGGINGFACE,
                                     "---\nlicense: mit\n---\n# Model\n", staging_dir=staging)
    assert not any("front matter" in w for w in res.warnings)
