"""Media inspection, staging and per-platform validation.

``prepare_and_validate_media`` never raises for bad input: it returns a
``MediaValidationResult`` whose ``errors`` block publishing and whose ``warnings``
are advisory (they are meant to be copied onto ``PlatformPostDraft.warnings``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from shipcast.models import MediaItem, MediaType, Platform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGING_DIR = PROJECT_ROOT / "media_staging"

MB = 1024 * 1024

# ---- platform limits (kept as module constants so later stages / config can tune them)
IG_IMAGE_MAX_BYTES = 8 * MB
IG_MIN_ASPECT = 0.8  # 4:5
IG_MAX_ASPECT = 1.91  # 1.91:1
IG_REEL_MIN_SEC = 3
IG_REEL_MAX_SEC = 15 * 60
IG_REEL_MAX_BYTES = 300 * MB
IG_CAPTION_MAX = 2200
IG_HASHTAG_MAX = 30

YT_SHORT_MAX_SEC = 60
YT_DESCRIPTION_MAX = 5000

X_MAX_CHARS = 280
X_PREMIUM_MAX_CHARS = 25_000
X_URL_WEIGHT = 23
X_IMAGE_MAX_BYTES = 5 * MB
X_GIF_MAX_BYTES = 15 * MB
X_VIDEO_MAX_BYTES = 512 * MB
X_VIDEO_MAX_SEC = 140

LINKEDIN_MAX_CHARS = 3000
LINKEDIN_IMAGE_MAX_BYTES = 8 * MB  # conservative; LinkedIn docs vary by endpoint
LINKEDIN_VIDEO_MAX_BYTES = 500 * MB
LINKEDIN_DOC_MAX_BYTES = 100 * MB

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
MARKDOWN_EXTS = {".md", ".markdown", ".txt"}
DOCUMENT_EXTS = {".pdf", ".ppt", ".pptx", ".doc", ".docx"}

URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+", re.IGNORECASE)

PostKind = Literal[
    "text",
    "feed_image",
    "reel",
    "youtube_video",
    "youtube_short",
    "x_post",
    "linkedin_post",
    "markdown_article",
]


class MediaValidationResult(BaseModel):
    platform: Platform
    ok: bool = True
    post_kind: PostKind | None = None
    media: MediaItem | None = None
    staged_path: str | None = None
    caption_length: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def error(self, msg: str) -> None:
        self.errors.append(msg)
        self.ok = False

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)


# --------------------------------------------------------------------------- helpers


def x_weighted_length(text: str) -> int:
    """Approximate X character count: every http(s) URL counts as 23 chars."""
    urls = URL_RE.findall(text)
    stripped = URL_RE.sub("", text)
    return len(stripped) + X_URL_WEIGHT * len(urls)


def _sniff_video_container(path: Path) -> str | None:
    """Identify MP4/MOV (ISO-BMFF ``ftyp``), WebM/MKV and AVI from file magic bytes."""
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
    except OSError:
        return None
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        return "mov" if brand == b"qt  " else "mp4"
    if len(head) >= 8 and head[4:8] in (b"moov", b"mdat", b"wide", b"free"):
        return "mov"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm" if path.suffix.lower() == ".webm" else "mkv"
    if head.startswith(b"RIFF") and head[8:12] == b"AVI ":
        return "avi"
    return None


def probe_video(path: Path) -> dict:
    """Return ``{format, width, height, duration_sec}``; values may be None.

    Uses ``ffprobe`` when installed, otherwise falls back to container magic bytes.
    """
    info: dict = {
        "format": _sniff_video_container(path),
        "width": None,
        "height": None,
        "duration_sec": None,
        "probed_with": "header",
    }
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return info
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        data = json.loads(proc.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return info
    vstream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
    )
    if vstream:
        w, h = vstream.get("width"), vstream.get("height")
        rotation = _stream_rotation(vstream)
        if w and h and rotation in (90, 270):
            w, h = h, w
        info["width"], info["height"] = w, h
    duration = (data.get("format") or {}).get("duration") or (vstream or {}).get("duration")
    if duration is not None:
        try:
            info["duration_sec"] = float(duration)
        except ValueError:
            pass
    info["probed_with"] = "ffprobe"
    return info


def _stream_rotation(stream: dict) -> int:
    rot = (stream.get("tags") or {}).get("rotate")
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            rot = sd["rotation"]
    try:
        return abs(int(float(rot))) % 360 if rot is not None else 0
    except (TypeError, ValueError):
        return 0


def _classify(path: Path) -> MediaType | Literal["document"]:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in MARKDOWN_EXTS:
        return "markdown"
    if ext in DOCUMENT_EXTS:
        return "document"
    # Unknown extension: sniff.
    if _sniff_video_container(path):
        return "video"
    try:
        with Image.open(path) as im:
            im.verify()
        return "image"
    except (UnidentifiedImageError, OSError):
        return "none"


def _inspect(path: Path) -> tuple[MediaItem, str | None]:
    """Build a MediaItem from a local file. Returns (item, problem)."""
    kind = _classify(path)
    if kind == "image":
        try:
            with Image.open(path) as im:
                fmt = (im.format or path.suffix.lstrip(".")).upper()
                width, height = im.size
        except (UnidentifiedImageError, OSError) as exc:
            return MediaItem(local_path=str(path), media_type="image"), f"unreadable image: {exc}"
        return (
            MediaItem(
                local_path=str(path), media_type="image", width=width, height=height, format=fmt
            ),
            None,
        )
    if kind == "video":
        info = probe_video(path)
        fmt = info["format"] or path.suffix.lstrip(".").lower()
        item = MediaItem(
            local_path=str(path),
            media_type="video",
            width=info["width"],
            height=info["height"],
            duration_sec=info["duration_sec"],
            format=fmt,
        )
        if info["format"] is None:
            return item, "file extension says video but the header is not a recognised container"
        return item, None
    if kind == "markdown":
        return MediaItem(local_path=str(path), media_type="markdown", format="markdown"), None
    if kind == "document":
        # Documents (LinkedIn carousels) have no dedicated MediaType; carry the format.
        return (
            MediaItem(local_path=str(path), media_type="none", format=path.suffix.lstrip(".").lower()),
            None,
        )
    return MediaItem(local_path=str(path), media_type="none"), "unrecognised media file"


def _content_hash(path: Path, length: int = 10) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def stage_as_jpeg(
    src: Path, staging_dir: Path, *, suffix: str = "", max_bytes: int | None = None
) -> Path:
    """Convert any Pillow-readable image to an RGB JPEG in ``staging_dir``.

    The output name contains a content hash, so re-staging the same file is a no-op.
    Transparent pixels are flattened onto white.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    out = staging_dir / f"{src.stem}{suffix}_{_content_hash(src)}.jpg"
    if out.exists() and (max_bytes is None or out.stat().st_size <= max_bytes):
        return out
    with Image.open(src) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[-1])
        else:
            rgb = im.convert("RGB")
    tmp = out.with_suffix(".jpg.tmp")
    for quality in (92, 85, 75, 65, 55):
        rgb.save(tmp, format="JPEG", quality=quality, optimize=True)
        if max_bytes is None or tmp.stat().st_size <= max_bytes:
            break
    os.replace(tmp, out)
    return out


def _check_caption(result: MediaValidationResult, caption: str, limit: int, label: str) -> None:
    result.caption_length = len(caption)
    if len(caption) > limit:
        result.error(f"{label} caption is {len(caption):,} chars; limit is {limit:,}")


def _check_urls(result: MediaValidationResult, text: str) -> None:
    for url in URL_RE.findall(text):
        url = url.rstrip(".,;:!?")
        if url.lower().startswith("http://"):
            result.warn(f"non-HTTPS link: {url}")
        host = url.split("://", 1)[1].split("/", 1)[0]
        if "." not in host and not host.startswith("localhost"):
            result.error(f"malformed URL: {url}")
        elif host.startswith(("localhost", "127.", "0.0.0.0")):
            result.warn(f"link points at a local address and won't work for readers: {url}")


def _size(path: Path) -> int:
    return path.stat().st_size


# --------------------------------------------------------------------------- platforms


def _instagram(result: MediaValidationResult, path: Path | None, item: MediaItem | None,
               caption: str, staging_dir: Path) -> None:
    _check_caption(result, caption, IG_CAPTION_MAX, "Instagram")
    if caption.count("#") > IG_HASHTAG_MAX:
        result.warn(f"Instagram allows at most {IG_HASHTAG_MAX} hashtags per post")
    result.warn(
        "Instagram (Meta Graph API) needs a public HTTPS public_url for the media "
        "to create the container; upload the staged file somewhere public before publishing"
    )
    if path is None or item is None:
        result.error("Instagram posts require an image or video")
        return

    if item.media_type == "image":
        result.post_kind = "feed_image"
        ratio = item.aspect_ratio
        if ratio is None:
            result.error("could not read image dimensions")
            return
        if not (IG_MIN_ASPECT - 1e-3 <= ratio <= IG_MAX_ASPECT + 1e-3):
            result.error(
                f"Instagram feed aspect ratio {ratio:.3f} ({item.width}x{item.height}) is outside "
                f"{IG_MIN_ASPECT} (4:5) to {IG_MAX_ASPECT} (1.91:1); crop it first"
            )
            return
        fmt = (item.format or "").upper()
        if fmt in ("JPEG", "JPG", "MPO"):
            if _size(path) > IG_IMAGE_MAX_BYTES:
                staged = stage_as_jpeg(path, staging_dir, suffix="_instagram",
                                       max_bytes=IG_IMAGE_MAX_BYTES)
                result.warn("JPEG was over 8 MB; recompressed into media_staging/")
                _apply_staged(result, item, staged)
        elif fmt in ("PNG", "WEBP"):
            staged = stage_as_jpeg(path, staging_dir, suffix="_instagram",
                                   max_bytes=IG_IMAGE_MAX_BYTES)
            result.warn(f"converted {fmt} to JPEG for Instagram: {staged.name}")
            _apply_staged(result, item, staged)
        else:
            result.error(f"Instagram feed images must be JPEG (PNG/WebP auto-convert); got {fmt}")
            return
        final = Path(result.staged_path or path)
        if _size(final) > IG_IMAGE_MAX_BYTES:
            result.error(f"image is {_size(final) / MB:.1f} MB; Instagram limit is 8 MB")
        return

    if item.media_type == "video":
        result.post_kind = "reel"
        _check_video_container(result, item, {"mp4", "mov"}, "Instagram Reels")
        if _size(path) > IG_REEL_MAX_BYTES:
            result.error(f"video is {_size(path) / MB:.0f} MB; Reels limit is 300 MB")
        d = item.duration_sec
        if d is None:
            result.warn("could not read video duration (install ffprobe); Reels need 3 s to 15 min")
        elif not (IG_REEL_MIN_SEC <= d <= IG_REEL_MAX_SEC):
            result.error(f"Reel duration {d:.1f}s is outside 3 s to 15 min")
        ratio = item.aspect_ratio
        if ratio is not None and abs(ratio - 9 / 16) > 0.02:
            result.warn(f"Reels look best at 9:16 (0.5625); this video is {ratio:.3f}")
        return

    result.error(f"Instagram does not accept {item.media_type} media")


def _apply_staged(result: MediaValidationResult, item: MediaItem, staged: Path) -> None:
    with Image.open(staged) as im:
        w, h = im.size
    result.staged_path = str(staged)
    result.media = item.model_copy(
        update={"local_path": str(staged), "format": "JPEG", "width": w, "height": h}
    )


def _check_video_container(result: MediaValidationResult, item: MediaItem,
                           allowed: set[str], label: str) -> None:
    fmt = (item.format or "").lower()
    if fmt not in allowed:
        result.error(f"{label} needs {'/'.join(sorted(a.upper() for a in allowed))}; got {fmt or 'unknown'}")


def _youtube(result: MediaValidationResult, path: Path | None, item: MediaItem | None,
             caption: str) -> None:
    _check_caption(result, caption, YT_DESCRIPTION_MAX, "YouTube description")
    if path is None or item is None or item.media_type != "video":
        result.error("YouTube uploads require a video file")
        return
    result.post_kind = "youtube_video"
    _check_video_container(result, item, {"mp4", "mov"}, "YouTube")
    d, w, h = item.duration_sec, item.width, item.height
    if d is None or w is None or h is None:
        result.warn("could not read video dimensions/duration (install ffprobe); Short detection skipped")
        return
    if h > w and d <= YT_SHORT_MAX_SEC:
        result.post_kind = "youtube_short"
        result.warn(
            f"youtube_short: vertical {w}x{h}, {d:.1f}s; will be published as a YouTube Short "
            "(add #Shorts to the title or description)"
        )


def _x(result: MediaValidationResult, path: Path | None, item: MediaItem | None,
       caption: str, is_x_premium: bool) -> None:
    result.post_kind = "x_post"
    limit = X_PREMIUM_MAX_CHARS if is_x_premium else X_MAX_CHARS
    length = x_weighted_length(caption)
    result.caption_length = length
    if length > limit:
        tier = "X Premium" if is_x_premium else "X (non-Premium)"
        result.error(f"{tier} post is {length:,} weighted chars (URLs = 23); limit is {limit:,}")
    if path is None or item is None:
        return
    if item.media_type == "image":
        fmt = (item.format or "").upper()
        if fmt not in ("JPEG", "PNG", "WEBP", "GIF", "MPO"):
            result.error(f"X images must be JPEG/PNG/WebP/GIF; got {fmt}")
        cap = X_GIF_MAX_BYTES if fmt == "GIF" else X_IMAGE_MAX_BYTES
        if _size(path) > cap:
            result.error(f"image is {_size(path) / MB:.1f} MB; X limit is {cap // MB} MB")
    elif item.media_type == "video":
        _check_video_container(result, item, {"mp4", "mov"}, "X")
        if _size(path) > X_VIDEO_MAX_BYTES:
            result.error(f"video is {_size(path) / MB:.0f} MB; X limit is 512 MB")
        if item.duration_sec is not None and item.duration_sec > X_VIDEO_MAX_SEC:
            msg = f"video is {item.duration_sec:.0f}s; X allows {X_VIDEO_MAX_SEC}s without Premium"
            result.warn(msg) if is_x_premium else result.error(msg)
    else:
        result.error(f"X does not accept {item.media_type or 'this'} attachments")


def _linkedin(result: MediaValidationResult, path: Path | None, item: MediaItem | None,
              caption: str) -> None:
    result.post_kind = "linkedin_post"
    _check_caption(result, caption, LINKEDIN_MAX_CHARS, "LinkedIn")
    if path is None or item is None:
        return
    if item.media_type == "image":
        fmt = (item.format or "").upper()
        if fmt not in ("JPEG", "PNG", "GIF", "MPO"):
            result.error(f"LinkedIn images must be JPEG/PNG/GIF; got {fmt}")
        if _size(path) > LINKEDIN_IMAGE_MAX_BYTES:
            result.warn("image is over 8 MB; LinkedIn may reject it")
    elif item.media_type == "video":
        _check_video_container(result, item, {"mp4"}, "LinkedIn")
        if _size(path) > LINKEDIN_VIDEO_MAX_BYTES:
            result.error("video is over 500 MB")
    elif item.format in ("pdf", "ppt", "pptx", "doc", "docx"):
        if _size(path) > LINKEDIN_DOC_MAX_BYTES:
            result.error("document is over 100 MB")
    else:
        result.error("LinkedIn attachments must be an image, MP4 video, or PDF/PPT(X)/DOC(X)")


def _markdown_platform(result: MediaValidationResult, platform: Platform, path: Path | None,
                       item: MediaItem | None, caption: str) -> None:
    result.post_kind = "markdown_article"
    body = caption
    if item is not None and item.media_type == "markdown" and path is not None:
        try:
            body = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            result.error("markdown file is not valid UTF-8")
            return
        if caption:
            body = caption + "\n\n" + body
    elif item is not None and item.media_type == "video":
        result.warn(f"{platform.value} can't host video; link the demo (e.g. YouTube) instead")
    elif item is not None and item.media_type == "image":
        result.warn(f"{platform.value} needs images at a public URL to embed them in Markdown")
    elif item is not None:
        result.error(f"unsupported attachment for {platform.value}")

    result.caption_length = len(body)
    if not body.strip():
        result.error(f"{platform.value} needs non-empty Markdown/text content")
        return
    if body.count("```") % 2:
        result.warn("unbalanced ``` code fence in Markdown")
    _check_urls(result, body)
    if platform is Platform.HUGGINGFACE and not body.lstrip().startswith("---"):
        result.warn("Hugging Face model/space cards usually start with YAML front matter (---)")
    if platform in (Platform.DEVTO, Platform.HASHNODE) and not re.search(r"^#\s", body, re.M):
        result.warn(f"{platform.value} articles need a title; none found as a '# ' heading")


# --------------------------------------------------------------------------- entry point


def prepare_and_validate_media(
    media_path: str | None,
    platform: Platform,
    caption: str = "",
    is_x_premium: bool = False,
    *,
    staging_dir: str | os.PathLike[str] | None = None,
) -> MediaValidationResult:
    """Inspect ``media_path`` for ``platform``, stage a converted copy if needed, and validate.

    ``staging_dir`` defaults to ``$SHIPCAST_STAGING_DIR`` or ``<project>/media_staging``.
    """
    platform = Platform(platform)
    stage = Path(staging_dir or os.environ.get("SHIPCAST_STAGING_DIR") or DEFAULT_STAGING_DIR)
    result = MediaValidationResult(platform=platform, post_kind="text")

    path: Path | None = None
    item: MediaItem | None = None
    if media_path:
        path = Path(media_path)
        if not path.is_file():
            result.error(f"media file not found: {media_path}")
            return result
        item, problem = _inspect(path)
        result.media = item
        if problem:
            result.error(problem)
            return result

    if platform is Platform.INSTAGRAM:
        _instagram(result, path, item, caption, stage)
    elif platform is Platform.YOUTUBE:
        _youtube(result, path, item, caption)
    elif platform is Platform.X:
        _x(result, path, item, caption, is_x_premium)
    elif platform is Platform.LINKEDIN:
        _linkedin(result, path, item, caption)
    else:
        _markdown_platform(result, platform, path, item, caption)
    return result
