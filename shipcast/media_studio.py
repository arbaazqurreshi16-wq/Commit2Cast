"""Zero-input media generation: a social promo card and a narrated vertical Short/Reel.

Everything is rendered locally (Pillow for frames, the ffmpeg binary bundled with
``imageio-ffmpeg`` for encoding), so it works on Windows/macOS/Linux with no paid APIs.
Voiceover uses ``edge-tts`` when the network allows; otherwise the video gets a silent AAC
track so it is still a valid upload. All on-screen text and narration come from the
``ProjectBrief`` only (same grounding rule as the text generator).
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import tempfile
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageChops, ImageDraw, ImageFont

from shipcast import db
from shipcast.models import MediaItem, Platform, PlatformPostDraft, ProjectBrief

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGING_DIR = PROJECT_ROOT / "media_staging"

CARD_SIZE = (1080, 1350)
SHORT_SIZE = (1080, 1920)
MAX_SHORT_SECONDS = 30.0
DEFAULT_VOICE = "en-US-AndrewNeural"

# Which generated asset goes to which platform.
CARD_PLATFORMS = (Platform.X, Platform.LINKEDIN)
SHORT_PLATFORMS = (Platform.YOUTUBE, Platform.INSTAGRAM)

BG = (15, 17, 21)
PANEL = (28, 32, 41)
BORDER = (48, 54, 66)
TEXT = (230, 232, 238)
MUTED = (154, 163, 178)
ACCENT = (110, 168, 254)
OK = (63, 185, 80)


# --------------------------------------------------------------------------- fonts


_FONT_CANDIDATES = {
    "bold": [
        "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "regular": [
        "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "mono": [
        "C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
}
_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _font_cache:
        loaded = None
        for path in _FONT_CANDIDATES.get(kind, []):
            if os.path.exists(path):
                try:
                    loaded = ImageFont.truetype(path, size)
                    break
                except OSError:
                    continue
        _font_cache[key] = loaded or ImageFont.load_default(size=size)
    return _font_cache[key]


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int, max_lines: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= max_width:
            line = trial
            continue
        if line:
            lines.append(line)
        line = word
        if len(lines) == max_lines:
            break
    if line and len(lines) < max_lines:
        lines.append(line)
    consumed = len(" ".join(lines).split())
    if consumed < len(words) and lines:
        last = lines[-1]
        while last and draw.textlength(last + "…", font=fnt) > max_width:
            last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
        lines[-1] = last.rstrip(" ,;:-") + "…"
    return lines


def _text_block(draw, xy, text, fnt, fill, max_width, max_lines, spacing=1.25) -> int:
    x, y = xy
    for line in _wrap(draw, text, fnt, max_width, max_lines):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += int(fnt.size * spacing)
    return y


def _fit_font(draw, text: str, kind: str, start: int, minimum: int, width: int):
    size = start
    while size > minimum and draw.textlength(text, font=font(kind, size)) > width:
        size -= 2
    return font(kind, size)


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return m.group(1) if m else text


def _display_url(url: str | None) -> str | None:
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/") if url else None


def _badge(draw, x, y, label, value, max_width, measure_only=False) -> tuple[int, int]:
    """Draw a metric badge (unless ``measure_only``), return its (width, height)."""
    lf, vf = font("regular", 26), font("bold", 34)
    label = _wrap(draw, label, lf, max_width - 48, 1)[0]
    value = _wrap(draw, value, vf, max_width - 48, 1)[0]
    w = int(max(draw.textlength(label, font=lf), draw.textlength(value, font=vf))) + 48
    h = 104
    if measure_only:
        return w, h
    draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=PANEL, outline=OK, width=2)
    draw.text((x + 24, y + 16), label, font=lf, fill=MUTED)
    draw.text((x + 24, y + 50), value, font=vf, fill=TEXT)
    return w, h


def _center_band(img: Image.Image, top: int, bottom: int) -> None:
    """Vertically centre whatever was drawn between ``top`` and ``bottom`` (in place)."""
    band = img.crop((0, top, img.width, bottom))
    bbox = ImageChops.difference(band, Image.new("RGB", band.size, BG)).getbbox()
    if not bbox:
        return
    content = band.crop((0, bbox[1], img.width, bbox[3]))
    img.paste(BG, (0, top, img.width, bottom))
    y = top + (bottom - top - content.height) // 2
    img.paste(content, (0, y))


# --------------------------------------------------------------------------- card


def render_card(brief: ProjectBrief, out_path: Path) -> Path:
    """1080x1350 RGB JPEG promo card for Instagram Feed, LinkedIn and X."""
    W, H = CARD_SIZE
    pad = 72
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 10), fill=ACCENT)

    d.text((pad, 70), "SHIPPED", font=font("bold", 28), fill=ACCENT)
    y = _text_block(d, (pad, 130), brief.title, font("bold", 84), TEXT, W - 2 * pad, 2, 1.15)
    y = _text_block(d, (pad, y + 24), _first_sentence(brief.summary), font("regular", 40),
                    MUTED, W - 2 * pad, 4, 1.35)

    if brief.key_features:
        y += 40
        d.text((pad, y), "KEY FEATURES", font=font("bold", 26), fill=ACCENT)
        y += 52
        for feat in brief.key_features[:3]:
            d.ellipse((pad, y + 14, pad + 16, y + 30), fill=ACCENT)
            y = _text_block(d, (pad + 36, y), feat.rstrip(". "), font("regular", 40), TEXT,
                            W - 2 * pad - 36, 2, 1.3) + 16

    if brief.metrics:
        y += 30
        x = pad
        for label, value in list(brief.metrics.items())[:3]:
            bw, bh = _badge(d, x, y, label, value, W - 2 * pad, measure_only=True)
            if x + bw > W - pad and x != pad:  # wrap to next row
                x, y = pad, y + bh + 18
            if y + bh > H - 170:
                break
            _badge(d, x, y, label, value, W - 2 * pad)
            x += bw + 18

    _center_band(img, 110, H - 170)
    footer = _display_url(brief.repo_url or brief.demo_url)
    d.line((pad, H - 150, W - pad, H - 150), fill=BORDER, width=2)
    if footer:
        _text_block(d, (pad, H - 118), footer, _fit_font(d, footer, "mono", 34, 20, W - 2 * pad),
                    TEXT, W - 2 * pad, 1)
    if brief.tags:
        tags = "  ".join("#" + re.sub(r"\W+", "", t) for t in brief.tags[:4])
        _text_block(d, (pad, H - 66), tags, font("regular", 28), MUTED, W - 2 * pad, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "JPEG", quality=92, optimize=True)
    return out_path


# --------------------------------------------------------------------------- short slides


def build_slides(brief: ProjectBrief) -> list[dict]:
    """3-4 slides (hook, features, metrics, CTA), each with on-screen text and narration."""
    slides = [{
        "kind": "hook",
        "heading": brief.title,
        "body": [_first_sentence(brief.summary)],
        "narration": f"Just shipped {brief.title}. {_first_sentence(brief.summary)}",
    }]
    if brief.key_features:
        feats = [f.rstrip(". ") for f in brief.key_features[:4]]
        slides.append({
            "kind": "features", "heading": "How it works", "body": feats,
            "narration": "Key features: " + ". ".join(feats) + ".",
        })
    if brief.metrics:
        items = list(brief.metrics.items())[:3]
        slides.append({
            "kind": "metrics", "heading": "Results", "body": [f"{k}: {v}" for k, v in items],
            "narration": "Results. " + ". ".join(f"{k}: {v}" for k, v in items) + ".",
        })
    link = _display_url(brief.repo_url or brief.demo_url)
    slides.append({
        "kind": "cta", "heading": "Try it" if link else brief.title,
        "body": [link] if link else ["Follow for the next build"],
        "narration": ("The code is on GitHub. Link in the description."
                      if brief.repo_url else "Follow along for the next build."),
    })
    return slides


def render_slide(slide: dict, index: int, total: int, title: str, out_path: Path) -> Path:
    W, H = SHORT_SIZE
    pad = 90
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 12), fill=ACCENT)
    # progress dots
    for i in range(total):
        cx = W // 2 + (i - (total - 1) / 2) * 44
        d.ellipse((cx - 9, 70, cx + 9, 88), fill=ACCENT if i == index else BORDER)

    kind = slide["kind"]
    if kind == "hook":
        d.text((pad, 520), "NEW BUILD", font=font("bold", 40), fill=ACCENT)
        y = _text_block(d, (pad, 590), slide["heading"], font("bold", 104), TEXT, W - 2 * pad, 3, 1.12)
        _text_block(d, (pad, y + 50), slide["body"][0], font("regular", 50), MUTED, W - 2 * pad, 6, 1.35)
    elif kind == "features":
        d.text((pad, 360), slide["heading"].upper(), font=font("bold", 44), fill=ACCENT)
        y = 460
        for n, feat in enumerate(slide["body"], 1):
            box_h = 230
            d.rounded_rectangle((pad, y, W - pad, y + box_h), radius=28, fill=PANEL, outline=BORDER, width=2)
            d.text((pad + 40, y + 34), f"{n:02d}", font=font("bold", 44), fill=ACCENT)
            _text_block(d, (pad + 150, y + 36), feat, font("bold", 50), TEXT, W - 2 * pad - 190, 3, 1.2)
            y += box_h + 36
    elif kind == "metrics":
        d.text((pad, 420), slide["heading"].upper(), font=font("bold", 44), fill=ACCENT)
        y = 520
        for line in slide["body"]:
            label, _, value = line.partition(": ")
            d.rounded_rectangle((pad, y, W - pad, y + 290), radius=28, fill=PANEL, outline=OK, width=3)
            _text_block(d, (pad + 50, y + 40), label, font("regular", 44), MUTED, W - 2 * pad - 100, 2)
            _text_block(d, (pad + 50, y + 150), value, font("bold", 84), TEXT, W - 2 * pad - 100, 1)
            y += 330
    else:  # cta
        d.text((pad, 700), slide["heading"].upper(), font=font("bold", 48), fill=ACCENT)
        body = slide["body"][0]
        _text_block(d, (pad, 790), body, _fit_font(d, body, "mono", 56, 30, W - 2 * pad),
                    TEXT, W - 2 * pad, 3, 1.3)
        _text_block(d, (pad, 1100), title, font("bold", 60), MUTED, W - 2 * pad, 2, 1.2)

    _center_band(img, 110, H - 80)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path


# --------------------------------------------------------------------------- TTS


class TTSEngine(Protocol):
    def synthesize(self, text: str, out_path: Path) -> bool:
        """Write speech audio to ``out_path``; return False (never raise) on failure."""


class EdgeTTS:
    def __init__(self, voice: str | None = None, timeout: float = 20.0) -> None:
        self.voice = voice or os.environ.get("SHIPCAST_TTS_VOICE", DEFAULT_VOICE)
        self.timeout = timeout

    def synthesize(self, text: str, out_path: Path) -> bool:
        try:
            import edge_tts  # noqa: PLC0415

            async def run() -> None:
                await asyncio.wait_for(edge_tts.Communicate(text, self.voice).save(str(out_path)),
                                       self.timeout)

            asyncio.run(run())
            return out_path.exists() and out_path.stat().st_size > 0
        except Exception:  # offline, blocked, SDK missing, running loop...
            return False


class SilentTTS:
    def synthesize(self, text: str, out_path: Path) -> bool:
        return False


# --------------------------------------------------------------------------- ffmpeg


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg  # noqa: PLC0415

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil

        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg not found: run `uv add imageio-ffmpeg`") from None
        return exe


def audio_duration(path: Path) -> float | None:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, check=False)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        return None
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


def _estimate_seconds(text: str) -> float:
    return len(text.split()) / 2.6 + 0.8  # ~155 wpm plus a beat


def plan_durations(narration_secs: list[float], min_slide: float, max_total: float) -> list[float]:
    durs = [max(min_slide, s + 0.5) for s in narration_secs]
    total = sum(durs)
    if total > max_total:
        durs = [d * max_total / total for d in durs]
    return [round(d, 2) for d in durs]


def encode_short(slides: list[Path], audio: list[Path | None], durations: list[float],
                 out_path: Path) -> Path:
    """Concatenate still slides (+ per-slide audio or silence) into H.264/AAC MP4."""
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error"]
    for png, dur in zip(slides, durations):
        cmd += ["-loop", "1", "-framerate", "30", "-t", f"{dur}", "-i", str(png)]
    for clip, dur in zip(audio, durations):
        if clip is not None:
            cmd += ["-i", str(clip)]
        else:
            cmd += ["-f", "lavfi", "-t", f"{dur}", "-i", "anullsrc=r=44100:cl=stereo"]
    n = len(slides)
    parts, chain = [], ""
    for i, dur in enumerate(durations):
        fade_out = max(dur - 0.3, 0)
        parts.append(
            f"[{i}:v]scale={SHORT_SIZE[0]}:{SHORT_SIZE[1]},setsar=1,format=yuv420p,"
            f"fade=t=in:st=0:d=0.3,fade=t=out:st={fade_out}:d=0.3[v{i}]"
        )
        parts.append(
            f"[{n + i}:a]aresample=44100,aformat=channel_layouts=stereo,apad,"
            f"atrim=0:{dur},asetpts=PTS-STARTPTS[a{i}]"
        )
        chain += f"[v{i}][a{i}]"
    parts.append(f"{chain}concat=n={n}:v=1:a=1[v][a]")
    cmd += [
        "-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        "-movflags", "+faststart", str(out_path),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-500:]}")
    return out_path


def render_short(
    brief: ProjectBrief,
    out_path: Path,
    tts: TTSEngine | None = None,
    min_slide_seconds: float = 4.0,
    max_seconds: float = MAX_SHORT_SECONDS,
) -> tuple[Path, float, bool]:
    """Render the vertical Short. Returns (path, duration, has_voiceover)."""
    tts = tts or EdgeTTS()
    slides = build_slides(brief)
    with tempfile.TemporaryDirectory(prefix="c2c_short_") as tmp:
        tmpdir = Path(tmp)
        pngs = [render_slide(s, i, len(slides), brief.title, tmpdir / f"slide_{i}.png")
                for i, s in enumerate(slides)]
        clips: list[Path | None] = []
        secs: list[float] = []
        for i, s in enumerate(slides):
            clip = tmpdir / f"voice_{i}.mp3"
            if tts.synthesize(s["narration"], clip):
                clips.append(clip)
                secs.append(audio_duration(clip) or _estimate_seconds(s["narration"]))
            else:
                clips.append(None)
                secs.append(_estimate_seconds(s["narration"]))
        durations = plan_durations(secs, min_slide_seconds, max_seconds)
        encode_short(pngs, clips, durations, out_path)
    return out_path, round(sum(durations), 2), any(c is not None for c in clips)


# --------------------------------------------------------------------------- entry points


def generate_campaign_media(
    brief: ProjectBrief,
    campaign_id: str,
    enable_tts: bool = True,
    *,
    db_path: str | os.PathLike[str] | None = None,
    staging_dir: str | os.PathLike[str] | None = None,
    tts: TTSEngine | None = None,
    min_slide_seconds: float = 4.0,
    max_seconds: float = MAX_SHORT_SECONDS,
    on_note: Callable[[str], None] | None = None,
) -> dict[str, MediaItem]:
    """Render the promo card and the narrated Short, register both in SQLite.

    Returns ``{"card": MediaItem, "short": MediaItem}``. If video encoding fails (e.g. no
    ffmpeg), only the card is returned and ``on_note`` receives the reason.
    """
    stage = Path(staging_dir or os.environ.get("SHIPCAST_STAGING_DIR") or DEFAULT_STAGING_DIR)
    safe = re.sub(r"[^\w-]", "_", campaign_id)
    db.init_db(db_path)
    media: dict[str, MediaItem] = {}

    card_path = render_card(brief, stage / f"{safe}_card.jpg")
    media["card"] = db.save_media(MediaItem(
        media_id=f"{campaign_id}_card", local_path=str(card_path), media_type="image",
        width=CARD_SIZE[0], height=CARD_SIZE[1], format="JPEG"), db_path)

    engine: TTSEngine = (tts or EdgeTTS()) if enable_tts else SilentTTS()
    try:
        short_path, duration, voiced = render_short(
            brief, stage / f"{safe}_short.mp4", engine, min_slide_seconds,
            min(max_seconds, MAX_SHORT_SECONDS))
    except Exception as exc:  # keep the card even if video rendering fails
        if on_note:
            on_note(f"short_video_failed: {exc}")
        return media
    if on_note:
        on_note("voiceover: edge-tts" if voiced else "voiceover: silent fallback")
    media["short"] = db.save_media(MediaItem(
        media_id=f"{campaign_id}_short", local_path=str(short_path), media_type="video",
        width=SHORT_SIZE[0], height=SHORT_SIZE[1], duration_sec=duration, format="mp4"), db_path)
    return media


def media_for_platform(platform: Platform, media: dict[str, MediaItem]) -> MediaItem | None:
    if platform in SHORT_PLATFORMS and "short" in media:
        return media["short"]
    if platform in CARD_PLATFORMS and "card" in media:
        return media["card"]
    if platform is Platform.INSTAGRAM and "card" in media:  # no video -> feed image
        return media["card"]
    return None


def link_generated_media(
    drafts: list[PlatformPostDraft], media: dict[str, MediaItem], *, overwrite: bool = False
) -> list[PlatformPostDraft]:
    """Return drafts with generated media attached, keeping user media unless ``overwrite``."""
    out = []
    for d in drafts:
        m = media_for_platform(d.platform, media)
        if m is not None and (d.media_id is None or overwrite) and d.status not in ("publishing", "published"):
            d = d.model_copy(update={"media_id": m.media_id})
        out.append(d)
    return out
