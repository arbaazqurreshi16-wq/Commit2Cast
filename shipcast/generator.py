"""Grounded multi-platform draft + visual-prompt generation.

Design
------
1. A deterministic template generator builds every draft from ``ProjectBrief`` fields only.
2. If ``use_llm=True`` and an LLM backend is available (``ANTHROPIC_API_KEY`` + ``anthropic`` SDK,
   else ``OPENAI_API_KEY`` + ``openai`` SDK), one JSON call rewrites the drafts. Every LLM draft
   then passes a grounding guard; any draft that fails (invented number, URL or claim such as
   "stars"/"downloads"), breaks the X limit, or is malformed is replaced by the template draft.
   Any LLM/SDK error falls back to templates for the whole package. Generation never raises
   because of a missing key or SDK.
3. Each draft runs through ``prepare_and_validate_media`` and the results land in
   ``draft.warnings`` (blocking problems are prefixed ``error:``).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from shipcast.media_prep import (
    X_MAX_CHARS,
    X_PREMIUM_MAX_CHARS,
    URL_RE,
    prepare_and_validate_media,
    x_weighted_length,
)
from shipcast.models import GeneratedPackage, MediaItem, Platform, PlatformPostDraft, ProjectBrief

SOCIAL = (Platform.X, Platform.LINKEDIN, Platform.YOUTUBE, Platform.INSTAGRAM)
DEV = (Platform.GITHUB, Platform.DEVTO, Platform.HASHNODE, Platform.HUGGINGFACE)
ALL_PLATFORMS = list(Platform)

YT_TITLE_MAX = 100
DEVTO_MAX_TAGS = 4

# Numbers that are formatting conventions, not facts (YouTube's first chapter must be 0:00).
ALLOWED_NUMBERS = {"0", "00", "0:00"}
# Claim words that need support in the brief if they appear in generated text.
CLAIM_WORDS = (
    "stars", "star", "downloads", "users", "customers", "forks", "installs", "sponsors",
    "trending", "award", "funding", "revenue", "%", "percent",
)

_NUM_RE = re.compile(r"\d+(?:[.,:]\d+)*")
# Layout specs in visual prompts (aspect ratios, pixel sizes, seconds) are not factual claims.
_FORMAT_SPEC_RE = re.compile(
    r"\b\d+(?:\.\d+)?:\d+\b|\b\d{2,5}x\d{2,5}\b|\b\d+(?:\.\d+)?\s?(?:s|sec|seconds)\b|\b\d+ to \d+ words\b"
)


# --------------------------------------------------------------------------- grounding


def _corpus(brief: ProjectBrief) -> str:
    parts = [brief.title, brief.summary, *brief.key_features, *brief.tags]
    for k, v in brief.metrics.items():
        parts += [k, v]
    parts += [brief.repo_url or "", brief.demo_url or ""]
    return "\n".join(parts)


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _NUM_RE.findall(text):
        out.add(tok)
        out.update(re.split(r"[.,:]", tok))  # "1,200" also supports "1" & "200" sub-tokens
    return out


def check_grounding(
    text: str, brief: ProjectBrief, *, allow_format_specs: bool = False
) -> list[str]:
    """Return a list of grounding violations in ``text`` (empty means grounded).

    Rules: every URL must be the brief's repo/demo URL (or a sub-path of it); every number
    must occur in the brief; claim words like "stars"/"downloads" must occur in the brief.
    ``allow_format_specs`` ignores layout numbers (``9:16``, ``1280x720``, ``2 s``), for
    visual prompts.
    """
    corpus = _corpus(brief)
    corpus_lower = corpus.lower()
    problems: list[str] = []

    allowed_urls = [u.rstrip("/") for u in (brief.repo_url, brief.demo_url) if u]
    for url in URL_RE.findall(text):
        clean = url.rstrip(".,;:!?)").rstrip("/")
        if not any(clean == a or clean.startswith(a + "/") for a in allowed_urls):
            problems.append(f"URL not in brief: {clean}")
    text_no_urls = URL_RE.sub(" ", text)
    if allow_format_specs:
        text_no_urls = _FORMAT_SPEC_RE.sub(" ", text_no_urls)

    corpus_numbers = _numbers(URL_RE.sub(" ", corpus)) | ALLOWED_NUMBERS
    for tok in _NUM_RE.findall(text_no_urls):
        if tok not in corpus_numbers:
            problems.append(f"number not in brief: {tok}")

    lower = text_no_urls.lower()
    for word in CLAIM_WORDS:
        pattern = re.escape(word) if not word.isalpha() else rf"\b{re.escape(word)}\b"
        if re.search(pattern, lower) and not re.search(pattern, corpus_lower):
            problems.append(f"unsupported claim word: {word}")
    return problems


# --------------------------------------------------------------------------- helpers


def _first_sentence(text: str, max_len: int = 200) -> str:
    text = " ".join(text.split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= max_len else _trim_words(s, max_len)


def _trim_words(s: str, max_len: int) -> str:
    """Trim at a word boundary (never splits a number) and add an ellipsis."""
    if len(s) <= max_len:
        return s
    cut = s[: max(max_len - 1, 1)]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:-") + "…"


def _strip_end_punct(s: str) -> str:
    return s.rstrip(" .!?")


def _hashtag(word: str) -> str | None:
    word = word.strip().lstrip("#")
    if not word:
        return None
    parts = re.split(r"[^0-9A-Za-z]+", word)
    tag = "".join(p[:1].upper() + p[1:] for p in parts if p)
    return f"#{tag}" if tag else None


def _hashtags(brief: ProjectBrief, limit: int, lowercase: bool = False) -> list[str]:
    source: Iterable[str] = brief.tags or re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", brief.title)
    seen: list[str] = []
    for raw in source:
        tag = _hashtag(raw)
        if tag and tag.lower() not in {s.lower() for s in seen}:
            seen.append(tag.lower() if lowercase else tag)
        if len(seen) >= limit:
            break
    return seen


def _metric_lines(brief: ProjectBrief, bullet: str = "- ") -> list[str]:
    return [f"{bullet}{k}: {v}" for k, v in brief.metrics.items()]


def _feature_lines(brief: ProjectBrief, bullet: str = "- ") -> list[str]:
    return [f"{bullet}{_strip_end_punct(f)}" for f in brief.key_features]


def _link_lines(brief: ProjectBrief, bullet: str = "") -> list[str]:
    out = []
    if brief.repo_url:
        out.append(f"{bullet}Repo: {brief.repo_url}")
    if brief.demo_url:
        out.append(f"{bullet}Demo: {brief.demo_url}")
    return out


def full_post_text(draft: PlatformPostDraft) -> str:
    """Caption plus hashtags as they'd be published (used for length checks)."""
    tags = " ".join(t for t in draft.hashtags if t not in draft.caption)
    return f"{draft.caption}\n\n{tags}".strip() if tags else draft.caption


# --------------------------------------------------------------------------- templates


def _x_template(brief: ProjectBrief, limit: int) -> tuple[None, str, list[str]]:
    hook = f"Shipped {brief.title}: {_first_sentence(brief.summary)}"
    metrics = [f"{k}: {v}" for k, v in brief.metrics.items()]
    features = [f"- {_strip_end_punct(f)}" for f in brief.key_features]
    link = brief.demo_url or brief.repo_url
    hashtags = _hashtags(brief, 3)

    def render(n_metrics: int, n_features: int, tags: list[str], head: str) -> str:
        lines = [head]
        if n_metrics:
            lines.append(" | ".join(metrics[:n_metrics]))
        lines += features[:n_features]
        if link:
            lines.append(link)
        body = "\n".join(lines)
        return f"{body}\n\n{' '.join(tags)}" if tags else body

    # Try richest first, then drop features, metrics, hashtags, and finally shorten the hook.
    for tags in (hashtags, hashtags[:1], []):
        for n_m in range(min(len(metrics), 2), -1, -1):
            for n_f in range(min(len(features), 3), -1, -1):
                text = render(n_m, n_f, tags, hook)
                if x_weighted_length(text) <= limit:
                    caption = text[: -len(" ".join(tags)) - 2] if tags else text
                    return None, caption, tags
    room = limit - (x_weighted_length(link) + 1 if link else 0) - 1
    head = _trim_words(hook, max(room, 2))
    return None, render(0, 0, [], head), []


def _linkedin_template(brief: ProjectBrief) -> tuple[str, str, list[str]]:
    lines = [f"I just shipped {brief.title}.", "", brief.summary.strip()]
    if brief.key_features:
        lines += ["", "What I built:", *_feature_lines(brief, "• ")]
    if brief.metrics:
        lines += ["", "Results so far:", *_metric_lines(brief, "• ")]
    lines += [
        "",
        "Takeaway: shipping a small, well-scoped version first made each of these pieces "
        "easier to test and explain.",
    ]
    links = _link_lines(brief)
    if links:
        lines += ["", *links]
    lines += ["", "Feedback and questions welcome."]
    return brief.title, "\n".join(lines), _hashtags(brief, 5)


def _youtube_template(brief: ProjectBrief, is_short: bool) -> tuple[str, str, list[str]]:
    suffix = " #Shorts" if is_short else ""
    title = f"{brief.title}: {_strip_end_punct(_first_sentence(brief.summary, 90))}"
    if len(title) + len(suffix) > YT_TITLE_MAX:
        title = _trim_words(brief.title, YT_TITLE_MAX - len(suffix))
    title += suffix
    lines = [brief.summary.strip()]
    if brief.key_features:
        lines += ["", "What's inside:", *_feature_lines(brief)]
    if brief.metrics:
        lines += ["", "Results:", *_metric_lines(brief)]
    links = _link_lines(brief, "🔗 ")
    if links:
        lines += ["", *links]
    if not is_short and brief.key_features:
        lines += ["", "Chapters:", "0:00 Intro"]
        lines += [f"(add timestamp) {_strip_end_punct(f)}" for f in brief.key_features]
    return title, "\n".join(lines), _hashtags(brief, 3)


def _instagram_template(brief: ProjectBrief, is_reel: bool) -> tuple[None, str, list[str]]:
    lead = "New build, watch it run 👇" if is_reel else "New build 👇"
    lines = [f"{lead} {brief.title}", "", _first_sentence(brief.summary, 300)]
    if brief.key_features:
        lines += ["", *_feature_lines(brief, "✨ ")]
    if brief.metrics:
        lines += ["", *_metric_lines(brief, "📈 ")]
    if brief.repo_url or brief.demo_url:
        lines += ["", "Code and demo: link in bio."]
    return None, "\n".join(lines), _hashtags(brief, 15)


def _markdown_template(brief: ProjectBrief, platform: Platform) -> tuple[str, str, list[str]]:
    body: list[str] = []
    if platform is Platform.HUGGINGFACE:
        body += ["---"]
        tags = [t.lower().replace(" ", "-") for t in brief.tags]
        if tags:
            body += ["tags:", *[f"- {t}" for t in tags]]
        body += ["---", ""]
    body += [f"# {brief.title}", "", brief.summary.strip()]

    feature_heading = {
        Platform.GITHUB: "## Highlights",
        Platform.DEVTO: "## What it does",
        Platform.HASHNODE: "## What it does",
        Platform.HUGGINGFACE: "## Features",
    }[platform]
    if brief.key_features:
        body += ["", feature_heading, *_feature_lines(brief)]
    if brief.metrics:
        body += ["", "## Results", "", "| Metric | Value |", "| --- | --- |"]
        body += [f"| {k} | {v} |" for k, v in brief.metrics.items()]
    links = _link_lines(brief, "- ")
    if links:
        body += ["", "## Links", *links]
    if platform in (Platform.DEVTO, Platform.HASHNODE) and brief.repo_url:
        body += ["", "Feedback, issues and PRs are welcome on the repo."]

    if platform is Platform.DEVTO:
        tags = [t.lstrip("#") for t in _hashtags(brief, DEVTO_MAX_TAGS, lowercase=True)]
    elif platform is Platform.HUGGINGFACE:
        tags = []
    else:
        tags = [t.lstrip("#").lower() for t in _hashtags(brief, 5)]
    return brief.title, "\n".join(body) + "\n", tags


# --------------------------------------------------------------------------- visual prompts


def build_visual_prompts(
    brief: ProjectBrief, platforms: list[Platform], media_for: dict[Platform, MediaItem | None]
) -> dict[str, str]:
    feats = "; ".join(_strip_end_punct(f) for f in brief.key_features[:4]) or brief.summary
    metric = next(iter(brief.metrics.items()), None)
    metric_txt = f"'{metric[0]}: {metric[1]}'" if metric else "no numbers"
    base = (
        "Clean, modern developer-tool aesthetic, dark background, one accent colour, "
        "legible sans-serif type. Show only facts listed here; do not add logos, numbers, "
        "or UI that isn't described."
    )
    prompts: dict[str, str] = {}
    for p in platforms:
        m = media_for.get(p)
        if p is Platform.X:
            prompts[p.value] = (
                f"16:9 social card for '{brief.title}': left, the title in large type; right, "
                f"a minimal architecture diagram of: {feats}. Optional overlay: {metric_txt}. {base}"
            )
        elif p is Platform.LINKEDIN:
            prompts[p.value] = (
                f"1.91:1 (or 1:1) engineering diagram for '{brief.title}': boxes-and-arrows flow "
                f"of {feats}, with a small results callout ({metric_txt}). {base}"
            )
        elif p is Platform.YOUTUBE:
            vertical = bool(m and m.width and m.height and m.height > m.width)
            shape = "9:16 Short cover" if vertical else "1280x720 thumbnail"
            prompts[p.value] = (
                f"{shape} for '{brief.title}': a cropped screenshot of the real UI/terminal "
                f"demo, 3 to 5 words of bold text naming the outcome, high contrast. "
                f"Highlight: {metric_txt}. {base}"
            )
        elif p is Platform.INSTAGRAM:
            if m and m.media_type == "video":
                prompts[p.value] = (
                    f"9:16 Reel: open on the demo running (first 2 s), on-screen captions "
                    f"stepping through {feats}; end card with the project title "
                    f"'{brief.title}'. Keep text inside the centre safe zone. {base}"
                )
            else:
                prompts[p.value] = (
                    f"4:5 (1080x1350) feed image for '{brief.title}': clean UI/demo screenshot "
                    f"framed in a device mockup, title on top, callout {metric_txt}. {base}"
                )
        elif p is Platform.GITHUB:
            prompts[p.value] = (
                f"README hero banner 1280x640 for '{brief.title}' plus an architecture diagram "
                f"(Mermaid-friendly) showing: {feats}. {base}"
            )
        elif p in (Platform.DEVTO, Platform.HASHNODE):
            prompts[p.value] = (
                f"1000x420 article cover for '{brief.title}': title text and a simplified "
                f"pipeline diagram of {feats}. {base}"
            )
        elif p is Platform.HUGGINGFACE:
            prompts[p.value] = (
                f"Model/Space card thumbnail for '{brief.title}': diagram of inputs to outputs "
                f"covering {feats}; include {metric_txt} only if shown. {base}"
            )
    return prompts


# --------------------------------------------------------------------------- LLM backends


class LLMBackend(Protocol):
    name: str

    def complete_json(self, system: str, user: str) -> dict: ...


def _parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("LLM response contained no JSON object")
    return json.loads(text[start : end + 1])


class AnthropicBackend:
    def __init__(self, model: str | None = None) -> None:
        import anthropic  # noqa: PLC0415  (optional dependency)

        self.model = model or os.environ.get("SHIPCAST_ANTHROPIC_MODEL", "claude-opus-5-5")
        self.name = f"anthropic:{self.model}"
        self._client = anthropic.Anthropic(timeout=120.0)

    def complete_json(self, system: str, user: str) -> dict:
        resp = self._client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium"},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return _parse_json(text)


class OpenAIBackend:
    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI  # noqa: PLC0415  (optional dependency)

        self.model = model or os.environ.get("SHIPCAST_OPENAI_MODEL", "gpt-4.1-mini")
        self.name = f"openai:{self.model}"
        self._client = OpenAI(timeout=120.0)

    def complete_json(self, system: str, user: str) -> dict:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        return _parse_json(resp.choices[0].message.content or "")


def get_llm_backend() -> LLMBackend | None:
    """Pick a backend from env keys; return None (never raise) if no key or SDK."""
    candidates = (("ANTHROPIC_API_KEY", AnthropicBackend), ("OPENAI_API_KEY", OpenAIBackend))
    for env, cls in candidates:
        if os.environ.get(env):
            try:
                return cls()
            except Exception:  # SDK not installed or client init failed
                continue
    return None


_SYSTEM_PROMPT = """You write launch posts for an AI engineer's projects.
Use ONLY the facts in the PROJECT FACTS JSON. Do not add numbers, metrics, star/download/user
counts, benchmarks, features, company names or URLs that are not in it. Use the repo/demo URLs
exactly as given. Every number you write must appear in the facts. If a section would need a
fact that isn't there, leave that section out.

Platform style:
- x: punchy technical post; whole post including hashtags must fit {x_limit} characters,
  where any URL counts as 23. Plain text, no markdown.
- linkedin: clear engineering build story (problem, what was built, results, one takeaway),
  repo/demo link, under 1,300 characters.
- youtube: "title" under 100 characters; "caption" is the description with summary, feature
  list, links. Concise hashtags.
- instagram: engaging caption for a Feed post or Reel, line breaks, emojis allowed,
  no clickable links (say "link in bio"), up to 15 hashtags.
- github: README/release-notes Markdown with highlights and links.
- devto / hashnode: Markdown article starting with "# <title>", sections for what it does,
  how it works, results, links. At most 4 tags for devto.
- huggingface: model/project card Markdown starting with YAML front matter (---).

Reply with one JSON object only:
{{"drafts": {{"<platform>": {{"title": str|null, "caption": str, "hashtags": [str]}}}},
  "visual_prompts": {{"<platform>": str}}}}
"""


def _llm_drafts(
    backend: LLMBackend, brief: ProjectBrief, platforms: list[Platform], is_x_premium: bool
) -> tuple[dict, dict]:
    x_limit = X_PREMIUM_MAX_CHARS if is_x_premium else X_MAX_CHARS
    system = _SYSTEM_PROMPT.format(x_limit=x_limit)
    user = (
        "PROJECT FACTS:\n"
        + json.dumps(brief.model_dump(), indent=2, ensure_ascii=False)
        + "\n\nPlatforms: "
        + ", ".join(p.value for p in platforms)
    )
    data = backend.complete_json(system, user)
    drafts = data.get("drafts") or {}
    prompts = data.get("visual_prompts") or {}
    if not isinstance(drafts, dict) or not isinstance(prompts, dict):
        raise ValueError("unexpected LLM JSON shape")
    return drafts, prompts


# --------------------------------------------------------------------------- media matching


def _pick_media(platform: Platform, items: list[MediaItem]) -> MediaItem | None:
    def is_vertical(m: MediaItem) -> bool:
        return bool(m.width and m.height and m.height > m.width)

    videos = [m for m in items if m.media_type == "video"]
    images = [m for m in items if m.media_type == "image"]
    markdown = [m for m in items if m.media_type == "markdown"]
    if platform is Platform.YOUTUBE:
        return videos[0] if videos else None
    if platform is Platform.INSTAGRAM:
        vertical = [v for v in videos if is_vertical(v)]
        return (vertical or images or videos or [None])[0]
    if platform in (Platform.X, Platform.LINKEDIN):
        return (images or videos or [None])[0]
    # Dev platforms: only Markdown attachments (images need a public URL to embed).
    return (markdown or [None])[0]


# --------------------------------------------------------------------------- entry point


def generate_campaign_drafts(
    brief: ProjectBrief,
    campaign_id: str,
    platforms: list[Platform] | None = None,
    media_items: list[MediaItem] | None = None,
    use_llm: bool = True,
    is_x_premium: bool = False,
    *,
    llm_backend: LLMBackend | None = None,
    staging_dir: str | os.PathLike[str] | None = None,
) -> GeneratedPackage:
    """Generate grounded, validated drafts for each platform.

    ``llm_backend`` overrides auto-detection (useful for tests). Draft IDs are deterministic
    (``<campaign_id>_<platform>``) so regenerating and saving is idempotent.
    """
    targets = [Platform(p) for p in (platforms or ALL_PLATFORMS)]
    targets = list(dict.fromkeys(targets))
    media_items = media_items or []
    media_for = {p: _pick_media(p, media_items) for p in targets}
    x_limit = X_PREMIUM_MAX_CHARS if is_x_premium else X_MAX_CHARS

    # 1) deterministic templates (always built; they are the fallback)
    templates: dict[Platform, tuple[str | None, str, list[str]]] = {}
    for p in targets:
        m = media_for[p]
        is_vertical_video = bool(
            m and m.media_type == "video" and m.width and m.height and m.height > m.width
        )
        if p is Platform.X:
            templates[p] = _x_template(brief, x_limit)
        elif p is Platform.LINKEDIN:
            templates[p] = _linkedin_template(brief)
        elif p is Platform.YOUTUBE:
            is_short = is_vertical_video and (m.duration_sec or 0) <= 60 and m.duration_sec
            templates[p] = _youtube_template(brief, bool(is_short))
        elif p is Platform.INSTAGRAM:
            templates[p] = _instagram_template(brief, bool(m and m.media_type == "video"))
        else:
            templates[p] = _markdown_template(brief, p)
    visual_prompts = build_visual_prompts(brief, targets, media_for)

    # 2) optional LLM pass with per-draft grounding guard
    backend_name = "template"
    llm_out: dict = {}
    notes: dict[Platform, list[str]] = {p: [] for p in targets}
    if use_llm:
        backend = llm_backend if llm_backend is not None else get_llm_backend()
        if backend is not None:
            try:
                llm_out, llm_prompts = _llm_drafts(backend, brief, targets, is_x_premium)
                backend_name = backend.name
                for key, val in llm_prompts.items():
                    if key in visual_prompts and isinstance(val, str) and val.strip():
                        if not check_grounding(val, brief, allow_format_specs=True):
                            visual_prompts[key] = val.strip()
            except Exception as exc:  # network, auth, refusal, bad JSON...
                llm_out = {}
                for p in targets:
                    notes[p].append(f"llm_unavailable: used template ({type(exc).__name__})")

    drafts: list[PlatformPostDraft] = []
    for p in targets:
        title, caption, hashtags = templates[p]
        source = "template"
        cand = llm_out.get(p.value)
        if isinstance(cand, dict) and isinstance(cand.get("caption"), str) and cand["caption"].strip():
            c_title = cand.get("title") if isinstance(cand.get("title"), str) else None
            c_tags = [str(t) for t in cand.get("hashtags") or [] if str(t).strip()]
            c_caption = cand["caption"].strip()
            combined = "\n".join([c_title or "", c_caption, " ".join(c_tags)])
            problems = check_grounding(combined, brief)
            if p is Platform.X:
                probe = PlatformPostDraft(campaign_id=campaign_id, platform=p,
                                          caption=c_caption, hashtags=c_tags)
                if x_weighted_length(full_post_text(probe)) > x_limit:
                    problems.append(f"over the {x_limit}-char X limit")
            if problems:
                notes[p].append("llm_draft_rejected: " + "; ".join(problems[:5]) + " (used template)")
            else:
                title = c_title if p not in (Platform.X, Platform.INSTAGRAM) else None
                if p in DEV or p in (Platform.LINKEDIN, Platform.YOUTUBE):
                    title = title or templates[p][0]
                caption, hashtags, source = c_caption, c_tags, backend_name
        elif llm_out:
            notes[p].append("llm_missing_platform: used template")

        m = media_for[p]
        draft = PlatformPostDraft(
            draft_id=f"{campaign_id}_{p.value}",
            campaign_id=campaign_id,
            platform=p,
            title=title,
            caption=caption,
            hashtags=hashtags,
            media_id=m.media_id if m else None,
            warnings=[f"generated_by: {source}", *notes[p]],
        )
        _attach_validation(draft, m, is_x_premium, staging_dir)
        drafts.append(draft)

    return GeneratedPackage(
        brief=brief, drafts=drafts, visual_prompts=visual_prompts, backend=backend_name
    )


def _attach_validation(
    draft: PlatformPostDraft,
    media: MediaItem | None,
    is_x_premium: bool,
    staging_dir: str | os.PathLike[str] | None,
) -> None:
    media_path = media.local_path if media else None
    if media_path and not Path(media_path).is_file():
        draft.warnings.append(f"error: media file not found: {media_path}")
        media_path = None
    result = prepare_and_validate_media(
        media_path, draft.platform, full_post_text(draft), is_x_premium, staging_dir=staging_dir
    )
    for w in result.warnings:
        if w not in draft.warnings:
            draft.warnings.append(w)
    for e in result.errors:
        draft.warnings.append(f"error: {e}")
    if result.staged_path:
        draft.warnings.append(f"staged_media: {result.staged_path}")


_PROVENANCE_PREFIXES = ("generated_by:", "llm_")


def revalidate_draft(
    draft: PlatformPostDraft,
    media: MediaItem | None = None,
    is_x_premium: bool = False,
    staging_dir: str | os.PathLike[str] | None = None,
) -> PlatformPostDraft:
    """Recompute validation warnings after an edit, keeping generation provenance notes."""
    kept = [w for w in draft.warnings if w.startswith(_PROVENANCE_PREFIXES)]
    fresh = draft.model_copy(update={"warnings": kept})
    _attach_validation(fresh, media, is_x_premium, staging_dir)
    return fresh


def blocking_errors(draft: PlatformPostDraft) -> list[str]:
    return [w[len("error: "):] for w in draft.warnings if w.startswith("error:")]
