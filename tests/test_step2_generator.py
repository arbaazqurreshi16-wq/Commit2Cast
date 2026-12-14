"""Step 2 tests: grounded multi-platform generation with offline fallback."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from PIL import Image

from shipcast import db, generator
from shipcast.generator import check_grounding, full_post_text, generate_campaign_drafts
from shipcast.media_prep import x_weighted_length
from shipcast.models import Campaign, GeneratedPackage, MediaItem, Platform, ProjectBrief

URL_RE = re.compile(r"https?://\S+")
NUM_RE = re.compile(r"\d+(?:[.,:]\d+)*")


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Tests must never hit a real LLM, even on a dev machine with keys exported."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture()
def brief() -> ProjectBrief:
    return ProjectBrief(
        title="rag-indexer v0.2",
        summary="An incremental document indexer for RAG pipelines that only re-embeds changed chunks.",
        key_features=[
            "Content-hash chunk diffing",
            "Pluggable embedding backends",
            "SQLite job queue with retries",
        ],
        metrics={"Re-index time on 10k docs": "42s → 7s", "Embedding API calls saved": "83%"},
        repo_url="https://github.com/example/rag-indexer",
        demo_url="https://example.github.io/rag-indexer/demo",
        tags=["RAG", "LLM", "Python", "vector search"],
    )


@pytest.fixture()
def staging(tmp_path: Path) -> Path:
    return tmp_path / "media_staging"


def _gen(brief, **kw) -> GeneratedPackage:
    kw.setdefault("staging_dir", None)
    return generate_campaign_drafts(brief, "camp_1", **kw)


def _all_text(draft) -> str:
    return "\n".join([draft.title or "", full_post_text(draft)])


def _corpus_numbers(brief: ProjectBrief) -> set[str]:
    corpus = generator._corpus(brief)
    return generator._numbers(URL_RE.sub(" ", corpus)) | generator.ALLOWED_NUMBERS


# --------------------------------------------------------------------------- coverage


def test_generates_all_eight_platforms(brief, staging):
    pkg = _gen(brief, use_llm=False, staging_dir=staging)
    assert [d.platform for d in pkg.drafts] == list(Platform)
    assert set(pkg.visual_prompts) == {p.value for p in Platform}
    for d in pkg.drafts:
        assert d.campaign_id == "camp_1"
        assert d.draft_id == f"camp_1_{d.platform.value}"
        assert d.status == "pending_approval"
        assert d.caption.strip()
        assert "generated_by: template" in d.warnings
        assert pkg.visual_prompts[d.platform.value].strip()


def test_platform_subset_and_dedup(brief):
    pkg = _gen(brief, platforms=[Platform.X, "linkedin", Platform.X], use_llm=False)
    assert [d.platform for d in pkg.drafts] == [Platform.X, Platform.LINKEDIN]
    assert set(pkg.visual_prompts) == {"x", "linkedin"}


def test_platform_specific_shapes(brief):
    drafts = {d.platform: d for d in _gen(brief, use_llm=False).drafts}

    li = drafts[Platform.LINKEDIN]
    assert "What I built" in li.caption and "Takeaway" in li.caption
    assert brief.repo_url in li.caption and len(li.caption) <= 3000

    yt = drafts[Platform.YOUTUBE]
    assert yt.title and len(yt.title) <= 100
    assert "0:00 Intro" in yt.caption and brief.demo_url in yt.caption
    assert 1 <= len(yt.hashtags) <= 3

    ig = drafts[Platform.INSTAGRAM]
    assert "link in bio" in ig.caption and "http" not in ig.caption
    assert ig.hashtags and len(ig.hashtags) <= 30

    gh = drafts[Platform.GITHUB]
    assert gh.caption.startswith("# rag-indexer v0.2") and "## Highlights" in gh.caption
    assert "| Metric | Value |" in gh.caption

    devto = drafts[Platform.DEVTO]
    assert devto.title == brief.title and len(devto.hashtags) <= 4
    assert all(t == t.lower() and t.isalnum() for t in devto.hashtags)

    hf = drafts[Platform.HUGGINGFACE]
    assert hf.caption.startswith("---\ntags:")
    assert not any("front matter" in w for w in hf.warnings)


# --------------------------------------------------------------------------- grounding


def test_template_drafts_are_grounded(brief):
    pkg = _gen(brief, use_llm=False)
    allowed_numbers = _corpus_numbers(brief)
    allowed_urls = {brief.repo_url, brief.demo_url}
    for d in pkg.drafts:
        text = _all_text(d)
        assert check_grounding(text, brief) == [], (d.platform, check_grounding(text, brief))
        for url in URL_RE.findall(text):
            assert url.rstrip(".,)") in allowed_urls
        for num in NUM_RE.findall(URL_RE.sub(" ", text)):
            assert num in allowed_numbers, (d.platform, num)
        assert not re.search(r"\bstars?\b|\bdownloads\b|\busers\b", text, re.I)
    for prompt in pkg.visual_prompts.values():
        assert check_grounding(prompt, brief, allow_format_specs=True) == [], prompt


def test_every_metric_and_feature_comes_from_brief(brief):
    li = next(d for d in _gen(brief, use_llm=False).drafts if d.platform is Platform.LINKEDIN)
    for k, v in brief.metrics.items():
        assert f"{k}: {v}" in li.caption
    for f in brief.key_features:
        assert f in li.caption


def test_brief_without_metrics_produces_no_numbers():
    b = ProjectBrief(title="tiny-agent", summary="A minimal tool-calling agent.",
                     key_features=["Typed tools"], repo_url="https://github.com/example/tiny-agent")
    for d in _gen(b, use_llm=False).drafts:
        assert NUM_RE.findall(URL_RE.sub(" ", _all_text(d))) in ([], ["0:00"]), d.platform
        assert check_grounding(_all_text(d), b) == []


def test_check_grounding_flags_fabrications(brief):
    assert check_grounding("Re-index went 42s → 7s, saving 83%", brief) == []
    problems = check_grounding("Already 1,500 GitHub stars! https://evil.example.com", brief)
    assert any("1,500" in p for p in problems)
    assert any("stars" in p for p in problems)
    assert any("evil.example.com" in p for p in problems)
    assert check_grounding(f"{brief.repo_url}/tree/main", brief) == []


# --------------------------------------------------------------------------- X limits


def test_x_fits_280_with_long_brief():
    b = ProjectBrief(
        title="a-really-long-project-name-for-testing",
        summary="This summary sentence is deliberately very long " * 8 + ".",
        key_features=[f"Feature number {i} with a long description of what it does" for i in range(6)],
        metrics={f"metric {i}": f"{i * 11} units" for i in range(5)},
        repo_url="https://github.com/example/" + "x" * 150,
        tags=["one", "two", "three", "four"],
    )
    x = next(d for d in _gen(b, use_llm=False).drafts if d.platform is Platform.X)
    assert x_weighted_length(full_post_text(x)) <= 280
    assert b.repo_url in x.caption  # link survives trimming (counts as 23)
    assert not any(w.startswith("error:") for w in x.warnings)
    assert check_grounding(full_post_text(x), b) == []


def test_x_default_draft_within_limit_and_premium_allows_more(brief):
    x = next(d for d in _gen(brief, use_llm=False).drafts if d.platform is Platform.X)
    assert x_weighted_length(full_post_text(x)) <= 280

    long_brief = brief.model_copy(update={"key_features": [f"Feature {c} " * 12 for c in "ABCDE"]})
    std = next(d for d in _gen(long_brief, use_llm=False, platforms=[Platform.X]).drafts)
    prem = next(d for d in _gen(long_brief, use_llm=False, platforms=[Platform.X],
                                is_x_premium=True).drafts)
    assert x_weighted_length(full_post_text(std)) <= 280
    assert x_weighted_length(full_post_text(prem)) > 280
    assert not any(w.startswith("error:") for w in prem.warnings)


# --------------------------------------------------------------------------- offline fallback


def test_offline_fallback_without_keys(brief):
    pkg = _gen(brief, use_llm=True)  # no keys set by fixture
    assert pkg.backend == "template"
    assert generator.get_llm_backend() is None


def test_fallback_when_sdk_missing(brief, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import -> ImportError
    monkeypatch.setitem(sys.modules, "openai", None)
    assert generator.get_llm_backend() is None
    pkg = _gen(brief, use_llm=True)
    assert pkg.backend == "template" and len(pkg.drafts) == len(Platform)


def test_offline_generation_is_deterministic(brief):
    a = _gen(brief, use_llm=False)
    b = _gen(brief, use_llm=False)
    assert a.model_dump() == b.model_dump()


def test_use_llm_false_never_calls_backend(brief):
    class Boom:
        name = "boom"

        def complete_json(self, system, user):
            raise AssertionError("should not be called")

    assert _gen(brief, use_llm=False, llm_backend=Boom()).backend == "template"


class FakeLLM:
    name = "fake:test"

    def __init__(self, payload=None, exc: Exception | None = None):
        self.payload, self.exc, self.calls = payload, exc, []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.payload


def test_llm_error_falls_back_cleanly(brief):
    pkg = _gen(brief, llm_backend=FakeLLM(exc=TimeoutError("network down")))
    assert pkg.backend == "template"
    assert all(any("llm_unavailable" in w for w in d.warnings) for d in pkg.drafts)


def test_grounded_llm_draft_is_used_and_prompt_contains_facts(brief):
    llm = FakeLLM({
        "drafts": {
            "x": {"title": None, "caption": f"rag-indexer v0.2: re-index 42s → 7s. {brief.repo_url}",
                  "hashtags": ["#RAG"]},
            "linkedin": {"title": "Shipping rag-indexer v0.2",
                         "caption": "Only changed chunks get re-embedded, so 83% fewer embedding calls.",
                         "hashtags": ["#RAG"]},
        },
        "visual_prompts": {"x": "Diagram of chunk diffing"},
    })
    pkg = _gen(brief, platforms=[Platform.X, Platform.LINKEDIN], llm_backend=llm)
    assert pkg.backend == "fake:test"
    x, li = pkg.drafts
    assert x.caption.startswith("rag-indexer v0.2: re-index") and "generated_by: fake:test" in x.warnings
    assert li.title == "Shipping rag-indexer v0.2"
    assert pkg.visual_prompts["x"] == "Diagram of chunk diffing"
    system, user = llm.calls[0]
    assert "ONLY the facts" in system and "280" in system
    assert brief.repo_url in user and "83%" in user


def test_fabricating_llm_draft_is_rejected(brief):
    llm = FakeLLM({
        "drafts": {
            "x": {"caption": "rag-indexer hit 2,000 stars this week! https://bit.ly/abc",
                  "hashtags": []},
            "linkedin": {"title": "v0.2", "caption": "Used by 500 users and 3x faster.",
                         "hashtags": []},
            "github": {"title": "x", "caption": "# rag-indexer v0.2\n\nGrounded text.", "hashtags": []},
        },
        "visual_prompts": {"x": "16:9 card showing a 10,000 stars badge"},
    })
    pkg = _gen(brief, platforms=[Platform.X, Platform.LINKEDIN, Platform.GITHUB], llm_backend=llm)
    x, li, gh = pkg.drafts
    for d in (x, li):
        assert any(w.startswith("llm_draft_rejected") for w in d.warnings)
        assert "generated_by: template" in d.warnings
        assert check_grounding(_all_text(d), brief) == []
    assert "stars" not in x.caption and "500" not in li.caption
    assert "generated_by: fake:test" in gh.warnings
    assert "10,000" not in pkg.visual_prompts["x"]


def test_llm_x_draft_over_limit_is_rejected(brief):
    llm = FakeLLM({"drafts": {"x": {"caption": "rag-indexer v0.2 " * 30, "hashtags": []}}})
    x = _gen(brief, platforms=[Platform.X], llm_backend=llm).drafts[0]
    assert any("X limit" in w for w in x.warnings)
    assert x_weighted_length(full_post_text(x)) <= 280


# --------------------------------------------------------------------------- media checks


def test_media_validation_warnings_attached(brief, tmp_path, staging, monkeypatch):
    png = tmp_path / "shot.png"
    Image.new("RGB", (1080, 1350), (10, 20, 30)).save(png)
    wide = tmp_path / "wide.png"
    Image.new("RGB", (3000, 1000), (10, 20, 30)).save(wide)

    img = MediaItem(media_id="m_img", local_path=str(png), media_type="image",
                    width=1080, height=1350, format="PNG")
    pkg = _gen(brief, media_items=[img], staging_dir=staging, use_llm=False)
    d = {x.platform: x for x in pkg.drafts}
    ig = d[Platform.INSTAGRAM]
    assert ig.media_id == "m_img"
    assert any(w.startswith("staged_media:") for w in ig.warnings)
    assert any("public_url" in w for w in ig.warnings)
    assert list(staging.glob("*.jpg"))
    # YouTube got no video -> blocking error recorded, not raised
    assert any(w.startswith("error:") and "video" in w for w in d[Platform.YOUTUBE].warnings)

    bad = MediaItem(media_id="m_bad", local_path=str(wide), media_type="image",
                    width=3000, height=1000, format="PNG")
    ig_bad = _gen(brief, platforms=[Platform.INSTAGRAM], media_items=[bad],
                  staging_dir=staging, use_llm=False).drafts[0]
    assert any(w.startswith("error:") and "aspect ratio" in w for w in ig_bad.warnings)


def test_vertical_short_video_gets_shorts_title(brief, tmp_path, monkeypatch):
    from shipcast import media_prep

    vid = tmp_path / "demo.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
    monkeypatch.setattr(media_prep, "probe_video", lambda p: {
        "format": "mp4", "width": 1080, "height": 1920, "duration_sec": 30.0, "probed_with": "t"})
    item = MediaItem(media_id="v1", local_path=str(vid), media_type="video",
                     width=1080, height=1920, duration_sec=30.0, format="mp4")
    pkg = _gen(brief, platforms=[Platform.YOUTUBE, Platform.INSTAGRAM], media_items=[item],
               use_llm=False)
    yt, ig = pkg.drafts
    assert yt.title.endswith("#Shorts") and len(yt.title) <= 100
    assert any("youtube_short" in w for w in yt.warnings)
    assert "Reel" in pkg.visual_prompts["instagram"]
    assert ig.caption.startswith("New build, watch it run")


def test_package_saves_into_db_idempotently(brief, tmp_path):
    path = tmp_path / "s.db"
    db.init_db(path)
    pkg = _gen(brief, use_llm=False)
    camp = Campaign(campaign_id="camp_1", source_topic=brief.title,
                    project_repo_url=brief.repo_url, drafts=pkg.drafts)
    db.save_campaign(camp, path)
    db.save_campaign(camp.model_copy(update={"drafts": _gen(brief, use_llm=False).drafts}), path)
    loaded = db.get_campaign("camp_1", path)
    assert len(loaded.drafts) == len(Platform)
