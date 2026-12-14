"""Step 5 tests: zero-input media generation and account connections / live-mode gating.

Runs offline: TTS is faked or forced to its silent fallback, HTTP is faked, and videos are
capped at a few seconds so the suite stays fast.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from shipcast import db, media_studio
from shipcast.app import create_app
from shipcast.generator import check_grounding
from shipcast.media_studio import (
    EdgeTTS,
    SilentTTS,
    build_slides,
    ffmpeg_exe,
    generate_campaign_media,
    link_generated_media,
    plan_durations,
)
from shipcast.models import Platform, PlatformPostDraft, ProjectBrief
from shipcast.publishers.base import HttpResponse
from shipcast.publishers.registry import build_registry

FAST = {"max_seconds": 4.0, "min_slide_seconds": 0.5}

BRIEF = ProjectBrief(
    title="rag-indexer v0.2",
    summary="An incremental document indexer for RAG pipelines that only re-embeds changed chunks.",
    key_features=["Content-hash chunk diffing", "Pluggable embedding backends",
                  "SQLite job queue with retries"],
    metrics={"Re-index time on 10k docs": "42s → 7s", "Embedding API calls saved": "83%"},
    repo_url="https://github.com/example/rag-indexer",
    tags=["RAG", "Python"],
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*a, **k):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def probe(path: Path) -> dict:
    """Read stream info with the bundled ffmpeg (works without ffprobe)."""
    err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    video = re.search(r"Video: (\w+).*?, (\d{2,5})x(\d{2,5})", err)
    audio = re.search(r"Audio: (\w+)", err)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return {
        "vcodec": video.group(1) if video else None,
        "size": (int(video.group(2)), int(video.group(3))) if video else None,
        "acodec": audio.group(1) if audio else None,
        "duration": int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else None,
    }


class ToneTTS:
    """Fake TTS that writes a real 1-second MP3 tone (exercises the voiced path offline)."""

    def __init__(self):
        self.texts = []

    def synthesize(self, text, out_path):
        self.texts.append(text)
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=1", "-c:a", "libmp3lame", str(out_path)],
                       check=True)
        return True


# --------------------------------------------------------------------------- media studio


def test_generates_card_and_short_offline(tmp_path):
    notes = []
    media = generate_campaign_media(BRIEF, "c1", enable_tts=False, db_path=tmp_path / "s.db",
                                    staging_dir=tmp_path / "media_staging", on_note=notes.append,
                                    **FAST)
    assert set(media) == {"card", "short"}

    card = media["card"]
    assert card.media_id == "c1_card" and card.media_type == "image"
    assert Path(card.local_path).parent == tmp_path / "media_staging"
    with Image.open(card.local_path) as im:
        assert im.format == "JPEG" and im.mode == "RGB" and im.size == (1080, 1350)
    assert Path(card.local_path).stat().st_size < 8 * 1024 * 1024

    short = media["short"]
    assert short.media_id == "c1_short" and short.media_type == "video" and short.format == "mp4"
    info = probe(Path(short.local_path))
    assert info["vcodec"] == "h264" and info["size"] == (1080, 1920)
    assert info["acodec"] == "aac"  # silent track still present
    assert 0 < info["duration"] <= 30
    assert info["duration"] == pytest.approx(short.duration_sec, abs=0.3)
    assert "voiceover: silent fallback" in notes

    # registered in SQLite
    assert db.get_media("c1_card", tmp_path / "s.db").width == 1080
    assert db.get_media("c1_short", tmp_path / "s.db").height == 1920


def test_voiceover_track_is_used_when_tts_works(tmp_path):
    tts, notes = ToneTTS(), []
    media = generate_campaign_media(BRIEF, "c2", db_path=tmp_path / "s.db", staging_dir=tmp_path,
                                    tts=tts, on_note=notes.append, max_seconds=30, min_slide_seconds=0.5)
    assert len(tts.texts) == len(build_slides(BRIEF)) == 4
    assert "voiceover: edge-tts" in notes
    info = probe(Path(media["short"].local_path))
    assert info["acodec"] == "aac" and info["size"] == (1080, 1920)
    # each slide lasts at least its 1s narration + padding
    assert media["short"].duration_sec >= 4 * 1.5 - 0.1


def test_edge_tts_offline_falls_back_silently(tmp_path, monkeypatch):
    import edge_tts

    class Offline:
        def __init__(self, *a, **k):
            pass

        async def save(self, path):
            raise OSError("Cannot connect to host speech.platform.bing.com")

    monkeypatch.setattr(edge_tts, "Communicate", Offline)
    assert EdgeTTS().synthesize("hello", tmp_path / "x.mp3") is False
    notes = []
    media = generate_campaign_media(BRIEF, "c3", enable_tts=True, db_path=tmp_path / "s.db",
                                    staging_dir=tmp_path, on_note=notes.append, **FAST)
    assert "short" in media and "voiceover: silent fallback" in notes


def test_short_is_capped_at_30_seconds():
    durs = plan_durations([20.0, 18.0, 12.0, 9.0], min_slide=4.0, max_total=30.0)
    assert sum(durs) <= 30.0 + 1e-6 and len(durs) == 4
    assert plan_durations([1.0, 1.0], min_slide=4.0, max_total=30.0) == [4.0, 4.0]


def test_slides_and_narration_are_grounded():
    slides = build_slides(BRIEF)
    assert [s["kind"] for s in slides] == ["hook", "features", "metrics", "cta"]
    for s in slides:
        text = " ".join([s["heading"], *s["body"], s["narration"]])
        assert check_grounding(text, BRIEF) == [], (s["kind"], check_grounding(text, BRIEF))
    minimal = ProjectBrief(title="tiny-agent", summary="A minimal agent.")
    assert [s["kind"] for s in build_slides(minimal)] == ["hook", "cta"]


def test_card_without_optional_fields(tmp_path):
    minimal = ProjectBrief(title="x" * 120, summary="word " * 200)
    path = media_studio.render_card(minimal, tmp_path / "card.jpg")
    with Image.open(path) as im:
        assert im.size == (1080, 1350)


def test_video_failure_keeps_card(tmp_path, monkeypatch):
    monkeypatch.setattr(media_studio, "encode_short",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no ffmpeg")))
    notes = []
    media = generate_campaign_media(BRIEF, "c4", enable_tts=False, db_path=tmp_path / "s.db",
                                    staging_dir=tmp_path, on_note=notes.append, **FAST)
    assert set(media) == {"card"} and any("short_video_failed" in n for n in notes)


def test_link_generated_media_respects_user_media(tmp_path):
    media = generate_campaign_media(BRIEF, "c5", enable_tts=False, db_path=tmp_path / "s.db",
                                    staging_dir=tmp_path, **FAST)
    drafts = [PlatformPostDraft(campaign_id="c5", platform=p, caption="x")
              for p in (Platform.YOUTUBE, Platform.INSTAGRAM, Platform.X, Platform.GITHUB)]
    drafts.append(PlatformPostDraft(campaign_id="c5", platform=Platform.LINKEDIN, caption="x",
                                    media_id="user_upload"))
    linked = {d.platform: d.media_id for d in link_generated_media(drafts, media)}
    assert linked == {Platform.YOUTUBE: "c5_short", Platform.INSTAGRAM: "c5_short",
                      Platform.X: "c5_card", Platform.GITHUB: None, Platform.LINKEDIN: "user_upload"}
    over = {d.platform: d.media_id for d in link_generated_media(drafts, media, overwrite=True)}
    assert over[Platform.LINKEDIN] == "c5_card"


# --------------------------------------------------------------------------- API: media


class FakeHttp:
    def __init__(self, routes=None):
        self.routes, self.calls = routes or {}, []

    def request(self, method, url, *, headers=None, params=None, json=None, data=None, timeout=60.0):
        self.calls.append(dict(method=method, url=url, headers=dict(headers or {}),
                               params=dict(params or {}), json=json, data=data))
        for (m, frag), resp in self.routes.items():
            if m == method and frag in url:
                return resp
        raise AssertionError(f"unexpected request {method} {url}")


def resp(status=200, body=None):
    return HttpResponse(status, {}, json.dumps(body).encode() if body is not None else b"")


@pytest.fixture()
def env() -> dict:
    return {}


@pytest.fixture()
def oauth_http() -> FakeHttp:
    return FakeHttp()


@pytest.fixture()
def client(tmp_path, env, oauth_http):
    app = create_app(db_path=tmp_path / "s.db", staging_dir=tmp_path / "media_staging",
                     env=env, env_file=tmp_path / ".env", oauth_http=oauth_http,
                     registry=build_registry(http=FakeHttp(), env=env),
                     media_options={**FAST, "tts": SilentTTS()})
    with TestClient(app) as c:
        yield c


def gen(client, **kw):
    body = {**BRIEF.model_dump(), "use_llm": False, **kw}
    res = client.post("/api/campaigns/generate", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def test_generate_attaches_media_to_drafts(client, tmp_path):
    camp = gen(client)
    cid = camp["campaign_id"]
    by = {d["platform"]: d for d in camp["drafts"]}
    assert by["youtube"]["media_id"] == f"{cid}_short"
    assert by["instagram"]["media_id"] == f"{cid}_short"
    assert by["x"]["media_id"] == f"{cid}_card"
    assert by["linkedin"]["media_id"] == f"{cid}_card"
    for p in ("github", "devto", "hashnode", "huggingface"):
        assert by[p]["media_id"] is None
    # drafts were written for the real media: Shorts title + Reel caption, no missing-video error
    assert by["youtube"]["title"].endswith("#Shorts")
    assert not any(w.startswith("error:") for w in by["youtube"]["warnings"])
    assert by["instagram"]["caption"].startswith("New build, watch it run")
    assert set(camp["media"]) == {f"{cid}_short", f"{cid}_card"}
    assert any("generated: short" in n for n in camp["media_notes"])
    # stored in SQLite too
    stored = {d.platform: d.media_id for d in db.get_campaign(cid, tmp_path / "s.db").drafts}
    assert stored[Platform.INSTAGRAM] == f"{cid}_short"


def test_media_files_are_served_for_previews(client):
    cid = gen(client, platforms=["x", "youtube"])["campaign_id"]
    img = client.get(f"/media/{cid}_card")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    vid = client.get(f"/media/{cid}_short")
    assert vid.status_code == 200 and vid.headers["content-type"] == "video/mp4"
    assert client.get("/media/../../etc/passwd").status_code == 404
    assert client.get("/media/unknown").status_code == 404


def test_auto_media_off_then_generate_media_endpoint(client):
    camp = gen(client, platforms=["youtube", "x"], auto_media=False)
    cid = camp["campaign_id"]
    assert all(d["media_id"] is None for d in camp["drafts"])
    yt_before = next(d for d in camp["drafts"] if d["platform"] == "youtube")
    assert any(w.startswith("error:") for w in yt_before["warnings"])

    res = client.post(f"/api/campaigns/{cid}/media", json={"enable_tts": False})
    assert res.status_code == 200, res.text
    by = {d["platform"]: d for d in res.json()["drafts"]}
    assert by["youtube"]["media_id"] == f"{cid}_short"
    assert by["x"]["media_id"] == f"{cid}_card"
    assert not any(w.startswith("error:") for w in by["youtube"]["warnings"])  # re-validated


# --------------------------------------------------------------------------- API: accounts


def test_accounts_status_and_save_to_env(client, env, tmp_path):
    accounts = {a["platform"]: a for a in client.get("/api/accounts").json()}
    assert set(accounts) == {p.value for p in Platform}
    assert not any(a["connected"] for a in accounts.values())
    assert accounts["youtube"]["oauth_supported"] and accounts["youtube"]["login_url"] == "/auth/youtube/login"
    assert not accounts["devto"]["oauth_supported"]

    secret = "devto-secret-value-123"
    res = client.post("/api/accounts/devto", json={"values": {"DEVTO_API_KEY": secret}})
    assert res.status_code == 200
    assert res.json()["connected"] is True and secret not in res.text
    env_text = (tmp_path / ".env").read_text()
    assert f"DEVTO_API_KEY={secret}" in env_text
    assert ".env" in (tmp_path / ".gitignore").read_text().splitlines()
    assert env["DEVTO_API_KEY"] == secret
    assert secret not in client.get("/api/accounts").text
    assert client.get("/api/publishers").json()["devto"]["live_ready"] is True

    # unknown keys / multi-line values are rejected
    assert client.post("/api/accounts/devto", json={"values": {"GITHUB_TOKEN": "x"}}).status_code == 422
    assert client.post("/api/accounts/devto", json={"values": {"DEVTO_API_KEY": "a\nB=c"}}).status_code == 422

    # disconnect removes it from .env and the running process
    assert client.delete("/api/accounts/devto").json()["connected"] is False
    assert "DEVTO_API_KEY" not in (tmp_path / ".env").read_text() and "DEVTO_API_KEY" not in env


def test_live_mode_refuses_unconnected_platforms(client, env, tmp_path):
    cid = gen(client, platforms=["x", "devto"], auto_media=False)["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")
    client.post("/api/accounts/x", json={"values": {"X_USER_ACCESS_TOKEN": "x-tok"}})

    res = client.post(f"/api/campaigns/{cid}/publish", json={"dry_run": False})
    assert res.status_code == 409
    detail = res.json()["detail"]
    assert "Connect devto first" in detail["message"]
    assert detail["unauthenticated"] == [{"platform": "devto", "missing": ["DEVTO_API_KEY"],
                                          "login_url": None}]
    assert db.list_publish_attempts(f"{cid}_x", tmp_path / "s.db") == []  # nothing ran

    # dry runs are never gated
    assert client.post(f"/api/campaigns/{cid}/publish", json={"dry_run": True}).status_code == 200


def test_oauth_login_requires_client_app(client):
    res = client.get("/auth/youtube/login", follow_redirects=False)
    assert res.status_code == 400 and "YOUTUBE_CLIENT_ID" in res.text
    assert "/auth/youtube/callback" in res.text  # tells the user which redirect URI to register
    assert client.get("/auth/devto/login", follow_redirects=False).status_code == 400


def test_oauth_youtube_full_flow(client, env, oauth_http, tmp_path):
    client.post("/api/accounts/youtube", json={"values": {"YOUTUBE_CLIENT_ID": "cid.apps",
                                                          "YOUTUBE_CLIENT_SECRET": "csecret"}})
    res = client.get("/auth/youtube/login", follow_redirects=False)
    assert res.status_code == 302
    url = urllib.parse.urlsplit(res.headers["location"])
    q = dict(urllib.parse.parse_qsl(url.query))
    assert url.netloc == "accounts.google.com"
    assert q["client_id"] == "cid.apps" and q["code_challenge_method"] == "S256"
    assert q["redirect_uri"].endswith("/auth/youtube/callback")
    assert "youtube.upload" in q["scope"] and q["access_type"] == "offline"

    oauth_http.routes[("POST", "oauth2.googleapis.com/token")] = resp(
        200, {"access_token": "ya29.token", "refresh_token": "1//refresh"})
    bad = client.get("/auth/youtube/callback", params={"code": "abc", "state": "forged"},
                     follow_redirects=False)
    assert bad.status_code == 400
    done = client.get("/auth/youtube/callback", params={"code": "abc", "state": q["state"]},
                      follow_redirects=False)
    assert done.status_code == 302 and done.headers["location"] == "/?connected=youtube"

    form = dict(urllib.parse.parse_qsl(oauth_http.calls[-1]["data"].decode()))
    assert form["grant_type"] == "authorization_code" and form["code_verifier"]
    assert form["client_secret"] == "csecret"
    assert env["YOUTUBE_ACCESS_TOKEN"] == "ya29.token"
    assert "YOUTUBE_REFRESH_TOKEN=1//refresh" in (tmp_path / ".env").read_text()
    yt = next(a for a in client.get("/api/accounts").json() if a["platform"] == "youtube")
    assert yt["connected"] is True
    # state is single-use
    again = client.get("/auth/youtube/callback", params={"code": "abc", "state": q["state"]},
                       follow_redirects=False)
    assert again.status_code == 400


def test_oauth_linkedin_sets_author_urn(client, env, oauth_http):
    client.post("/api/accounts/linkedin", json={"values": {"LINKEDIN_CLIENT_ID": "li",
                                                           "LINKEDIN_CLIENT_SECRET": "ls"}})
    loc = client.get("/auth/linkedin/login", follow_redirects=False).headers["location"]
    state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(loc).query))["state"]
    oauth_http.routes[("POST", "linkedin.com/oauth/v2/accessToken")] = resp(200, {"access_token": "AQV"})
    oauth_http.routes[("GET", "api.linkedin.com/v2/userinfo")] = resp(200, {"sub": "abc123"})
    client.get("/auth/linkedin/callback", params={"code": "c", "state": state}, follow_redirects=False)
    assert env["LINKEDIN_ACCESS_TOKEN"] == "AQV"
    assert env["LINKEDIN_AUTHOR_URN"] == "urn:li:person:abc123"


def test_oauth_x_uses_basic_auth_for_confidential_client(client, env, oauth_http):
    client.post("/api/accounts/x", json={"values": {"X_CLIENT_ID": "xid", "X_CLIENT_SECRET": "xs"}})
    loc = client.get("/auth/x/login", follow_redirects=False).headers["location"]
    state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(loc).query))["state"]
    oauth_http.routes[("POST", "api.x.com/2/oauth2/token")] = resp(200, {"access_token": "xtok"})
    client.get("/auth/x/callback", params={"code": "c", "state": state}, follow_redirects=False)
    call = oauth_http.calls[-1]
    assert call["headers"]["Authorization"].startswith("Basic ")
    assert "client_secret" not in call["data"].decode()
    assert env["X_USER_ACCESS_TOKEN"] == "xtok"


def test_oauth_token_error_is_reported(client, oauth_http):
    client.post("/api/accounts/x", json={"values": {"X_CLIENT_ID": "xid"}})
    loc = client.get("/auth/x/login", follow_redirects=False).headers["location"]
    state = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(loc).query))["state"]
    oauth_http.routes[("POST", "api.x.com/2/oauth2/token")] = resp(400, {"error": "invalid_grant"})
    res = client.get("/auth/x/callback", params={"code": "c", "state": state}, follow_redirects=False)
    assert res.status_code == 400 and "invalid_grant" in res.text


def test_dashboard_has_accounts_panel_and_previews(client):
    html = client.get("/").text
    for needle in ("Accounts &amp; Connections", "live-mode", "Configure ", "/media/",
                   'h("video"', "Approve All & Publish", "/api/accounts", "allow_partial"):
        assert needle in html, needle
