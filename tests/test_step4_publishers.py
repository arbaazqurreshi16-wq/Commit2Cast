"""Step 4 tests: publisher adapters, credential gating, registry routing, SQLite logging,
and folder packaging. No test makes a real network call."""

from __future__ import annotations

import base64
import json
import socket
from pathlib import Path

import pytest

from shipcast import db
from shipcast.generator import generate_campaign_drafts
from shipcast.models import Campaign, MediaItem, Platform, PlatformPostDraft, ProjectBrief
from shipcast.packaging import package_folder
from shipcast.publish_queue import queue_approved_drafts
from shipcast.publishers import (
    PUBLISHER_CLASSES,
    BasePublisher,
    HttpResponse,
    PublishError,
    build_registry,
    credential_status,
    get_publisher,
)

CREDS = {
    "X_USER_ACCESS_TOKEN": "x-token-123456",
    "LINKEDIN_ACCESS_TOKEN": "li-token-123456", "LINKEDIN_AUTHOR_URN": "urn:li:person:abc",
    "YOUTUBE_ACCESS_TOKEN": "yt-token-123456",
    "INSTAGRAM_ACCESS_TOKEN": "ig-token-123456", "INSTAGRAM_USER_ID": "1784",
    "GITHUB_TOKEN": "gh-token-123456",
    "DEVTO_API_KEY": "devto-key-123456",
    "HASHNODE_TOKEN": "hn-token-123456", "HASHNODE_PUBLICATION_ID": "pub1",
    "HF_TOKEN": "hf-token-123456", "HF_REPO_ID": "me/rag-indexer",
}


class FakeHttp:
    """Records requests; ``routes`` maps (METHOD, url substring) -> HttpResponse (or list)."""

    def __init__(self, routes=None):
        self.routes = routes or {}
        self.calls: list[dict] = []

    def request(self, method, url, *, headers=None, params=None, json=None, data=None, timeout=60.0):
        self.calls.append(dict(method=method, url=url, headers=dict(headers or {}),
                               params=dict(params or {}), json=json, data=data))
        for (m, frag), resp in self.routes.items():
            if m == method and frag in url:
                if isinstance(resp, list):
                    return resp.pop(0) if len(resp) > 1 else resp[0]
                return resp
        raise AssertionError(f"unexpected request {method} {url}")


class NoHttp(FakeHttp):
    def request(self, *a, **k):
        raise AssertionError("network call attempted")


def resp(status=200, body=None, headers=None) -> HttpResponse:
    raw = json.dumps(body).encode() if body is not None else b""
    return HttpResponse(status, {k.lower(): v for k, v in (headers or {}).items()}, raw)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*a, **k):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


@pytest.fixture()
def brief() -> ProjectBrief:
    return ProjectBrief(
        title="rag-indexer v0.2.0",
        summary="An incremental document indexer for RAG pipelines.",
        key_features=["Content-hash chunk diffing"],
        metrics={"Re-index time": "42s → 7s"},
        repo_url="https://github.com/example/rag-indexer",
        tags=["RAG", "Python"],
    )


@pytest.fixture()
def campaign(brief) -> Campaign:
    pkg = generate_campaign_drafts(brief, "c1", use_llm=False)
    return Campaign(campaign_id="c1", source_topic=brief.title,
                    project_repo_url=brief.repo_url, drafts=pkg.drafts)


def draft_for(campaign: Campaign, platform: Platform) -> PlatformPostDraft:
    return next(d for d in campaign.drafts if d.platform is platform)


@pytest.fixture()
def image(tmp_path) -> MediaItem:
    p = tmp_path / "shot.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg")
    return MediaItem(media_id="img1", local_path=str(p), media_type="image", width=1080,
                     height=1350, format="JPEG", public_url="https://cdn.example.com/shot.jpg")


@pytest.fixture()
def video(tmp_path) -> MediaItem:
    p = tmp_path / "demo.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypisom fake")
    return MediaItem(media_id="vid1", local_path=str(p), media_type="video", width=1080,
                     height=1920, duration_sec=30, format="mp4",
                     public_url="https://cdn.example.com/demo.mp4")


# --------------------------------------------------------------------------- registry


def test_registry_routes_every_platform():
    reg = build_registry(env={})
    assert set(reg) == set(Platform)
    for platform, pub in reg.items():
        assert isinstance(pub, BasePublisher)
        assert pub.platform is platform
        assert isinstance(pub, PUBLISHER_CLASSES[platform])
        assert pub.required_env
    assert type(get_publisher("x", env={})).__name__ == "XPublisher"
    with pytest.raises(ValueError):
        get_publisher("myspace")


def test_wrong_platform_draft_is_rejected(campaign):
    res = get_publisher(Platform.X, http=NoHttp(), env=CREDS).publish(
        draft_for(campaign, Platform.LINKEDIN), campaign, None, dry_run=False)
    assert not res.success and "linkedin" in res.error_message


def test_credential_status_never_leaks_secrets():
    status = credential_status(env={"X_USER_ACCESS_TOKEN": "secret-value"})
    assert status["x"]["live_ready"] is True
    assert status["linkedin"] == {**status["linkedin"], "live_ready": False,
                                  "missing": ["LINKEDIN_ACCESS_TOKEN", "LINKEDIN_AUTHOR_URN"]}
    assert "secret-value" not in json.dumps(status)


# --------------------------------------------------------------------------- dry run + gating


@pytest.mark.parametrize("platform", list(Platform))
@pytest.mark.parametrize("env", [{}, CREDS], ids=["no-creds", "with-creds"])
def test_dry_run_never_calls_network(platform, env, campaign, image, video):
    media = video if platform in (Platform.YOUTUBE,) else image
    pub = get_publisher(platform, http=NoHttp(), env=env)
    res = pub.publish(draft_for(campaign, platform), campaign, media, dry_run=True)
    assert res.success and res.dry_run
    assert res.external_id == f"dryrun-{platform.value}-c1_{platform.value}"
    assert res.request_preview and "steps" in res.request_preview
    assert "dry run" in res.notes[0]
    secrets = [v for k, v in CREDS.items() if "TOKEN" in k or "KEY" in k]
    for secret in secrets:  # tokens/keys are masked or omitted in previews
        assert secret not in json.dumps(res.request_preview)


@pytest.mark.parametrize("platform", list(Platform))
def test_live_without_credentials_is_simulated(platform, campaign, image):
    pub = get_publisher(platform, http=NoHttp(), env={})
    res = pub.publish(draft_for(campaign, platform), campaign, image, dry_run=False)
    assert res.success and res.dry_run
    assert res.missing_credentials == list(pub.required_env)
    assert "missing credentials" in res.notes[0]


def test_partial_credentials_still_simulated(campaign):
    pub = get_publisher(Platform.LINKEDIN, http=NoHttp(),
                        env={"LINKEDIN_ACCESS_TOKEN": "tok"})
    res = pub.publish(draft_for(campaign, Platform.LINKEDIN), campaign, None, dry_run=False)
    assert res.dry_run and res.missing_credentials == ["LINKEDIN_AUTHOR_URN"]


# --------------------------------------------------------------------------- live adapters


def test_x_live_text_and_image(campaign, image):
    http = FakeHttp({
        ("POST", "/2/media/upload"): resp(200, {"data": {"id": "m77"}}),
        ("POST", "/2/tweets"): resp(201, {"data": {"id": "1234"}}),
    })
    d = draft_for(campaign, Platform.X)
    res = get_publisher(Platform.X, http=http, env=CREDS).publish(d, campaign, image, dry_run=False)
    assert res.success and not res.dry_run
    assert res.published_url == "https://x.com/i/web/status/1234" and res.external_id == "1234"
    upload, tweet = http.calls
    assert upload["headers"]["Content-Type"].startswith("multipart/form-data")
    assert b"fake jpeg" in upload["data"]
    assert tweet["json"]["media"] == {"media_ids": ["m77"]}
    assert tweet["json"]["text"].startswith(d.caption)
    assert tweet["headers"]["Authorization"] == "Bearer x-token-123456"


def test_x_video_is_refused_before_network(campaign, video):
    res = get_publisher(Platform.X, http=NoHttp(), env=CREDS).publish(
        draft_for(campaign, Platform.X), campaign, video, dry_run=False)
    assert not res.success and "video" in res.error_message


def test_http_error_becomes_failed_result(campaign):
    http = FakeHttp({("POST", "/2/tweets"): resp(403, {"detail": "You are not permitted"})})
    res = get_publisher(Platform.X, http=http, env=CREDS).publish(
        draft_for(campaign, Platform.X), campaign, None, dry_run=False)
    assert not res.success and not res.dry_run
    assert res.status_code == 403 and "HTTP 403" in res.error_message
    assert "not permitted" in res.error_message


def test_network_error_becomes_failed_result(campaign):
    class Down(FakeHttp):
        def request(self, *a, **k):
            raise PublishError("network error calling api.x.com: timed out")
    res = get_publisher(Platform.X, http=Down(), env=CREDS).publish(
        draft_for(campaign, Platform.X), campaign, None, dry_run=False)
    assert not res.success and "timed out" in res.error_message


def test_linkedin_live_with_image(campaign, image):
    http = FakeHttp({
        ("POST", "/rest/images"): resp(200, {"value": {"uploadUrl": "https://upload.li/abc",
                                                       "image": "urn:li:image:9"}}),
        ("PUT", "upload.li"): resp(201),
        ("POST", "/rest/posts"): resp(201, headers={"x-restli-id": "urn:li:share:55"}),
    })
    res = get_publisher(Platform.LINKEDIN, http=http, env=CREDS).publish(
        draft_for(campaign, Platform.LINKEDIN), campaign, image, dry_run=False)
    assert res.success and res.external_id == "urn:li:share:55"
    assert res.published_url == "https://www.linkedin.com/feed/update/urn:li:share:55/"
    init, put, post = http.calls
    assert init["params"] == {"action": "initializeUpload"}
    assert post["headers"]["LinkedIn-Version"] and post["headers"]["X-Restli-Protocol-Version"] == "2.0.0"
    assert post["json"]["author"] == "urn:li:person:abc"
    assert post["json"]["content"]["media"]["id"] == "urn:li:image:9"


def test_youtube_resumable_upload(campaign, video):
    d = draft_for(campaign, Platform.YOUTUBE).model_copy(update={"warnings": ["youtube_short: vertical"]})
    http = FakeHttp({
        ("POST", "upload/youtube/v3/videos"): resp(200, headers={"Location": "https://upload.yt/session1"}),
        ("PUT", "upload.yt/session1"): resp(200, {"id": "vid42"}),
    })
    res = get_publisher(Platform.YOUTUBE, http=http, env=CREDS).publish(d, campaign, video, dry_run=False)
    assert res.success and res.published_url == "https://youtube.com/shorts/vid42"
    start, put = http.calls
    assert start["params"] == {"uploadType": "resumable", "part": "snippet,status"}
    assert start["json"]["status"]["privacyStatus"] == "private"
    assert len(start["json"]["snippet"]["title"]) <= 100
    assert start["headers"]["X-Upload-Content-Type"] == "video/mp4"
    assert put["data"].startswith(b"\x00\x00\x00\x18ftyp")


def test_youtube_requires_video(campaign, image):
    res = get_publisher(Platform.YOUTUBE, http=NoHttp(), env=CREDS).publish(
        draft_for(campaign, Platform.YOUTUBE), campaign, image, dry_run=False)
    assert not res.success and "video" in res.error_message


def test_instagram_two_step_container_flow(campaign, video):
    http = FakeHttp({
        ("POST", "/1784/media_publish"): resp(200, {"id": "ig_media_1"}),
        ("POST", "/1784/media"): resp(200, {"id": "container_1"}),
        ("GET", "/container_1"): [resp(200, {"status_code": "IN_PROGRESS"}),
                                  resp(200, {"status_code": "FINISHED"})],
        ("GET", "/ig_media_1"): resp(200, {"permalink": "https://www.instagram.com/reel/abc/"}),
    })
    slept = []
    pub = get_publisher(Platform.INSTAGRAM, http=http, env=CREDS, sleep=slept.append)
    res = pub.publish(draft_for(campaign, Platform.INSTAGRAM), campaign, video, dry_run=False)
    assert res.success, res.error_message
    assert res.published_url == "https://www.instagram.com/reel/abc/"
    assert res.external_id == "ig_media_1"
    create = http.calls[0]
    assert create["params"]["media_type"] == "REELS"
    assert create["params"]["video_url"] == "https://cdn.example.com/demo.mp4"
    assert [c["method"] for c in http.calls] == ["POST", "GET", "GET", "POST", "GET"]
    assert http.calls[3]["params"]["creation_id"] == "container_1"
    assert slept == [pub.poll_interval]


def test_instagram_requires_public_https_url(campaign, image):
    local_only = image.model_copy(update={"public_url": None})
    res = get_publisher(Platform.INSTAGRAM, http=NoHttp(), env=CREDS).publish(
        draft_for(campaign, Platform.INSTAGRAM), campaign, local_only, dry_run=False)
    assert not res.success and "public HTTPS URL" in res.error_message
    preview = get_publisher(Platform.INSTAGRAM, env={}).preview(
        draft_for(campaign, Platform.INSTAGRAM), campaign, local_only)
    assert any("staging notice" in n for n in preview["notes"])


def test_instagram_container_error(campaign, image):
    http = FakeHttp({
        ("POST", "/1784/media"): resp(200, {"id": "c9"}),
        ("GET", "/c9"): resp(200, {"status_code": "ERROR"}),
    })
    res = get_publisher(Platform.INSTAGRAM, http=http, env=CREDS, sleep=lambda s: None).publish(
        draft_for(campaign, Platform.INSTAGRAM), campaign, image, dry_run=False)
    assert not res.success and "ERROR" in res.error_message


def test_github_release(campaign):
    http = FakeHttp({("POST", "/repos/example/rag-indexer/releases"):
                     resp(201, {"id": 5, "html_url": "https://github.com/example/rag-indexer/releases/tag/v0.2.0"})})
    res = get_publisher(Platform.GITHUB, http=http, env=CREDS).publish(
        draft_for(campaign, Platform.GITHUB), campaign, None, dry_run=False)
    assert res.success and res.published_url.endswith("/releases/tag/v0.2.0")
    call = http.calls[0]
    assert call["json"]["tag_name"] == "v0.2.0" and call["json"]["draft"] is False
    assert call["headers"]["X-GitHub-Api-Version"] == "2022-11-28"


def test_github_needs_repo_and_tag(campaign):
    d = draft_for(campaign, Platform.GITHUB).model_copy(update={"title": "no version here"})
    res = get_publisher(Platform.GITHUB, http=NoHttp(), env=CREDS).publish(d, campaign, None, dry_run=False)
    assert not res.success and "tag" in res.error_message
    no_repo = campaign.model_copy(update={"project_repo_url": None})
    res = get_publisher(Platform.GITHUB, http=NoHttp(), env=CREDS).publish(
        draft_for(campaign, Platform.GITHUB), no_repo, None, dry_run=False)
    assert not res.success and "repo" in res.error_message


def test_devto_article(campaign):
    http = FakeHttp({("POST", "dev.to/api/articles"):
                     resp(201, {"id": 1, "url": "https://dev.to/me/rag-indexer-1", "published": True})})
    d = draft_for(campaign, Platform.DEVTO)
    res = get_publisher(Platform.DEVTO, http=http, env=CREDS).publish(d, campaign, None, dry_run=False)
    assert res.success and res.published_url == "https://dev.to/me/rag-indexer-1"
    article = http.calls[0]["json"]["article"]
    assert article["title"] == d.title
    assert not article["body_markdown"].startswith("# ")  # title not duplicated
    assert len(article["tags"]) <= 4
    assert http.calls[0]["headers"]["api-key"] == "devto-key-123456"


def test_hashnode_graphql_success_and_errors(campaign):
    ok = FakeHttp({("POST", "gql.hashnode.com"):
                   resp(200, {"data": {"publishPost": {"post": {"id": "p1", "url": "https://me.hashnode.dev/x"}}}})})
    d = draft_for(campaign, Platform.HASHNODE)
    res = get_publisher(Platform.HASHNODE, http=ok, env=CREDS).publish(d, campaign, None, dry_run=False)
    assert res.success and res.published_url == "https://me.hashnode.dev/x"
    variables = ok.calls[0]["json"]["variables"]["input"]
    assert variables["publicationId"] == "pub1" and variables["tags"]
    assert ok.calls[0]["headers"]["Authorization"] == "hn-token-123456"

    bad = FakeHttp({("POST", "gql.hashnode.com"): resp(200, {"errors": [{"message": "Invalid token"}]})})
    res = get_publisher(Platform.HASHNODE, http=bad, env=CREDS).publish(d, campaign, None, dry_run=False)
    assert not res.success and "Invalid token" in res.error_message


def test_huggingface_readme_commit(campaign):
    http = FakeHttp({("POST", "/api/models/me/rag-indexer/commit/main"):
                     resp(200, {"commitOid": "abc123", "commitUrl": "https://huggingface.co/me/rag-indexer/commit/abc123"})})
    d = draft_for(campaign, Platform.HUGGINGFACE)
    res = get_publisher(Platform.HUGGINGFACE, http=http, env=CREDS).publish(d, campaign, None, dry_run=False)
    assert res.success and res.published_url == "https://huggingface.co/me/rag-indexer"
    call = http.calls[0]
    assert call["headers"]["Content-Type"] == "application/x-ndjson"
    header, file_line = [json.loads(x) for x in call["data"].decode().splitlines()]
    assert header["key"] == "header"
    assert file_line["value"]["path"] == "README.md"
    assert base64.b64decode(file_line["value"]["content"]).decode() == d.caption


def test_adapter_bug_does_not_crash(campaign):
    class Buggy(FakeHttp):
        def request(self, *a, **k):
            raise KeyError("boom")
    res = get_publisher(Platform.DEVTO, http=Buggy(), env=CREDS).publish(
        draft_for(campaign, Platform.DEVTO), campaign, None, dry_run=False)
    assert not res.success and "unexpected KeyError" in res.error_message


# --------------------------------------------------------------------------- queue + SQLite


@pytest.fixture()
def stored(tmp_path, campaign):
    path = tmp_path / "s.db"
    db.init_db(path)
    approved = [d.model_copy(update={"status": "approved"}) for d in campaign.drafts
                if d.platform in (Platform.X, Platform.DEVTO, Platform.GITHUB)]
    db.save_campaign(campaign.model_copy(update={"drafts": approved}), path)
    return path


def test_queue_dry_run_marks_dry_run_ready(stored):
    reg = build_registry(http=NoHttp(), env=CREDS)
    r = queue_approved_drafts("c1", dry_run=True, db_path=stored, registry=reg)
    assert r.counts == {"dry_run": 3}
    for item in r.items:
        assert item.status == "dry_run_ready" and item.external_id.startswith("dryrun-")
        d = db.get_draft(item.draft_id, stored)
        assert d.status == "dry_run_ready"
        (attempt,) = db.list_publish_attempts(item.draft_id, stored)
        assert attempt["status"] == "dry_run"
        meta = json.loads(attempt["payload"])
        assert meta["dry_run"] is True and meta["request_preview"]["steps"]


def test_queue_live_mixed_credentials_and_results(stored):
    env = {"X_USER_ACCESS_TOKEN": "t", "DEVTO_API_KEY": "k"}  # no GitHub token
    http = FakeHttp({
        ("POST", "/2/tweets"): resp(201, {"data": {"id": "99"}}),
        ("POST", "dev.to/api/articles"): resp(422, {"error": "Title has already been used"}),
    })
    reg = build_registry(http=http, env=env)
    # dry run first, then go live: dry_run_ready drafts are publishable
    queue_approved_drafts("c1", dry_run=True, db_path=stored, registry=reg)
    r = queue_approved_drafts("c1", dry_run=False, db_path=stored, registry=reg)
    out = {i.platform: i for i in r.items}
    assert out[Platform.X].outcome == "published"
    assert out[Platform.DEVTO].outcome == "failed" and "422" in out[Platform.DEVTO].detail
    assert out[Platform.GITHUB].outcome == "dry_run"  # missing creds -> simulated

    x = db.get_draft("c1_x", stored)
    assert x.status == "published" and x.published_url == "https://x.com/i/web/status/99"
    assert [a["status"] for a in db.list_publish_attempts("c1_x", stored)] == ["dry_run", "started", "success"]
    dv = db.get_draft("c1_devto", stored)
    assert dv.status == "failed" and "Title has already been used" in dv.error_message
    assert [a["status"] for a in db.list_publish_attempts("c1_devto", stored)] == ["dry_run", "started", "failed"]
    assert db.get_draft("c1_github", stored).status == "dry_run_ready"

    # third run: X is never re-published, failed drafts aren't retried until re-approved
    r3 = queue_approved_drafts("c1", dry_run=False, db_path=stored, registry=reg)
    assert {i.platform for i in r3.items} == {Platform.GITHUB}
    assert sum(1 for c in http.calls if "/2/tweets" in c["url"]) == 1


def test_queue_live_blocked_draft_fails_with_reason(stored):
    db.update_draft("c1_x", warnings=["error: X post is 300 chars; limit is 280"], db_path=stored)
    reg = build_registry(http=NoHttp(), env=CREDS)
    r = queue_approved_drafts("c1", dry_run=False, db_path=stored, registry=reg)
    x = next(i for i in r.items if i.platform is Platform.X)
    assert x.outcome == "blocked" and x.status == "failed"
    assert db.get_draft("c1_x", stored).error_message.startswith("X post is 300")


def test_queue_unknown_campaign(stored):
    with pytest.raises(KeyError):
        queue_approved_drafts("nope", db_path=stored, registry={})


# --------------------------------------------------------------------------- packaging


def _fake_project(root: Path) -> Path:
    (root / "shipcast" / "__pycache__").mkdir(parents=True)
    (root / "shipcast" / "__init__.py").write_text("")
    (root / "shipcast" / "__pycache__" / "x.cpython-313.pyc").write_bytes(b"0")
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n")
    (root / "data").mkdir()
    (root / "data" / ".gitkeep").write_text("")
    (root / "data" / "shipcast.db").write_bytes(b"sqlite")
    (root / "media_staging").mkdir()
    (root / "media_staging" / ".gitkeep").write_text("")
    (root / "media_staging" / "img_abc.jpg").write_bytes(b"jpg")
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
    (root / ".env").write_text("SECRET=1")
    (root / "unrelated_notes.txt").write_text("not part of the project")
    return root


def test_package_copies_clean_tree(tmp_path):
    src = _fake_project(tmp_path / "ws")
    report = package_folder(source=src, verify="none")
    dst = src / "Commit2Cast"
    assert report.destination == str(dst)
    assert (dst / "pyproject.toml").exists() and (dst / "shipcast" / "__init__.py").exists()
    assert (dst / "data" / ".gitkeep").exists() and (dst / "media_staging" / ".gitkeep").exists()
    for gone in (".venv", ".git", ".env", "shipcast/__pycache__", "data/shipcast.db",
                 "media_staging/img_abc.jpg", "unrelated_notes.txt"):
        assert not (dst / gone).exists(), gone
    assert (src / "pyproject.toml").exists()  # copy mode keeps originals

    with pytest.raises(FileExistsError):
        package_folder(source=src, verify="none")
    package_folder(source=src, verify="none", overwrite=True, include_db=True, include_media=True)
    assert (dst / "data" / "shipcast.db").exists() and (dst / "media_staging" / "img_abc.jpg").exists()


def test_package_move_removes_only_project_files(tmp_path):
    src = _fake_project(tmp_path / "ws")
    dst = tmp_path / "Commit2Cast"
    report = package_folder(dst, source=src, verify="none", move=True)
    assert report.moved
    assert (dst / "shipcast" / "__init__.py").exists()
    assert not (src / "shipcast").exists() and not (src / "pyproject.toml").exists()
    assert (src / "unrelated_notes.txt").exists() and (src / ".env").exists()
    assert (src / "data" / "shipcast.db").exists()  # not copied, so not deleted


def test_package_refuses_to_overwrite_foreign_folder(tmp_path):
    src = _fake_project(tmp_path / "ws")
    other = tmp_path / "Commit2Cast"
    other.mkdir()
    (other / "precious.txt").write_text("keep me")
    with pytest.raises(FileExistsError):
        package_folder(other, source=src, verify="none", overwrite=True)
    assert (other / "precious.txt").exists()


def test_package_real_project_imports_verified(tmp_path):
    # verification runs `uv sync` + an import check in a subprocess inside the new folder
    report = package_folder(tmp_path / "Commit2Cast", verify="imports")
    assert report.verified, report.verify_log
    assert any("imports ok" in line for line in report.verify_log)
    dst = Path(report.destination)
    assert (dst / "shipcast" / "publishers" / "registry.py").exists()
    assert (dst / "shipcast" / "static" / "dashboard.html").exists()


def test_dotenv_loader_respects_existing_env(tmp_path, monkeypatch):
    from shipcast.config import load_dotenv

    env = tmp_path / ".env"
    env.write_text('# comment\nDEVTO_API_KEY="abc"\nexport HF_TOKEN=hf\nX_USER_ACCESS_TOKEN=\nGITHUB_TOKEN=from-file\n')
    monkeypatch.delenv("DEVTO_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("X_USER_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "from-shell")
    loaded = load_dotenv(env)
    import os
    assert sorted(loaded) == ["DEVTO_API_KEY", "HF_TOKEN"]
    assert os.environ["DEVTO_API_KEY"] == "abc" and os.environ["GITHUB_TOKEN"] == "from-shell"
    for k in loaded:
        monkeypatch.delenv(k)
