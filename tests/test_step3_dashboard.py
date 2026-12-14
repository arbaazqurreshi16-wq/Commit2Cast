"""Step 3 tests: FastAPI review service, one-click approval, dry-run publish queue."""

from __future__ import annotations

import socket
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shipcast import cli, db
from shipcast.app import create_app
from shipcast.models import Platform
from shipcast.publish_queue import queue_approved_drafts
from shipcast.publishers.base import BasePublisher, PublishError
from shipcast.publishers.registry import build_registry

BRIEF = {
    "title": "rag-indexer v0.2",
    "summary": "An incremental document indexer for RAG pipelines that only re-embeds changed chunks.",
    "key_features": ["Content-hash chunk diffing", "Pluggable embedding backends"],
    "metrics": {"Re-index time on 10k docs": "42s → 7s"},
    "repo_url": "https://github.com/example/rag-indexer",
    "demo_url": "",
    "tags": ["RAG", "LLM"],
    "use_llm": False,
    "auto_media": False,  # media rendering is covered in test_step5_media_and_auth.py
}


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "shipcast.db"


@pytest.fixture()
def client(db_path: Path, tmp_path: Path):
    # Publishers see an empty environment, so no real credentials can ever be used here.
    app = create_app(db_path=db_path, staging_dir=tmp_path / "media_staging",
                     registry=build_registry(env={}))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def no_network(monkeypatch):
    """Any outbound socket connection fails the test."""
    def deny(*args, **kwargs):
        raise AssertionError("network access attempted during dry run")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def generate(client, **overrides) -> dict:
    res = client.post("/api/campaigns/generate", json={**BRIEF, **overrides})
    assert res.status_code == 201, res.text
    return res.json()


# --------------------------------------------------------------------------- pages / health


@pytest.mark.parametrize("path", ["/", "/dashboard"])
def test_dashboard_loads(client, path):
    res = client.get(path)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    html = res.text
    for needle in ("Approve All Drafts", "Approve Draft", "Publish / Dry-Run Queue",
                   "brief-form", "/api/campaigns/generate", "use_llm"):
        assert needle in html
    assert "<script src=" not in html and "stylesheet" not in html  # self-contained


def test_health(client, db_path):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert db_path.exists()


# --------------------------------------------------------------------------- generate


def test_generate_persists_campaign_and_drafts(client, db_path):
    body = generate(client)
    cid = body["campaign_id"]
    assert len(body["drafts"]) == len(Platform)
    assert body["backend"] == "template"
    assert set(body["visual_prompts"]) == {p.value for p in Platform}
    assert body["status_counts"] == {"pending_approval": len(Platform)}
    assert body["brief"]["demo_url"] is None  # blank string normalised

    # really in SQLite, readable without the API
    stored = db.get_campaign(cid, db_path)
    assert stored is not None and len(stored.drafts) == len(Platform)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM drafts WHERE campaign_id=?", (cid,)).fetchone()[0] == 8
    assert db.get_campaign_assets(cid, db_path)["visual_prompts"]["x"]

    listed = client.get("/api/campaigns").json()
    assert [c["campaign_id"] for c in listed] == [cid]
    assert client.get(f"/api/campaigns/{cid}").json()["drafts"][0]["caption"]


def test_generate_platform_subset_and_validation(client):
    body = generate(client, platforms=["x", "github"])
    assert [d["platform"] for d in body["drafts"]] == ["x", "github"]
    assert client.post("/api/campaigns/generate", json={"title": "", "summary": "s"}).status_code == 422
    assert client.post("/api/campaigns/generate",
                       json={**BRIEF, "platforms": ["myspace"]}).status_code == 422


def test_unknown_ids_404(client):
    assert client.get("/api/campaigns/nope").status_code == 404
    assert client.post("/api/campaigns/nope/approve-all").status_code == 404
    assert client.post("/api/campaigns/nope/publish").status_code == 404
    assert client.patch("/api/drafts/nope", json={"caption": "x"}).status_code == 404


# --------------------------------------------------------------------------- edit + approve


def test_edit_then_approve_all(client, db_path):
    camp = generate(client, platforms=["x", "linkedin", "github"])
    cid = camp["campaign_id"]
    x_id = f"{cid}_x"

    res = client.patch(f"/api/drafts/{x_id}", json={
        "title": "ignored on X but stored",
        "caption": "Shipped rag-indexer v0.2: re-index 42s → 7s. https://github.com/example/rag-indexer",
        "hashtags": ["#RAG", " #RAG ", "#Python", ""],
    })
    assert res.status_code == 200, res.text
    edited = res.json()
    assert edited["caption"].startswith("Shipped rag-indexer v0.2: re-index")
    assert edited["hashtags"] == ["#RAG", "#Python"]
    assert edited["status"] == "pending_approval"
    assert "generated_by: template" in edited["warnings"]  # provenance kept after revalidation

    res = client.post(f"/api/campaigns/{cid}/approve-all")
    assert res.status_code == 200
    body = res.json()
    assert sorted(body["approved"]) == sorted(f"{cid}_{p}" for p in ("x", "linkedin", "github"))
    assert {d["status"] for d in body["campaign"]["drafts"]} == {"approved"}
    assert body["campaign"]["status_counts"] == {"approved": 3}

    stored = {d.draft_id: d for d in db.get_campaign(cid, db_path).drafts}
    assert all(d.status == "approved" for d in stored.values())
    assert stored[x_id].caption == edited["caption"]  # edit survived approval

    # second click is a no-op
    again = client.post(f"/api/campaigns/{cid}/approve-all").json()
    assert again["approved"] == [] and again["skipped"] == []


def test_single_approve_and_edit_resets_approval(client):
    cid = generate(client, platforms=["linkedin"])["campaign_id"]
    did = f"{cid}_linkedin"
    assert client.patch(f"/api/drafts/{did}", json={"status": "approved"}).json()["status"] == "approved"
    # editing approved content sends it back for review
    res = client.patch(f"/api/drafts/{did}", json={"caption": "New caption for rag-indexer v0.2"})
    assert res.json()["status"] == "pending_approval"
    # edit + approve in one request (what the card's Approve button does)
    res = client.patch(f"/api/drafts/{did}", json={"caption": "Final caption", "status": "approved"})
    assert res.json()["status"] == "approved" and res.json()["caption"] == "Final caption"


def test_patch_rejects_bad_status_and_revalidates(client):
    cid = generate(client, platforms=["x"])["campaign_id"]
    did = f"{cid}_x"
    assert client.patch(f"/api/drafts/{did}", json={"status": "published"}).status_code == 422
    assert client.patch(f"/api/drafts/{did}", json={"caption": ""}).status_code == 422
    res = client.patch(f"/api/drafts/{did}", json={"caption": "a" * 300})
    assert any(w.startswith("error:") and "280" in w for w in res.json()["warnings"])


# --------------------------------------------------------------------------- publish queue


def test_dry_run_publish_logs_attempts_without_network(client, db_path, no_network):
    cid = generate(client, platforms=["x", "linkedin", "github", "youtube"])["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")

    res = client.post(f"/api/campaigns/{cid}/publish")  # no body -> dry_run defaults to True
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["dry_run"] is True
    outcomes = {i["platform"]: i["outcome"] for i in body["items"]}
    assert outcomes == {"x": "dry_run", "linkedin": "dry_run", "github": "dry_run",
                        "youtube": "blocked"}  # YouTube has no video -> blocked, still logged
    assert body["counts"] == {"dry_run": 3, "blocked": 1}
    x_item = next(i for i in body["items"] if i["platform"] == "x")
    assert x_item["payload"]["steps"][-1]["url"].endswith("/2/tweets")

    for p in ("x", "linkedin", "github", "youtube"):
        attempts = db.list_publish_attempts(f"{cid}_{p}", db_path)
        assert [a["status"] for a in attempts] == ["dry_run"]
        assert not db.has_been_published(f"{cid}_{p}", p, db_path)
    statuses = {d.platform.value: d.status for d in db.get_campaign(cid, db_path).drafts}
    assert statuses == {"x": "dry_run_ready", "linkedin": "dry_run_ready",
                        "github": "dry_run_ready", "youtube": "approved"}

    # running the dry run again just logs again; nothing gets published
    client.post(f"/api/campaigns/{cid}/publish", json={"dry_run": True})
    assert len(db.list_publish_attempts(f"{cid}_x", db_path)) == 2
    assert client.get(f"/api/drafts/{cid}_x/attempts").json()[0]["status"] == "dry_run"


def test_publish_only_touches_approved_drafts(client, db_path):
    cid = generate(client, platforms=["x", "linkedin"])["campaign_id"]
    client.patch(f"/api/drafts/{cid}_x", json={"status": "approved"})
    body = client.post(f"/api/campaigns/{cid}/publish", json={"dry_run": True}).json()
    assert [i["platform"] for i in body["items"]] == ["x"]
    assert db.list_publish_attempts(f"{cid}_linkedin", db_path) == []


def test_live_publish_without_credentials_is_refused_then_simulated(client, db_path, no_network):
    cid = generate(client, platforms=["x"])["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")
    res = client.post(f"/api/campaigns/{cid}/publish", json={"dry_run": False})
    assert res.status_code == 409
    assert res.json()["detail"]["unauthenticated"][0]["platform"] == "x"
    assert db.list_publish_attempts(f"{cid}_x", db_path) == []

    # explicitly accepting a partial run simulates the unconnected platform
    item = client.post(f"/api/campaigns/{cid}/publish",
                       json={"dry_run": False, "allow_partial": True}).json()["items"][0]
    assert item["outcome"] == "dry_run" and "credentials are missing" in item["detail"]
    assert [a["status"] for a in db.list_publish_attempts(f"{cid}_x", db_path)] == ["dry_run"]
    assert db.get_draft(f"{cid}_x", db_path).status == "dry_run_ready"


def test_missing_registry_entry_is_skipped(client, db_path):
    cid = generate(client, platforms=["x"])["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")
    r = queue_approved_drafts(cid, dry_run=False, db_path=db_path, registry={})
    assert r.items[0].outcome == "skipped_no_adapter"
    assert db.list_publish_attempts(f"{cid}_x", db_path) == []


class FakeX(BasePublisher):
    platform = Platform.X
    required_env = ()

    def __init__(self, fail: bool = False):
        super().__init__(env={})
        self.fail, self.calls = fail, 0

    def preview(self, draft, campaign, media):
        return {"text": draft.caption}

    def publish_live(self, draft, campaign, media):
        self.calls += 1
        if self.fail:
            raise PublishError("x create post failed: HTTP 401: bad token", 401)
        return self.ok("https://x.com/i/web/status/42", "42")


def test_queue_with_adapter_publishes_once_and_locks_draft(client, db_path):
    cid = generate(client, platforms=["x"])["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")
    fake = FakeX()
    r1 = queue_approved_drafts(cid, dry_run=False, db_path=db_path, registry={Platform.X: fake})
    assert r1.items[0].outcome == "published"
    d = db.get_draft(f"{cid}_x", db_path)
    assert d.status == "published" and d.published_url == "https://x.com/i/web/status/42"
    # published drafts are no longer queued or editable
    r2 = queue_approved_drafts(cid, dry_run=False, db_path=db_path, registry={Platform.X: fake})
    assert r2.items == [] and fake.calls == 1
    assert client.patch(f"/api/drafts/{cid}_x", json={"caption": "late edit"}).status_code == 409


def test_adapter_failure_is_recorded(client, db_path):
    cid = generate(client, platforms=["x"])["campaign_id"]
    client.post(f"/api/campaigns/{cid}/approve-all")
    r = queue_approved_drafts(cid, dry_run=False, db_path=db_path,
                              registry={Platform.X: FakeX(fail=True)})
    assert r.items[0].outcome == "failed"
    d = db.get_draft(f"{cid}_x", db_path)
    assert d.status == "failed" and "401" in d.error_message
    attempts = db.list_publish_attempts(f"{cid}_x", db_path)
    assert [a["status"] for a in attempts] == ["started", "failed"]
    # failed drafts can be re-approved in one click
    assert client.post(f"/api/campaigns/{cid}/approve-all").json()["approved"] == [f"{cid}_x"]


# --------------------------------------------------------------------------- migration + CLI


def test_step1_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE publish_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT, draft_id TEXT NOT NULL,
                platform TEXT NOT NULL, idempotency_key TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('started', 'success', 'failed')),
                published_url TEXT, error_message TEXT, created_at TEXT NOT NULL);
            INSERT INTO publish_attempts (draft_id, platform, idempotency_key, status, created_at)
                VALUES ('d', 'x', 'x:d', 'failed', 'then');
        """)
    db.init_db(path)
    db.init_db(path)
    with sqlite3.connect(path) as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='publish_attempts'").fetchone()[0]
        assert "dry_run" in sql and "payload" in sql
        assert conn.execute("SELECT COUNT(*) FROM publish_attempts").fetchone()[0] == 1


def test_cli_parses_serve_and_init_db(tmp_path, monkeypatch, capsys):
    args = cli.build_parser().parse_args(["serve", "--port", "8123", "--host", "0.0.0.0"])
    assert args.command == "serve" and args.port == 8123 and args.func is cli._serve

    captured = {}
    monkeypatch.setenv("SHIPCAST_DB_PATH", str(tmp_path / "placeholder.db"))  # restored after test
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda target, **kw: captured.update(target=target, **kw))
    assert cli.main(["serve", "--port", "8123", "--db", str(tmp_path / "c.db")]) == 0
    assert captured["target"] == "shipcast.app:app" and captured["port"] == 8123
    assert (tmp_path / "c.db").exists()

    assert cli.main(["init-db", "--db", str(tmp_path / "d.db")]) == 0
    assert "Initialised" in capsys.readouterr().out
