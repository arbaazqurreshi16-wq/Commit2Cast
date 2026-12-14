# Commit2Cast (ShipCast)

Autonomous, human-in-the-loop publisher that turns project milestones into platform-native posts.

## Step 1: core models, persistence, media prep

```
shipcast/
  models.py      Platform enum, MediaItem, PlatformPostDraft, Campaign (Pydantic v2)
  db.py          SQLite (data/shipcast.db): init_db, save_campaign, get_campaign, list_campaigns,
                 update_draft, log_publish_attempt (+ get_draft, save_media, has_been_published)
  media_prep.py  prepare_and_validate_media(media_path, platform, caption="", is_x_premium=False)
  generator.py   generate_campaign_drafts(brief, campaign_id, platforms, media_items, use_llm,
                 is_x_premium) -> GeneratedPackage (grounded drafts + visual prompts)
  publish_queue.py queue_approved_drafts(campaign_id, dry_run=True) + PUBLISHERS adapter registry
  app.py         FastAPI app (`shipcast.app:app`) + REST API
  static/dashboard.html  self-contained approval UI
  publishers/    BasePublisher + 8 adapters (x, linkedin, youtube, instagram, github, devto,
                 hashnode, huggingface) and registry.py
  media_studio.py  auto promo card (1080x1350 JPEG) + narrated 9:16 Short (H.264/AAC MP4)
  accounts.py    account status, save tokens to .env, OAuth login (YouTube, LinkedIn, X)
  packaging.py   copy/move the project into a Commit2Cast folder and verify it
  cli.py         `python -m shipcast.cli serve|init-db|package-folder`
data/            SQLite lives here (override with SHIPCAST_DB_PATH)
media_staging/   converted/staged media (override with SHIPCAST_STAGING_DIR)
tests/           pytest suite
```

```bash
uv sync
uv run pytest
```

`ffprobe` (from ffmpeg) is optional. Without it, videos are checked by extension and container
header only, and duration/aspect checks are reported as warnings.

## Step 2: grounded generation

Drafts are built only from `ProjectBrief`. With `uv sync --extra llm` and `ANTHROPIC_API_KEY`
(or `OPENAI_API_KEY`) set, an LLM rewrites them; every LLM draft must pass `check_grounding`
(no numbers, URLs or claims like "stars" that aren't in the brief) and the X limit, otherwise the
deterministic template draft is kept. Models: `SHIPCAST_ANTHROPIC_MODEL` (default
`claude-opus-5-5`), `SHIPCAST_OPENAI_MODEL`.

## Step 3: review service and dashboard

```bash
uv run python -m shipcast.cli serve --port 8000   # open http://127.0.0.1:8000/
```

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/`, `/dashboard` | approval dashboard |
| GET | `/health` | liveness + DB path |
| GET | `/api/campaigns`, `/api/campaigns/{id}` | campaigns with drafts, visual prompts, status counts |
| POST | `/api/campaigns/generate` | brief -> grounded drafts -> SQLite |
| PATCH | `/api/drafts/{id}` | edit title/caption/hashtags and/or set status (`pending_approval`/`approved`) |
| POST | `/api/campaigns/{id}/approve-all` | approve every pending or failed draft |
| POST | `/api/campaigns/{id}/publish` | `{"dry_run": true}` (default) runs the publish queue |
| GET | `/api/drafts/{id}/attempts` | publish-attempt log |

## Step 4: publishing adapters

Every adapter implements `publish(draft, campaign, media_item, dry_run=True) -> PublishResult`.
Dry runs, and live runs on a platform whose credentials are missing, return a simulated result
with the exact request preview and make no network call. Fill in `.env` (see `.env.example`)
to enable live publishing per platform; `GET /api/publishers` shows which are live-ready.

| Platform | Live call | Required env |
| --- | --- | --- |
| X | `/2/media/upload` (images) then `POST /2/tweets` | `X_USER_ACCESS_TOKEN` |
| LinkedIn | Images API upload then `POST /rest/posts` | `LINKEDIN_ACCESS_TOKEN`, `LINKEDIN_AUTHOR_URN` |
| YouTube | resumable `videos.insert` (private by default) | `YOUTUBE_ACCESS_TOKEN` |
| Instagram | container -> poll -> `media_publish` (needs public HTTPS `public_url`) | `INSTAGRAM_ACCESS_TOKEN`, `INSTAGRAM_USER_ID` |
| GitHub | create release (tag from title or `GITHUB_RELEASE_TAG`) | `GITHUB_TOKEN` |
| Dev.to | `POST /api/articles` | `DEVTO_API_KEY` |
| Hashnode | GraphQL `publishPost` | `HASHNODE_TOKEN`, `HASHNODE_PUBLICATION_ID` |
| Hugging Face | commit `README.md` to the repo | `HF_TOKEN`, `HF_REPO_ID` |

Queue statuses: dry run -> `dry_run_ready`; live success -> `published`; error -> `failed`.

## Package into a dedicated folder

```bash
uv run python -m shipcast.cli package-folder            # copies to ./Commit2Cast, runs its tests
uv run python -m shipcast.cli package-folder --dest ../Commit2Cast --move   # move instead
```

## Step 5: auto media and account connections

Generating a campaign now also renders, with no input beyond the brief:

* a **1080x1350 promo card** (title, summary, top 3 features, metric badges, repo URL), attached
  to X and LinkedIn drafts;
* a **1080x1920 Short/Reel** (<= 30 s, H.264 + AAC): hook -> features -> metrics -> GitHub CTA
  slides with an `edge-tts` voiceover (a silent track is used when offline), attached to YouTube
  and Instagram drafts.

Drafts that already have media are left alone; `POST /api/campaigns/{id}/media` re-renders.
Encoding uses the ffmpeg binary bundled with `imageio-ffmpeg`, so nothing else is needed on Windows.

The **Accounts & Connections** bar shows each platform as Connected / Not Connected. Configure
saves tokens to the local `.env` (git-ignored, never echoed back); YouTube, LinkedIn and X also
offer OAuth login once their client ID/secret are saved (redirect URI
`http://127.0.0.1:8000/auth/<platform>/callback`). The **Dry-Run / LIVE** switch decides how the
publish buttons run; live mode refuses with a "connect first" prompt if an approved draft's
platform isn't connected (or you choose "publish connected only").
