"""YouTube Data API v3 resumable upload (videos.insert).

Env: ``YOUTUBE_ACCESS_TOKEN`` (OAuth token with youtube.upload scope).
Optional ``YOUTUBE_PRIVACY`` (private|unlisted|public, default private),
``YOUTUBE_CATEGORY_ID`` (default 28 = Science & Technology).
"""

from __future__ import annotations

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError, guess_mime, read_bytes

UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"


class YouTubePublisher(BasePublisher):
    platform = Platform.YOUTUBE
    required_env = ("YOUTUBE_ACCESS_TOKEN",)
    action = "resumable videos.insert (session POST, then PUT the bytes)"

    def _metadata(self, draft) -> dict:
        tags = [t.lstrip("#") for t in draft.hashtags][:15]
        description = draft.caption
        extra = " ".join(t for t in draft.hashtags if t not in description)
        if extra:
            description = f"{description}\n\n{extra}"
        return {
            "snippet": {
                "title": (draft.title or draft.caption.splitlines()[0])[:100],
                "description": description[:5000],
                "tags": tags,
                "categoryId": self.cfg("YOUTUBE_CATEGORY_ID", "28"),
            },
            "status": {"privacyStatus": self.cfg("YOUTUBE_PRIVACY", "private"),
                       "selfDeclaredMadeForKids": False},
        }

    def precheck(self, draft, campaign, media):
        if media is None or media.media_type != "video":
            return "YouTube needs a video file attached to the draft"
        return None

    def preview(self, draft, campaign, media):
        return {"steps": [
            {"method": "POST", "url": f"{UPLOAD_URL}?uploadType=resumable&part=snippet,status",
             "headers": self.masked({"Authorization": f"Bearer {self.cfg('YOUTUBE_ACCESS_TOKEN', '')}"}),
             "json": self._metadata(draft)},
            {"method": "PUT", "url": "<Location header>", "file": media.local_path if media else None},
        ]}

    def publish_live(self, draft, campaign, media):
        content = read_bytes(media)
        auth = {"Authorization": f"Bearer {self.cfg('YOUTUBE_ACCESS_TOKEN')}"}
        resp = self.http.request(
            "POST", UPLOAD_URL, params={"uploadType": "resumable", "part": "snippet,status"},
            headers={**auth, "X-Upload-Content-Type": guess_mime(media),
                     "X-Upload-Content-Length": str(len(content))},
            json=self._metadata(draft),
        )
        self.check(resp, ok=(200, 201), what="start resumable upload")
        location = resp.header("location")
        if not location:
            raise PublishError("YouTube returned no resumable upload Location", resp.status)
        up = self.http.request("PUT", location, data=content,
                               headers={**auth, "Content-Type": guess_mime(media)}, timeout=600)
        video_id = (self.check(up, ok=(200, 201), what="video upload") or {}).get("id")
        if not video_id:
            raise PublishError("YouTube upload returned no video id", up.status)
        is_short = any("youtube_short" in w for w in draft.warnings)
        url = f"https://youtube.com/shorts/{video_id}" if is_short else f"https://www.youtube.com/watch?v={video_id}"
        return self.ok(url, video_id, privacy=self.cfg("YOUTUBE_PRIVACY", "private"))
