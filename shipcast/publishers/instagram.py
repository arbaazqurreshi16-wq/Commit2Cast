"""Instagram Graph API: create a media container, wait for it, then media_publish.

Env: ``INSTAGRAM_ACCESS_TOKEN``, ``INSTAGRAM_USER_ID`` (IG professional account id).
Optional ``INSTAGRAM_GRAPH_HOST`` (default graph.facebook.com; use graph.instagram.com for
"Instagram API with Instagram Login"), ``INSTAGRAM_API_VERSION`` (default below).

Meta fetches the media itself, so ``MediaItem.public_url`` must be a public HTTPS URL of the
(staged) JPEG or MP4. Upload ``media_staging/`` files to a bucket/CDN first.
"""

from __future__ import annotations

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError

DEFAULT_VERSION = "v23.0"


class InstagramPublisher(BasePublisher):
    platform = Platform.INSTAGRAM
    required_env = ("INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_USER_ID")
    action = "POST /{ig-user}/media (container) -> poll status -> POST /{ig-user}/media_publish"
    poll_attempts = 30
    poll_interval = 5.0

    @property
    def base(self) -> str:
        host = self.cfg("INSTAGRAM_GRAPH_HOST", "graph.facebook.com")
        return f"https://{host}/{self.cfg('INSTAGRAM_API_VERSION', DEFAULT_VERSION)}"

    def _container_params(self, draft, media) -> dict:
        params = {"caption": self.text_for(draft)}
        url = media.public_url if media else None
        if media is not None and media.media_type == "video":
            params.update(media_type="REELS", video_url=url or "<public HTTPS URL required>")
        else:
            params["image_url"] = url or "<public HTTPS URL required>"
        return params

    def precheck(self, draft, campaign, media):
        if media is None or media.media_type not in ("image", "video"):
            return "Instagram needs an image or video attached to the draft"
        if not (media.public_url or "").startswith("https://"):
            staged = media.local_path
            return (f"Instagram needs a public HTTPS URL for the media; upload {staged} "
                    "(from media_staging/) to public storage and set MediaItem.public_url")
        return None

    def preview(self, draft, campaign, media):
        user = self.cfg("INSTAGRAM_USER_ID", "<INSTAGRAM_USER_ID>")
        notes = []
        if media is None or not (media.public_url or "").startswith("https://"):
            notes.append("staging notice: set a public HTTPS public_url before a live publish")
        return {"steps": [
            {"method": "POST", "url": f"{self.base}/{user}/media", "params": self._container_params(draft, media)},
            {"method": "GET", "url": f"{self.base}/<container_id>", "params": {"fields": "status_code"},
             "note": "poll until FINISHED (videos)"},
            {"method": "POST", "url": f"{self.base}/{user}/media_publish", "params": {"creation_id": "<container_id>"}},
        ], "notes": notes}

    def publish_live(self, draft, campaign, media):
        token = self.cfg("INSTAGRAM_ACCESS_TOKEN")
        user = self.cfg("INSTAGRAM_USER_ID")
        resp = self.http.request("POST", f"{self.base}/{user}/media",
                                 params={**self._container_params(draft, media), "access_token": token})
        container = (self.check(resp, what="create container") or {}).get("id")
        if not container:
            raise PublishError("Instagram returned no container id", resp.status)

        for _ in range(self.poll_attempts):
            st = self.http.request("GET", f"{self.base}/{container}",
                                   params={"fields": "status_code", "access_token": token})
            code = (self.check(st, what="container status") or {}).get("status_code")
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise PublishError(f"Instagram container {container} status {code}", st.status)
            self.sleep(self.poll_interval)
        else:
            raise PublishError(f"Instagram container {container} not ready after polling")

        pub = self.http.request("POST", f"{self.base}/{user}/media_publish",
                                params={"creation_id": container, "access_token": token})
        media_id = (self.check(pub, what="media_publish") or {}).get("id")
        if not media_id:
            raise PublishError("Instagram media_publish returned no id", pub.status)
        link = self.http.request("GET", f"{self.base}/{media_id}",
                                 params={"fields": "permalink", "access_token": token})
        permalink = (link.json() or {}).get("permalink") if link.status == 200 else None
        return self.ok(permalink, str(media_id), container=container)
