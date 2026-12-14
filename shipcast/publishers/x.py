"""X (Twitter) API v2: optional image upload, then POST /2/tweets.

Env: ``X_USER_ACCESS_TOKEN`` (OAuth 2.0 user-context token with tweet.write, users.read,
media.write scopes). Optional ``X_API_BASE`` (default https://api.x.com).
"""

from __future__ import annotations

import uuid

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError, guess_mime, read_bytes


def multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                f"{value}\r\n").encode()
    for name, (filename, content, ctype) in files.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                f"filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n").encode()
        out += content + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


class XPublisher(BasePublisher):
    platform = Platform.X
    required_env = ("X_USER_ACCESS_TOKEN",)
    action = "POST /2/tweets (with /2/media/upload for an attached image)"

    @property
    def base(self) -> str:
        return (self.cfg("X_API_BASE", "https://api.x.com") or "").rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.cfg('X_USER_ACCESS_TOKEN', '')}"}

    def precheck(self, draft, campaign, media):
        if media is not None and media.media_type == "video":
            return "X video upload (chunked INIT/APPEND/FINALIZE) is not implemented yet; post text-only or attach an image"
        return None

    def preview(self, draft, campaign, media):
        steps = []
        if media is not None and media.media_type == "image":
            steps.append({"method": "POST", "url": f"{self.base}/2/media/upload",
                          "multipart": {"media_category": "tweet_image", "media": media.local_path}})
        body = {"text": self.text_for(draft)}
        if steps:
            body["media"] = {"media_ids": ["<from upload>"]}
        steps.append({"method": "POST", "url": f"{self.base}/2/tweets",
                      "headers": self.masked(self._headers()), "json": body})
        return {"steps": steps}

    def publish_live(self, draft, campaign, media):
        body: dict = {"text": self.text_for(draft)}
        if media is not None and media.media_type == "image":
            payload, ctype = multipart(
                {"media_category": "tweet_image"},
                {"media": (media.local_path.rsplit("/", 1)[-1], read_bytes(media), guess_mime(media))},
            )
            resp = self.http.request("POST", f"{self.base}/2/media/upload",
                                     headers={**self._headers(), "Content-Type": ctype}, data=payload)
            data = self.check(resp, what="media upload") or {}
            media_id = (data.get("data") or {}).get("id") or data.get("media_id_string")
            if not media_id:
                raise PublishError("X media upload returned no media id", resp.status)
            body["media"] = {"media_ids": [str(media_id)]}

        resp = self.http.request("POST", f"{self.base}/2/tweets", headers=self._headers(), json=body)
        data = self.check(resp, ok=(200, 201), what="create post") or {}
        tweet_id = (data.get("data") or {}).get("id")
        if not tweet_id:
            raise PublishError("X returned no post id", resp.status)
        return self.ok(f"https://x.com/i/web/status/{tweet_id}", str(tweet_id))
