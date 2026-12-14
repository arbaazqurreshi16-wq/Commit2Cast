"""Dev.to (Forem) API: POST /api/articles.

Env: ``DEVTO_API_KEY``. Optional ``DEVTO_PUBLISHED`` (true|false, default true).
"""

from __future__ import annotations

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError

API = "https://dev.to/api/articles"


def strip_leading_h1(markdown: str, title: str | None) -> str:
    lines = markdown.lstrip().splitlines()
    if lines and lines[0].startswith("# ") and (title is None or lines[0][2:].strip() == title.strip()):
        return "\n".join(lines[1:]).lstrip("\n")
    return markdown


class DevtoPublisher(BasePublisher):
    platform = Platform.DEVTO
    required_env = ("DEVTO_API_KEY",)
    action = "POST https://dev.to/api/articles"

    def _body(self, draft, campaign) -> dict:
        article = {
            "title": draft.title or (campaign.source_topic if campaign else "Untitled"),
            "body_markdown": strip_leading_h1(draft.caption, draft.title),
            "published": (self.cfg("DEVTO_PUBLISHED", "true") or "").lower() == "true",
            "tags": [t.lstrip("#").lower() for t in draft.hashtags][:4],
        }
        return {"article": article}

    def preview(self, draft, campaign, media):
        return {"steps": [{"method": "POST", "url": API,
                           "headers": self.masked({"api-key": self.cfg("DEVTO_API_KEY", "")}),
                           "json": self._body(draft, campaign)}]}

    def publish_live(self, draft, campaign, media):
        resp = self.http.request("POST", API, json=self._body(draft, campaign),
                                 headers={"api-key": self.cfg("DEVTO_API_KEY"),
                                          "Accept": "application/vnd.forem.api-v1+json"})
        data = self.check(resp, ok=(200, 201), what="create article") or {}
        if not data.get("url"):
            raise PublishError("Dev.to returned no article URL", resp.status)
        return self.ok(data["url"], str(data.get("id")), published=data.get("published"))
