"""Hashnode GraphQL API: publishPost mutation.

Env: ``HASHNODE_TOKEN`` (personal access token), ``HASHNODE_PUBLICATION_ID``.
"""

from __future__ import annotations

import re

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError
from shipcast.publishers.devto import strip_leading_h1

API = "https://gql.hashnode.com"
MUTATION = """mutation PublishPost($input: PublishPostInput!) {
  publishPost(input: $input) { post { id slug url } }
}"""


def _slug(tag: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", tag.lstrip("#").lower()).strip("-")


class HashnodePublisher(BasePublisher):
    platform = Platform.HASHNODE
    required_env = ("HASHNODE_TOKEN", "HASHNODE_PUBLICATION_ID")
    action = "GraphQL publishPost"

    def _payload(self, draft, campaign) -> dict:
        tags = [{"slug": _slug(t), "name": t.lstrip("#")} for t in draft.hashtags if _slug(t)][:5]
        return {"query": MUTATION, "variables": {"input": {
            "title": draft.title or (campaign.source_topic if campaign else "Untitled"),
            "contentMarkdown": strip_leading_h1(draft.caption, draft.title),
            "publicationId": self.cfg("HASHNODE_PUBLICATION_ID", "<HASHNODE_PUBLICATION_ID>"),
            "tags": tags,
        }}}

    def preview(self, draft, campaign, media):
        return {"steps": [{"method": "POST", "url": API, "json": self._payload(draft, campaign)}]}

    def publish_live(self, draft, campaign, media):
        resp = self.http.request("POST", API, json=self._payload(draft, campaign),
                                 headers={"Authorization": self.cfg("HASHNODE_TOKEN")})
        data = self.check(resp, ok=(200,), what="publishPost") or {}
        if data.get("errors"):
            msg = "; ".join(e.get("message", "?") for e in data["errors"])[:300]
            raise PublishError(f"hashnode publishPost failed: {msg}", resp.status)
        post = (((data.get("data") or {}).get("publishPost") or {}).get("post")) or {}
        if not post.get("url"):
            raise PublishError("Hashnode returned no post URL", resp.status)
        return self.ok(post["url"], post.get("id"))
