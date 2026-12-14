"""GitHub: publish the draft as a release (POST /repos/{owner}/{repo}/releases).

Env: ``GITHUB_TOKEN`` (fine-grained token with Contents: read & write).
Repo comes from ``GITHUB_REPO`` (owner/name) or the campaign's ``project_repo_url``.
Tag comes from ``GITHUB_RELEASE_TAG`` or a ``vX.Y[.Z]`` version in the draft title.
Optional ``GITHUB_RELEASE_DRAFT=true`` to create draft releases.
"""

from __future__ import annotations

import re

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError

API = "https://api.github.com"
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:[-+][\w.]+)?\b")
_REPO_RE = re.compile(r"github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/|$)")


class GitHubPublisher(BasePublisher):
    platform = Platform.GITHUB
    required_env = ("GITHUB_TOKEN",)
    action = "POST /repos/{owner}/{repo}/releases"

    def repo(self, campaign) -> str | None:
        if self.cfg("GITHUB_REPO"):
            return self.cfg("GITHUB_REPO")
        url = campaign.project_repo_url if campaign else None
        m = _REPO_RE.search(url or "")
        return f"{m.group(1)}/{m.group(2)}" if m else None

    def tag(self, draft) -> str | None:
        if self.cfg("GITHUB_RELEASE_TAG"):
            return self.cfg("GITHUB_RELEASE_TAG")
        m = _VERSION_RE.search(draft.title or "")
        if not m:
            return None
        tag = m.group(0)
        return tag if tag.startswith("v") else f"v{tag}"

    def _body(self, draft) -> dict:
        return {
            "tag_name": self.tag(draft) or "<GITHUB_RELEASE_TAG>",
            "name": draft.title or self.tag(draft),
            "body": draft.caption,
            "draft": (self.cfg("GITHUB_RELEASE_DRAFT", "false") or "").lower() == "true",
            "prerelease": False,
        }

    def precheck(self, draft, campaign, media):
        if not self.repo(campaign):
            return "GitHub repo unknown: set GITHUB_REPO or the campaign's project_repo_url"
        if not self.tag(draft):
            return "GitHub release tag unknown: set GITHUB_RELEASE_TAG or put vX.Y.Z in the title"
        return None

    def preview(self, draft, campaign, media):
        return {"steps": [{"method": "POST",
                           "url": f"{API}/repos/{self.repo(campaign) or '<owner/repo>'}/releases",
                           "json": self._body(draft)}]}

    def publish_live(self, draft, campaign, media):
        resp = self.http.request(
            "POST", f"{API}/repos/{self.repo(campaign)}/releases",
            headers={"Authorization": f"Bearer {self.cfg('GITHUB_TOKEN')}",
                     "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28"},
            json=self._body(draft),
        )
        data = self.check(resp, ok=(201,), what="create release") or {}
        if not data.get("html_url"):
            raise PublishError("GitHub returned no release URL", resp.status)
        return self.ok(data["html_url"], str(data.get("id")))
