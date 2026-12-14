"""Hugging Face Hub: commit the draft as README.md (model/Space/dataset card).

Uses the Hub commit endpoint (NDJSON), the same one ``huggingface_hub.create_commit`` calls.
Env: ``HF_TOKEN`` (write token), ``HF_REPO_ID`` (e.g. user/my-model).
Optional ``HF_REPO_TYPE`` (model|space|dataset, default model), ``HF_REVISION`` (default main).
"""

from __future__ import annotations

import base64
import json

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError

HUB = "https://huggingface.co"


class HuggingFacePublisher(BasePublisher):
    platform = Platform.HUGGINGFACE
    required_env = ("HF_TOKEN", "HF_REPO_ID")
    action = "POST /api/{type}s/{repo}/commit/{revision} (README.md)"

    def _url(self) -> str:
        rtype = self.cfg("HF_REPO_TYPE", "model")
        repo = self.cfg("HF_REPO_ID", "<HF_REPO_ID>")
        return f"{HUB}/api/{rtype}s/{repo}/commit/{self.cfg('HF_REVISION', 'main')}"

    def _summary(self, draft) -> str:
        return f"Update card: {draft.title or 'Commit2Cast'}"[:72]

    def preview(self, draft, campaign, media):
        return {"steps": [{"method": "POST", "url": self._url(),
                           "content_type": "application/x-ndjson",
                           "commit": {"summary": self._summary(draft), "files": ["README.md"]},
                           "readme_chars": len(draft.caption)}]}

    def publish_live(self, draft, campaign, media):
        lines = [
            {"key": "header", "value": {"summary": self._summary(draft), "description": ""}},
            {"key": "file", "value": {"path": "README.md", "encoding": "base64",
                                      "content": base64.b64encode(draft.caption.encode()).decode()}},
        ]
        body = "\n".join(json.dumps(x) for x in lines).encode()
        resp = self.http.request("POST", self._url(), data=body,
                                 headers={"Authorization": f"Bearer {self.cfg('HF_TOKEN')}",
                                          "Content-Type": "application/x-ndjson"})
        data = self.check(resp, ok=(200, 201), what="commit README.md") or {}
        rtype = self.cfg("HF_REPO_TYPE", "model")
        prefix = "" if rtype == "model" else f"{rtype}s/"
        repo_url = f"{HUB}/{prefix}{self.cfg('HF_REPO_ID')}"
        commit_url = data.get("commitUrl")
        if not commit_url and not data.get("commitOid"):
            raise PublishError("Hugging Face returned no commit info", resp.status)
        return self.ok(repo_url, data.get("commitOid") or commit_url, commit=commit_url)
