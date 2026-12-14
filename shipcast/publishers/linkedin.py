"""LinkedIn Posts API (versioned REST): optional Images API upload, then POST /rest/posts.

Env: ``LINKEDIN_ACCESS_TOKEN`` (w_member_social or w_organization_social),
``LINKEDIN_AUTHOR_URN`` (urn:li:person:... or urn:li:organization:...).
Optional ``LINKEDIN_VERSION`` (YYYYMM, default below; LinkedIn retires versions after ~1 year).
"""

from __future__ import annotations

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, PublishError, guess_mime, read_bytes

API = "https://api.linkedin.com/rest"
DEFAULT_VERSION = "202511"


class LinkedInPublisher(BasePublisher):
    platform = Platform.LINKEDIN
    required_env = ("LINKEDIN_ACCESS_TOKEN", "LINKEDIN_AUTHOR_URN")
    action = "POST /rest/posts (with /rest/images?action=initializeUpload for an image)"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.cfg('LINKEDIN_ACCESS_TOKEN', '')}",
            "LinkedIn-Version": self.cfg("LINKEDIN_VERSION", DEFAULT_VERSION) or DEFAULT_VERSION,
            "X-Restli-Protocol-Version": "2.0.0",
        }

    def _post_body(self, draft, image_urn: str | None) -> dict:
        body = {
            "author": self.cfg("LINKEDIN_AUTHOR_URN", "<LINKEDIN_AUTHOR_URN>"),
            "commentary": self.text_for(draft),
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [],
                             "thirdPartyDistributionChannels": []},
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        if image_urn:
            body["content"] = {"media": {"id": image_urn, "title": draft.title or ""}}
        return body

    def precheck(self, draft, campaign, media):
        if media is not None and media.media_type != "image":
            return "LinkedIn video/document upload is not implemented yet; attach an image or post text-only"
        return None

    def preview(self, draft, campaign, media):
        steps = []
        if media is not None and media.media_type == "image":
            steps += [
                {"method": "POST", "url": f"{API}/images?action=initializeUpload",
                 "json": {"initializeUploadRequest": {"owner": self.cfg("LINKEDIN_AUTHOR_URN", "<author>")}}},
                {"method": "PUT", "url": "<uploadUrl>", "file": media.local_path},
            ]
        steps.append({"method": "POST", "url": f"{API}/posts", "headers": self.masked(self._headers()),
                      "json": self._post_body(draft, "<image urn>" if steps else None)})
        return {"steps": steps}

    def publish_live(self, draft, campaign, media):
        image_urn = None
        if media is not None and media.media_type == "image":
            resp = self.http.request(
                "POST", f"{API}/images", params={"action": "initializeUpload"},
                headers=self._headers(),
                json={"initializeUploadRequest": {"owner": self.cfg("LINKEDIN_AUTHOR_URN")}},
            )
            value = (self.check(resp, what="image initializeUpload") or {}).get("value") or {}
            upload_url, image_urn = value.get("uploadUrl"), value.get("image")
            if not upload_url or not image_urn:
                raise PublishError("LinkedIn initializeUpload returned no uploadUrl/image", resp.status)
            up = self.http.request("PUT", upload_url, data=read_bytes(media),
                                   headers={"Authorization": self._headers()["Authorization"],
                                            "Content-Type": guess_mime(media)})
            self.check(up, ok=(200, 201), what="image upload")

        resp = self.http.request("POST", f"{API}/posts", headers=self._headers(),
                                 json=self._post_body(draft, image_urn))
        self.check(resp, ok=(201,), what="create post")
        urn = resp.header("x-restli-id") or resp.header("x-linkedin-id")
        if not urn:
            raise PublishError("LinkedIn returned no post URN (x-restli-id header)", resp.status)
        return self.ok(f"https://www.linkedin.com/feed/update/{urn}/", urn)
