"""Platform -> publisher routing."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from shipcast.models import Platform
from shipcast.publishers.base import BasePublisher, HttpClient
from shipcast.publishers.devto import DevtoPublisher
from shipcast.publishers.github import GitHubPublisher
from shipcast.publishers.hashnode import HashnodePublisher
from shipcast.publishers.huggingface import HuggingFacePublisher
from shipcast.publishers.instagram import InstagramPublisher
from shipcast.publishers.linkedin import LinkedInPublisher
from shipcast.publishers.x import XPublisher
from shipcast.publishers.youtube import YouTubePublisher

PUBLISHER_CLASSES: dict[Platform, type[BasePublisher]] = {
    Platform.LINKEDIN: LinkedInPublisher,
    Platform.X: XPublisher,
    Platform.YOUTUBE: YouTubePublisher,
    Platform.INSTAGRAM: InstagramPublisher,
    Platform.GITHUB: GitHubPublisher,
    Platform.DEVTO: DevtoPublisher,
    Platform.HASHNODE: HashnodePublisher,
    Platform.HUGGINGFACE: HuggingFacePublisher,
}

Registry = dict[Platform, BasePublisher]


def get_publisher(
    platform: Platform | str,
    http: HttpClient | None = None,
    env: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> BasePublisher:
    cls = PUBLISHER_CLASSES[Platform(platform)]
    kwargs = {"http": http, "env": env}
    if sleep is not None:
        kwargs["sleep"] = sleep
    return cls(**kwargs)


def build_registry(
    http: HttpClient | None = None,
    env: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Registry:
    return {p: get_publisher(p, http, env, sleep) for p in PUBLISHER_CLASSES}


def credential_status(env: Mapping[str, str] | None = None) -> dict[str, dict]:
    """Which platforms can publish live right now (never returns secret values)."""
    out = {}
    for p, pub in build_registry(env=env).items():
        missing = pub.missing_credentials()
        out[p.value] = {"live_ready": not missing, "missing": missing,
                        "required": list(pub.required_env), "action": pub.action}
    return out
