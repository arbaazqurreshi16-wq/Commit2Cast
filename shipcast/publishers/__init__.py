"""Platform publishing adapters. See ``registry.build_registry``."""

from shipcast.publishers.base import BasePublisher, HttpResponse, PublishError, PublishResult
from shipcast.publishers.registry import (
    PUBLISHER_CLASSES,
    build_registry,
    credential_status,
    get_publisher,
)

__all__ = [
    "BasePublisher", "HttpResponse", "PublishError", "PublishResult",
    "PUBLISHER_CLASSES", "build_registry", "credential_status", "get_publisher",
]
