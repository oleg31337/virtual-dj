"""Guards for outbound URLs that a user (or an attacker) can influence.

The LLM card lets the browser hand the server a URL to probe, and the app then
fetches it with httpx — a server-side request forgery primitive the moment the
port is reachable from anywhere but the LAN. The same goes for a URL saved into
``llm.base_url``.

The rule is deliberately narrow: private LAN ranges stay allowed (Ollama lives at
192.168.x.x), while everything an attacker would actually aim at is refused —
non-HTTP schemes (``file://``, ``gopher://``), embedded credentials, and
link-local space (``169.254.0.0/16``), which includes the cloud metadata endpoint
``169.254.169.254``.

This is an allowlist of *shape*, not a network policy: a hostname is not resolved
here (a resolver lookup followed by a second lookup at fetch time is a TOCTOU
race anyway), so hostnames that resolve into link-local space are only caught if
they are the well-known metadata names.
"""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

# Hostnames that are literally the cloud metadata service by name.
_BLOCKED_HOSTS = frozenset({
    "metadata", "metadata.google.internal", "metadata.goog",
    "instance-data", "instance-data.ec2.internal",
})

_ALLOWED_SCHEMES = frozenset({"http", "https"})


class UnsafeURLError(ValueError):
    """The URL must not be fetched by the server."""


def check_outbound_url(url: str) -> str:
    """Return ``url`` unchanged, or raise :class:`UnsafeURLError`.

    Never rewrites the URL: the caller must fetch exactly what it validated.
    """
    raw = (url or "").strip()
    if not raw:
        raise UnsafeURLError("URL is empty")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        raise UnsafeURLError(
            f"only http:// and https:// URLs are allowed (got {parts.scheme or 'none'})")
    if "@" in parts.netloc:
        raise UnsafeURLError("URLs with embedded credentials are not allowed")
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise UnsafeURLError("URL has no host")
    if host in _BLOCKED_HOSTS:
        raise UnsafeURLError("that host is a cloud metadata endpoint")
    if parts.port is not None and not (1 <= parts.port <= 65535):
        raise UnsafeURLError("URL port out of range")

    # IP literals: refuse the address space that exists to be abused.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return raw  # a hostname: allowed (see the module docstring)
    if ip.is_link_local:
        raise UnsafeURLError("link-local addresses are not allowed")
    if ip.is_multicast:
        raise UnsafeURLError("multicast addresses are not allowed")
    if ip.is_unspecified:
        raise UnsafeURLError("address 0.0.0.0 is not a destination")
    return raw
