"""Optional HTTP authentication for the control surface.

The station's *audio* is public on purpose — Winamp/VLC/Sonos pull the Icecast
mount and the browser player pulls ``/stream.mp3`` — but the control API is not
audio: it rewrites the config, rescans the library, spends LLM/TTS work and hands
out the machine's settings. Anyone who can reach the port could otherwise do all
of that, which matters as soon as the streaming URL is exposed to the internet.

So: one switch, off by default (the LAN-only behaviour this station shipped with).

    VDJ_AUTH_PASSWORD=...      # set it and the control surface needs credentials
    VDJ_AUTH_USER=admin        # optional, defaults to "admin"

When it is set, everything requires HTTP Basic credentials except a small
allowlist (``PUBLIC_PATHS``): the audio stream and the health probe. A browser
asks for the password once per origin and then sends it on every request —
including ``<audio>`` loads and the WebSocket handshake — so the UI keeps
working unchanged. Scripts can use ``Authorization: Bearer <password>`` instead.

``app/server.py`` installs :func:`enforce` as HTTP middleware and calls
:func:`authorized` from the WebSocket handshake; nothing else needs to know.
"""

from __future__ import annotations

import base64
import binascii
import logging
import secrets
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

from . import config

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastapi import Request

log = logging.getLogger(__name__)

REALM = "Virtual DJ"

# Reachable without credentials even when auth is on: the audio (that is the
# point of the station) and a health probe for monitoring. Everything else —
# the UI, /static, every /api route, the WebSocket — is behind the password.
PUBLIC_PATHS = frozenset({
    "/stream.mp3",
    "/api/health",
})

# Brute-force friction. A LAN station with a decent password does not need this,
# but an exposed port gets scanned constantly and every 401 is a cheap guess.
_FAIL_WINDOW_S = 60.0
_FAIL_MAX = 20
# The wider budget for the connecting peer itself (see _client_keys): a shared
# reverse proxy must not lock everyone out after one attacker's 20 guesses.
_PEER_FAIL_MAX = 100
_throttle_lock = threading.Lock()
_failures: dict[str, deque[float]] = {}


def password() -> str:
    """The configured password, or '' when authentication is off."""
    return config.env_str("VDJ_AUTH_PASSWORD", "")


def username() -> str:
    return config.env_str("VDJ_AUTH_USER", "admin") or "admin"


def enabled() -> bool:
    return bool(password())


def _client_keys(request: "Request") -> tuple[str, str]:
    """The two throttle buckets for a request: per peer, and per forwarded hop.

    ``X-Forwarded-For`` is attacker-supplied, so keying ONLY on it let an
    attacker dodge the throttle by rotating the header — the one thing the
    throttle exists for. Keying only on the peer would let anyone behind the
    same reverse proxy lock the owner out. So both are checked: the hop gets the
    tight budget (_FAIL_MAX) and the peer connection a wider one.
    """
    client = getattr(request, "client", None)
    peer = getattr(client, "host", None) or "?"
    forwarded = request.headers.get("x-forwarded-for", "")
    hop = forwarded.split(",")[0].strip() if forwarded else ""
    return (peer, f"{peer}|{hop}" if hop else peer)


def ws_key(ws) -> tuple[str, str]:
    """Throttle buckets for a WebSocket handshake (same policy as HTTP)."""
    client = getattr(ws, "client", None)
    peer = getattr(client, "host", None) or "?"
    return (peer, peer)


def _too_many_failures(key: str, limit: int = _FAIL_MAX) -> bool:
    now = time.monotonic()
    with _throttle_lock:
        bucket = _failures.get(key)
        if not bucket:
            return False
        while bucket and now - bucket[0] > _FAIL_WINDOW_S:
            bucket.popleft()
        if not bucket:
            _failures.pop(key, None)
            return False
        return len(bucket) >= limit


def _note_failure(key: str) -> None:
    now = time.monotonic()
    with _throttle_lock:
        bucket = _failures.setdefault(key, deque())
        bucket.append(now)
        # Keep the dict from growing without bound on a noisy internet.
        if len(_failures) > 2048:
            for stale in [k for k, v in _failures.items()
                          if not v or now - v[-1] > _FAIL_WINDOW_S]:
                _failures.pop(stale, None)


def reset_throttle() -> None:
    """Forget recorded failures (tests, and an operator who locked themselves out)."""
    with _throttle_lock:
        _failures.clear()


def _password_matches(candidate: str) -> bool:
    # Constant-time: a plain == leaks the shared prefix length over the network.
    # Compared as BYTES: compare_digest raises TypeError on a non-ASCII str, so
    # one non-ASCII guess used to be a 500 (and skipped the failure counter), and
    # a non-ASCII password locked the whole control surface out.
    return secrets.compare_digest(candidate.encode("utf-8"),
                                  password().encode("utf-8"))


def _basic_candidate(header: str) -> str | None:
    """Pull the password out of ``Basic user:pass``."""
    try:
        raw = base64.b64decode(header.split(" ", 1)[1].strip(), validate=True)
        decoded = raw.decode("utf-8", "replace")
    except (IndexError, binascii.Error, ValueError):
        return None
    # Only the password is checked: one shared secret, so a browser holding a
    # stale cached username cannot lock the UI out.
    _user, _, secret = decoded.partition(":")
    return secret


def authorize_header(header: str | None) -> bool:
    """True when this ``Authorization`` header carries valid credentials."""
    if not header:
        return False
    scheme, _, rest = header.partition(" ")
    scheme = scheme.lower()
    if scheme == "basic":
        candidate = _basic_candidate(header)
        return candidate is not None and _password_matches(candidate)
    if scheme == "bearer":
        return _password_matches(rest.strip())
    return False


def authorized(request: "Request") -> bool:
    """Credentials check for a plain HTTP request (no throttling side effects)."""
    return authorize_header(request.headers.get("authorization"))


def is_public(path: str) -> bool:
    return path in PUBLIC_PATHS


def _unauthorized(message: str = "authentication required"):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {"detail": message},
        status_code=401,
        headers={"WWW-Authenticate": f'Basic realm="{REALM}", charset="UTF-8"'},
    )


async def enforce(request: "Request", call_next):
    """HTTP middleware body: gate everything that is not public audio/health."""
    if not enabled() or is_public(request.url.path):
        return await call_next(request)

    keys = _client_keys(request)
    if any(_too_many_failures(key, limit) for key, limit in
           zip(keys, (_FAIL_MAX, _PEER_FAIL_MAX))):
        from fastapi.responses import JSONResponse

        return JSONResponse(
            {"detail": "too many failed authentication attempts"},
            status_code=429,
            headers={"Retry-After": str(int(_FAIL_WINDOW_S))},
        )

    if authorized(request):
        return await call_next(request)

    for key in set(keys):
        _note_failure(key)
    log.warning("rejected unauthenticated %s %s from %s",
                request.method, request.url.path, keys[1])
    return _unauthorized()
