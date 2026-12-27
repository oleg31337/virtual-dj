"""FastAPI application: stream endpoint, REST control API, live WebSocket."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, dj, library, netguard, websearch, ai_meta, tts_client
from . import auth
from . import icecast as icecast_mod
from . import icecast_server as icecast_server_mod
from . import listeners
from . import loudness
from . import maintenance
from .scheduler import SCHEDULER
from .stream import BROADCASTER

log = logging.getLogger(__name__)

_ws_clients: set[WebSocket] = set()
_loop: asyncio.AbstractEventLoop | None = None

# Ceiling for any endpoint that can return "the whole library" in one response.
_MAX_ROWS = 1000
# A spoken line is a couple of sentences; anything longer is either a mistake or
# an attempt to make the server synthesize a novel (the TTS render is expensive).
_MAX_PREVIEW_CHARS = 2000
# Icecast restarts disconnect every external player for a moment; don't let a
# script (or a stuck button) do it in a loop.
_ICECAST_RESTART_COOLDOWN_S = 20.0
_icecast_restart_lock = threading.Lock()
_icecast_last_restart = 0.0


def _push_state(state: dict[str, Any]) -> None:
    """Called from broadcaster threads; hop onto the event loop to fan out."""
    if _loop is None or _loop.is_closed():
        return
    try:
        asyncio.run_coroutine_threadsafe(_broadcast_ws(state), _loop)
    except RuntimeError:
        pass


async def _broadcast_ws(state: dict[str, Any]) -> None:
    payload = {"type": "state", "data": state}
    dead = []
    for ws in list(_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.discard(ws)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    config.ensure_dirs()
    db.init_db()

    stats = library.library_stats()
    if stats["total"] == 0:
        log.info("library empty, starting initial scan")
        library.scan_in_background()

    SCHEDULER.ensure_filled(10)
    SCHEDULER.start()
    BROADCASTER.on_change(_push_state)
    BROADCASTER.start()
    # Presence: pause the station when nobody is listening (web or Icecast) and
    # resume when somebody connects. Started after the broadcaster so the first
    # decision already has a live listener count.
    listeners.start_watcher(BROADCASTER)
    # Managed Icecast server (bundled) must be up before the pusher feeds it.
    icecast_server_mod.SERVER.start()
    icecast_mod.PUSHER.start()
    # Drain the loudness queue in the background at low priority. New files
    # added by a scan re-trigger it; switching it off here is harmless.
    loudness.autostart()
    # Housekeeping: prune the DJ audio cache and stale partial writes on boot,
    # then on an interval, so temporary data never accumulates behind the user's
    # back (see app/maintenance.py).
    maintenance.MAINTAINER.start()
    try:
        yield
    finally:
        maintenance.MAINTAINER.stop()
        loudness.ANALYZER.stop(timeout_s=3.0)
        if listeners.WATCHER is not None:
            listeners.WATCHER.stop()
        icecast_mod.PUSHER.stop()
        icecast_server_mod.SERVER.stop()
        BROADCASTER.stop()
        SCHEDULER.stop()


app = FastAPI(title="Virtual DJ", version="1.0.0", lifespan=lifespan)


# --- access control + response headers -------------------------------------
#
# The audio is meant to be public (that is the station); the control API is not.
# `auth` gates everything outside its small public allowlist when a password is
# configured, and adds brute-force friction. Unset password = no change from the
# LAN-only behaviour this app shipped with.

_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "media-src 'self' blob:; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)


def _with_security_headers(response: Response) -> Response:
    headers = response.headers
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "no-referrer")
    headers.setdefault("Permissions-Policy",
                       "geolocation=(), microphone=(), camera=()")
    # Only HTML can execute anything; the stream and JSON responses skip CSP so a
    # player's media request is never touched by a document policy.
    ctype = headers.get("content-type", "")
    if ctype.startswith("text/html"):
        headers.setdefault("Content-Security-Policy", _CSP)
    return response


_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@app.middleware("http")
async def _guard(request: Request, call_next):
    # CSRF: a page on any other site can POST here with `mode: "no-cors"` and no
    # preflight (a bodyless POST is a "simple" request), which used to be enough
    # to pause the station or rewrite the config. Browsers label the origin of
    # every request in Sec-Fetch-Site; non-browser clients (curl, players) send
    # no such header and are unaffected.
    if (request.method in _MUTATING_METHODS
            and request.headers.get("sec-fetch-site") == "cross-site"):
        return _with_security_headers(JSONResponse(
            {"detail": "cross-site state changes are not allowed"}, status_code=403))
    response = await auth.enforce(request, call_next)
    return _with_security_headers(response)



# --- stream ----------------------------------------------------------------
#
# IMPORTANT (worked out under test): this endpoint must NOT return a Starlette
# StreamingResponse. Starlette races the response body against a background
# disconnect-watcher that treats a client that is connected-but-idle (the
# normal state for a live radio listener who is not sending requests) as
# "disconnected" and cancels the generator after the first chunk. The raw
# ASGI path below yields the same MP3 bytes with none of that behaviour; a
# healthy listener keeps the connection until it truly goes away.

class _RawStreamResponse(Response):
    """ASGI response that sends chunks directly, with no disconnect-watcher.

    Starlette's StreamingResponse races the body against a background watcher
    that cancels healthy-but-idle listeners; this class avoids that entirely.

    The broadcaster already paces the MP3 at real time (with a multi-second
    cushion in each listener's queue), so the job here is simply to relay
    whatever audio is buffered, promptly and continuously, in modest chunks.
    We deliberately do NOT wait to coalesce a large blob: a 1-second clump
    followed by a 1-second silence is exactly what makes small-buffer players
    (Winamp, VLC) underrun and "chop". Relaying steadily keeps the client's
    jitter buffer full.
    """

    def __init__(self, listener, station: str, bitrate: int):
        self.listener = listener
        self.station = station
        self.bitrate = bitrate
        super().__init__(media_type="audio/mpeg")

    async def __call__(self, scope, receive, send):
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"audio/mpeg"),
                (b"cache-control", b"no-cache, no-store"),
                (b"pragma", b"no-cache"),
                (b"icy-name", self.station.encode("latin-1", "replace")),
                (b"icy-genre", b"Various"),
                (b"icy-br", str(self.bitrate).encode()),
                (b"icy-pub", b"0"),
                (b"accept-ranges", b"none"),
            ],
        })

        # Watch the receive channel for a *real* http.disconnect message (the
        # client is gone or went away). This is the correct way to notice
        # disconnects: Starlette's alternative — polling is_disconnected() from
        # the body loop — fires on any idle receive channel, which is the normal
        # state for a live listener, and kills healthy connections.
        async def disconnect_watcher():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return

        loop = asyncio.get_running_loop()
        watcher = asyncio.create_task(disconnect_watcher())
        try:
            # Relay buffered audio continuously in modest chunks. The
            # broadcaster's real-time pacing + cushion means data is almost
            # always available, so this loop drains it as fast as it arrives
            # with no artificial waits -- a smooth real-time trickle.
            while not watcher.done():
                chunk = await loop.run_in_executor(None, _get_chunk, self.listener)
                if chunk is None:
                    continue
                if chunk == b"":
                    break
                await send({"type": "http.response.body", "body": chunk,
                            "more_body": True})
            # Terminate the body properly. Every frame above says more_body=True,
            # so without this final one the response never completes when the
            # server is the one ending it (listener closed, broadcaster stopped)
            # and uvicorn logs an unfinished-response warning.
            await send({"type": "http.response.body", "body": b"",
                        "more_body": False})
        except asyncio.CancelledError:
            # Server is shutting down (e.g. `docker stop`) while a listener is
            # connected, or the client vanished mid-stream. Stop streaming
            # quietly instead of letting uvicorn log a CancelledError traceback.
            pass
        finally:
            watcher.cancel()
            BROADCASTER.remove_listener(self.listener)


def _get_chunk(listener) -> bytes | None:
    """Return buffered audio promptly, in modest chunks.

    Returns bytes to send, ``None`` if nothing is buffered yet (caller retries
    without emitting a body frame), or ``b""`` when the listener is closing.
    Does NOT wait to accumulate a large blob -- steady, continuous delivery is
    what keeps weak-buffer players (Winamp/VLC) from stuttering.
    """
    import queue as _q

    try:
        # Return one modest chunk as soon as it's available. The broadcaster
        # keeps a multi-second cushion in the queue, so in steady state there
        # is almost always an item ready -- we relay it immediately and let
        # the next call fetch the next one, producing a smooth real-time
        # trickle rather than periodic 1-second clumps.
        item = listener.queue.get(timeout=0.05)
    except _q.Empty:
        return None
    if item is None:
        return b""
    return item


@app.get("/stream.mp3", response_class=_RawStreamResponse)
async def stream_mp3(request: Request):
    """Infinite MP3 stream. Compatible with VLC, Winamp, Sonos, browsers.

    ``?internal=1`` is the app's own Icecast relay reading this stream: it gets
    the same audio but is not counted as somebody listening (see
    app/listeners.py — presence drives the auto-pause). The flag is honoured
    ONLY for loopback clients: otherwise a remote listener could pass it, stay
    invisible to the presence watcher (the station keeps encoding to an empty
    room) and dodge the listener ceiling below.
    """
    client_host = getattr(request.client, "host", "") or ""
    internal = bool(request.query_params.get("internal")) and client_host in (
        "127.0.0.1", "::1", "localhost")

    if not internal and not BROADCASTER.under_limit(
            int(config.number("stream.max_listeners", 100, 0))):
        raise HTTPException(
            status_code=503,
            detail="the station has reached its listener limit",
            headers={"Retry-After": "60"},
        )

    listener = BROADCASTER.add_listener(audience=not internal)
    return _RawStreamResponse(
        listener,
        config.get("stream.station_name", "Virtual DJ"),
        # Tolerant read: this is the icy-br header, and a junk "128k" here used
        # to 500 every stream request (the broadcaster itself is fine).
        int(config.number("stream.bitrate_kbps", 128, 8, 320)),
    )


# --- status ----------------------------------------------------------------

@app.get("/api/library")
def api_library():
    """Library stats consumed by the web UI's Library panel."""
    return {"library": library.library_stats()}


@app.get("/api/status")
def api_status():
    return {
        "now_playing": BROADCASTER.state(),
        "library": library.library_stats(),
        "scan": library.STATUS.snapshot(),
        "loudness": loudness.ANALYZER.status(),
        # redacted(): this payload embeds the whole config, and GET /api/status is
        # as reachable as anything else on the port (the Icecast passwords live in
        # that dict).
        "config": config.redacted(),
    }


@app.get("/api/health")
def api_health():
    return {
        "llm": dj.llm_health(),
        "tts": dj.tts_health(),
        "websearch": websearch.health(),
        "ai": ai_meta.health(),
        "library": library.library_stats(),
        "broadcaster": BROADCASTER.state(),
    }


@app.get("/api/programs")
def api_programs():
    """The program rotation: the themes the queue groups into, biggest first.

    Returns the SAME list the scheduler builds from (``library.program_selection``)
    so the checkboxes in the Programs card are authoritative — plus the coverage
    numbers behind the card's summary line, which make the effect of the
    ``playback.program.limit`` cutoff visible.
    """
    strategy = str(config.get("playback.program.strategy", "genre"))
    if strategy not in ("genre", "artist", "decade"):
        strategy = "genre"  # "language" was removed; degrade to genre.
    size = max(2, int(config.get("playback.program.size", 6) or 6))
    limit = max(1, int(config.get("playback.program.limit", 20) or 20))
    sel = library.program_selection(strategy, size, limit)
    disabled = set(library.disabled_programs(strategy))
    max_consec = max(1, int(config.get("playback.program.max_consecutive_artist", 2) or 2))
    key = strategy if strategy in ("genre", "artist") else "decade"
    value_of = library.norm_theme_value
    themes = []
    for t in sel["candidates"]:
        value = value_of(strategy, t.get(key))
        themes.append({
            key: value,
            "label": f"{value}s" if strategy == "decade" else value,
            "n": t.get("n", 0),
            # How long this theme's program runs (scales with its track count,
            # capped by max_consecutive_artist for artist themes).
            "program_size": t.get("program_size"),
            "disabled": value in disabled,
        })
    return {
        "strategy": strategy,
        "size": size,
        "limit": limit,
        "max_consecutive_artist": max_consec,
        # Honest rule reporting: an artist/genre selection with too few bands to
        # rotate through cannot honour the no-long-runs cap, and the queue builder
        # relaxes it rather than going silent. The card says so instead of stating
        # a rule the queue will break (see library.cap_is_enforceable).
        "cap_enforceable": library.cap_is_enforceable(max_consec),
        "repeat_window": library.repeat_window(),
        # The artist-spacing rule and what the queue actually managed: the card
        # must not promise "no artist twice within N tracks" when the selected
        # pool has fewer artists than that, and must say when it had to give way.
        "artist_gap": library.artist_gap(),
        "gap_enforceable": library.gap_is_enforceable(),
        "gap_breaks": SCHEDULER.gap_breaks(),
        "min_size": sel.get("min_size", library.program_min_size()),
        "eligible": sel["eligible"],
        "themes": themes,
        "selected": sum(1 for t in themes if not t["disabled"]),
        "selected_tracks": sel["selected_tracks"],
        "candidate_tracks": sel["candidate_tracks"],
        "available_tracks": sel["available_tracks"],
        "library_tracks": sel["library_tracks"],
        "disabled": {s: library.disabled_programs(s)
                     for s in ("genre", "artist", "decade")},
    }


@app.get("/api/icecast/status")
def api_icecast_status():
    """Live Icecast mount info (listener count, connected) for the web UI.

    Icecast's own status endpoint isn't CORS-reachable from the browser, so the
    app proxies it server-side. ``app/listeners.py`` owns the fetch, because the
    presence watcher needs exactly the same answer. ``known`` is false when
    Icecast could not be asked at all — that is NOT the same as "no listeners",
    and the watcher keeps playing in that case.
    """
    if not config.get("icecast.enabled", False):
        return {"enabled": False}
    return listeners.icecast_status()


@app.post("/api/icecast/restart")
def api_icecast_restart():
    """Restart the managed Icecast server + pusher with the current config.

    Used by the web UI's Streaming card "Apply" button after the user changes
    the Icecast port / mount / hostname. The managed server re-renders
    icecast.xml (new port) and rebinds; the pusher reconnects to the new port.
    No-op (returns started=False) when Icecast delivery is disabled.

    A restart SIGTERMs the daemon and reconnects the relay, which disconnects
    every external player for a moment. A hammered or scripted endpoint would
    therefore make the public stream unusable, so consecutive restarts are
    rate-limited; the caller is told it was skipped rather than lied to.
    """
    if not config.get("icecast.enabled", False):
        return {"ok": True, "started": False, "note": "icecast disabled"}
    global _icecast_last_restart
    with _icecast_restart_lock:
        now = time.monotonic()
        if now - _icecast_last_restart < _ICECAST_RESTART_COOLDOWN_S:
            return {"ok": True, "started": False,
                    "note": "restarted moments ago — cooling down"}
        _icecast_last_restart = now
    # Ensure the supervisor thread is running (it launches from latest config
    # if Icecast was just enabled at runtime), then restart the daemon so a
    # changed port/mount takes effect.
    icecast_server_mod.SERVER.start()
    icecast_server_mod.SERVER.restart()
    # Reconnect the pusher to the (possibly new) port/host.
    icecast_mod.PUSHER.stop()
    icecast_mod.PUSHER.start()
    return {"ok": True, "started": True}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    # The handshake is a plain HTTP request, so the browser attaches the Basic
    # credentials it already cached for this origin; scripts can pass ?token=.
    # Without this, the live state (now playing, queue, library counts) would
    # stay readable even with a password configured.
    if auth.enabled():
        header_ok = auth.authorize_header(ws.headers.get("authorization"))
        token = ws.query_params.get("token", "")
        if not (header_ok or (token and auth.authorize_header(f"Bearer {token}"))):
            await ws.close(code=1008)  # policy violation
            return
    await ws.accept()
    _ws_clients.add(ws)
    try:
        await ws.send_json({"type": "state", "data": BROADCASTER.state()})
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=5.0)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "state", "data": BROADCASTER.state()})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - never let one socket kill the app
        # Logged: a UI that stops updating used to leave nothing in the log at
        # all (a state()/serialisation bug looked exactly like a dead client).
        log.debug("websocket client dropped: %s: %s", type(exc).__name__, exc)
    finally:
        _ws_clients.discard(ws)


# --- library ---------------------------------------------------------------

class ScanRequest(BaseModel):
    music_dir: str | None = None
    full: bool = False
    use_web: bool | None = None


# Directories a scan must never walk: a scan REMOVES rows for files that are no
# longer under the root it scanned, so a stray "/" or a pseudo-filesystem would
# rescope (and empty) the library in one request.
_BLOCKED_SCAN_ROOTS = frozenset({
    "/", "/proc", "/sys", "/dev", "/run", "/etc", "/boot", "/root", "/usr",
})


def _require_scan_dir(path: str) -> str:
    """Validate a scan target; returns the resolved path or raises 400."""
    raw = (path or "").strip()
    if not raw:
        raise HTTPException(400, "no music folder given")
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(400, f"music folder {raw!r} is not reachable: {exc}") from exc
    if not resolved.is_dir():
        raise HTTPException(400, f"music folder {raw!r} is not a directory")
    if str(resolved) in _BLOCKED_SCAN_ROOTS:
        raise HTTPException(400, f"refusing to scan {resolved}: that is a system path")
    return str(resolved)


@app.post("/api/library/scan")
def api_scan(req: ScanRequest):
    if req.music_dir:
        _require_scan_dir(req.music_dir)
        config.save_config({"music_dir": req.music_dir})
    return library.scan_in_background(req.music_dir, req.full, req.use_web)


@app.get("/api/library/scan")
def api_scan_status():
    return library.STATUS.snapshot()


# --- loudness (volume normalization) ---------------------------------------

class LoudnessRequest(BaseModel):
    workers: int | None = None


@app.get("/api/loudness/status")
def api_loudness_status():
    return loudness.ANALYZER.status()


@app.post("/api/loudness/analyze")
def api_loudness_analyze(req: LoudnessRequest | None = None):
    """Start (or resume) the background measurement pass."""
    return loudness.analyze_in_background(req.workers if req else None)


@app.post("/api/loudness/stop")
def api_loudness_stop():
    return loudness.ANALYZER.stop()


@app.post("/api/loudness/reset")
def api_loudness_reset():
    """Forget every measurement so the next pass re-analyzes the library."""
    loudness.ANALYZER.stop()
    return {"reset": loudness.ANALYZER.reset(),
            "status": loudness.ANALYZER.status()}


@app.get("/api/library/genres")
def api_genres():
    return library.list_genres()


@app.get("/api/library/decades")
def api_decades():
    """Decade chips for the Genres/decades card, newest first.

    Same shape as `/api/library/genres`: `{"decade": 1990, "n": 1234}` plus the
    selection summary (how many tracks the selection covers, and how many have
    no usable year — those cannot match a decade and the card says so).
    """
    return {
        "decades": library.list_decades(),
        **library.decade_selection(),
    }


@app.get("/api/library/artists")
def api_artists(limit: int = 500):
    """Artist choices for the queue's artist filter (biggest first)."""
    return {"artists": library.list_artists(limit)}


@app.get("/api/library/tracks")
def api_tracks(search: str = "", genre: str = "", artist: str = "",
               decade: str = "", decades: str = "",
               limit: int = 200, offset: int = 0):
    """The Library browser's track list, narrowed by the card's selection."""
    def _ints(raw: str) -> list[int]:
        out: list[int] = []
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                out.append(int(chunk))
            except ValueError:
                raise HTTPException(400, f"not a number: {chunk!r}") from None
        return out

    return library.query_tracks(
        search=search,
        genres=[g for g in genre.split(",") if g] or None,
        artists=[a for a in artist.split(",") if a] or None,
        decade=_ints(decade)[0] if decade.strip() else None,
        decades=_ints(decades) or None,
        # A public port must not be able to ask for the whole library in one
        # response (this used to accept any limit, including millions).
        limit=max(1, min(int(limit), _MAX_ROWS)),
        offset=max(0, int(offset)),
    )


# --- queue / transport -----------------------------------------------------

class EnqueueRequest(BaseModel):
    track_ids: list[int] = Field(default_factory=list)
    position: str = "end"
    replace: bool = False


@app.get("/api/queue")
def api_queue(limit: int = 50):
    return SCHEDULER.peek(max(1, min(int(limit), _MAX_ROWS)))


@app.post("/api/queue")
def api_enqueue(req: EnqueueRequest):
    # Bound the request itself: a huge list is a cheap way to burn CPU on
    # per-track lookups, whatever the queue ceiling does with it.
    if len(req.track_ids) > 500:
        raise HTTPException(413, "too many tracks in one request (limit 500)")
    if req.replace:
        added = SCHEDULER.replace(req.track_ids)
    else:
        added = SCHEDULER.enqueue_track_ids(req.track_ids, req.position)
    return {"added": added, "queue": SCHEDULER.peek(50)}


@app.delete("/api/queue/{uid}")
def api_dequeue(uid: int):
    if not SCHEDULER.remove(uid):
        raise HTTPException(404, "queue item not found")
    return {"ok": True, "queue": SCHEDULER.peek(50)}


class MoveRequest(BaseModel):
    index: int


@app.post("/api/queue/{uid}/move")
def api_move(uid: int, req: MoveRequest):
    if not SCHEDULER.move(uid, req.index):
        raise HTTPException(404, "queue item not found")
    return {"ok": True, "queue": SCHEDULER.peek(50)}


@app.post("/api/queue/clear")
def api_queue_clear():
    SCHEDULER.clear()
    SCHEDULER.ensure_filled(10)
    return {"ok": True, "queue": SCHEDULER.peek(50)}


@app.post("/api/transport/skip")
def api_skip():
    BROADCASTER.skip()
    return {"ok": True}


@app.post("/api/transport/pause")
def api_pause():
    BROADCASTER.pause()
    # A manual pause is the user's, never ours to undo (see note_manual_transport).
    if listeners.WATCHER is not None:
        listeners.WATCHER.note_manual_transport()
    return {"ok": True, "paused": True}


@app.post("/api/transport/resume")
def api_resume():
    BROADCASTER.resume()
    # `resumed=True`: the owner's explicit Play outranks the pause-on-empty rule
    # until somebody has actually listened and left again -- otherwise the
    # watcher paused the station again a grace period later and the Resume
    # button looked broken (music for 30 s, then silence).
    if listeners.WATCHER is not None:
        listeners.WATCHER.note_manual_transport(resumed=True)
    return {"ok": True, "paused": False}


# --- config ----------------------------------------------------------------

@app.get("/api/cache")
def api_cache():
    """Temporary-data footprint: what housekeeping keeps and what it just freed."""
    return maintenance.cache_stats()


@app.post("/api/cache/clean")
def api_cache_clean():
    """Sweep now (the "Clean now" button) and report what went."""
    report = maintenance.clean(force=True)
    return {"report": report, "stats": maintenance.cache_stats()}


@app.get("/api/config")
def api_get_config():
    # Secrets (Icecast source/admin passwords) are masked: this endpoint is
    # reachable from whatever host can reach the port, and a leak here is the
    # ability to publish over — or kick — the owner's own mount.
    return config.redacted()


@app.put("/api/config")
async def api_put_config(request: Request):
    patch = await request.json()
    if not isinstance(patch, dict):
        raise HTTPException(400, "config patch must be an object")
    # The UI round-trips what GET /api/config returned, masked secrets included;
    # writing "***" back over a real password would break the relay.
    patch = config.strip_redacted(patch)
    # A base_url is fetched by the server (LLM card), so validate its shape on the
    # way in as well as on the way out — a stored `file://` URL is never OK.
    base_url = (patch.get("llm") or {}).get("base_url")
    if isinstance(base_url, str) and base_url.strip():
        try:
            netguard.check_outbound_url(base_url)
        except netguard.UnsafeURLError as exc:
            raise HTTPException(422, f"llm.base_url rejected: {exc}") from exc
    # A junk scheme would be rendered into the external URL the user copies into
    # a player; accept only the three meaningful values.
    scheme = (patch.get("icecast") or {}).get("public_scheme")
    if scheme not in (None, "", "http", "https"):
        raise HTTPException(422, "icecast.public_scheme must be '', 'http' or 'https'")
    unknown = config.unknown_paths(patch)
    if unknown:
        # Loudly refuse instead of storing a key nothing reads: the UI would show
        # the setting as saved while the app ignored it (a typo'd payload key is
        # invisible otherwise).
        raise HTTPException(422, {
            "error": "unknown config key(s)",
            "unknown": unknown,
            "hint": "check the spelling against GET /api/config",
        })
    updated = config.save_config(patch)
    # A gain is a function of the measurement AND four settings (target,
    # ceiling, max boost, min gain). Re-derive the stored gains when any of them
    # changed: otherwise every already-measured track keeps the gain computed
    # under the old settings while new measurements use the new one, and the
    # library plays at two different levels.
    loud_patch = patch.get("loudness")
    if isinstance(loud_patch, dict):
        if any(key in loud_patch for key in ("target_lufs", "true_peak_ceiling",
                                             "max_boost_db", "min_gain_db",
                                             "enabled")):
            loudness.recompute_gains()
        if "window_seconds" in loud_patch:
            # The analyzed window is part of the measurement id, so every row is
            # queued again; start the pass so the new window actually takes
            # effect instead of waiting for a restart.
            loudness.analyze_in_background()
    # Filter changes should take effect on the next refill. When the program
    # grouping settings change, rebuild the upcoming queue right away so the
    # new theme strategy (genre/artist/decade) is reflected immediately
    # rather than only after the old queue drains.
    if "playback" in patch:
        prog_patch = (patch["playback"] or {}).get("program")
        if prog_patch is not None:
            SCHEDULER.clear()
        SCHEDULER.ensure_filled(10)
    return updated


class LLMModelsRequest(BaseModel):
    base_url: str | None = None


@app.post("/api/llm/models")
def api_llm_models(req: LLMModelsRequest):
    """List models an Ollama instance exposes (for the web UI dropdown).

    Probes ``req.base_url`` if supplied (so the UI can test a URL before
    saving), otherwise the currently configured ``llm.base_url``.
    """
    return dj.list_ollama_models(req.base_url)


class LLMTestRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    prompt: str | None = None


@app.post("/api/llm/test")
def api_llm_test(req: LLMTestRequest):
    """Verify the LLM can actually generate a DJ line (real chat completion).

    Uses the supplied base_url/model (so the UI can test before saving) or the
    configured ones. Returns {"ok", "text", "model", "error"}.
    """
    return dj.test_llm(req.base_url, req.model, req.prompt)



# --- DJ --------------------------------------------------------------------

@app.get("/api/dj/tts")
def api_dj_tts():
    """Everything the DJ card needs about speech, as the service declares it.

    One call, one shape: engine identity, the voices the engine offers (with the
    languages each speaks and whether it is installed), the parameter schema the
    card renders controls from, and the values currently configured. The app
    invents none of it — swapping ``TTS_ENGINE`` changes this payload only.
    """
    caps = tts_client.capabilities(force=True) or {}
    current_voice = dj.effective_voice()
    entry = tts_client.voice(current_voice) or {}
    return {
        "ok": bool(caps),
        "service": tts_client.health(),
        "base_url": tts_client.base_url(),
        "engine": caps.get("engine") or {},
        "languages": caps.get("languages") or [],
        "voices": caps.get("voices") or [],
        "params": caps.get("params") or [],
        "output": caps.get("output") or {},
        "text": caps.get("text") or {},
        "quality": caps.get("quality") or {},
        "current": {
            "voice": current_voice,
            "language": dj.language_for(current_voice),
            "params": tts_client.resolve_params(),
        },
        "installed": tts_client.installed_voice_ids(),
        "configured_voice": config.get("dj.voice"),
        "voice_languages": entry.get("languages") or [],
        "problem": dj.tts_problem(),
    }


@app.get("/api/dj/voices")
def api_dj_voices():
    """The voice list alone (kept for compatibility with older clients)."""
    voices = dj.voice_catalogue()
    return {
        "voices": [v["id"] for v in voices if v.get("installed")],
        "profiles": voices,
        "current": dj.effective_voice(),
        "languages": tts_client.languages(),
        "params": tts_client.params(),
    }


class VoiceInstallRequest(BaseModel):
    voice: str | None = None
    voices: list[str] | None = None


# Voice ids are engine-defined tokens ("M2", "ru_RU-irina-medium"). Anything with
# a slash or a dot-dot is a path, not a voice, and it would be pasted straight
# into the TTS service's URL.
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _checked_voice_ids(ids: list[str]) -> list[str]:
    cleaned: list[str] = []
    for voice_id in ids:
        text = (voice_id or "").strip()
        if not text:
            continue
        if not _VOICE_ID_RE.match(text):
            raise HTTPException(400, f"not a valid voice id: {text!r}")
        cleaned.append(text)
    return cleaned


@app.post("/api/dj/voices/install")
def api_dj_voices_install(req: VoiceInstallRequest):
    """Make voice(s) usable on the TTS service (downloads on demand).

    Without arguments, installs the configured voice. Returns what succeeded and
    what failed (e.g. no network in the tts container).
    """
    from . import voices as voice_mgr

    if req.voice:
        targets = _checked_voice_ids([req.voice])
    elif req.voices:
        targets = _checked_voice_ids(list(req.voices))
    else:
        targets = _checked_voice_ids(
            [dj.effective_voice() or str(config.get("dj.voice") or "")])
    done = voice_mgr.install_voices(targets)
    tts_client.invalidate()
    return {
        "installed": done,
        "failed": [t for t in targets if t not in done],
        "available": tts_client.installed_voice_ids(),
        "voices": dj.voice_catalogue(),
    }


# The old path name, kept so an open browser tab (and a saved bookmark / curl
# snippet) keeps working across the upgrade. Same handler, no extra logic.
@app.post("/api/dj/voices/download")
def api_dj_voices_download(req: VoiceInstallRequest):
    return api_dj_voices_install(req)


class PreviewRequest(BaseModel):
    text: str | None = None
    track_id: int | None = None
    voice: str | None = None
    language: str | None = None
    # Engine-declared parameters (speed, sentence_pause, ...). Whatever the TTS
    # service declares is accepted here; it ignores names it does not know, so
    # the UI can post the whole form without the app knowing the keys.
    params: dict[str, Any] | None = None


@app.post("/api/dj/preview")
def api_dj_preview(req: PreviewRequest):
    """Generate (and optionally speak) a DJ line without touching the stream."""
    text = (req.text or "").strip()
    if len(text) > _MAX_PREVIEW_CHARS:
        # The render costs a TTS call (and an LLM call when no text is given);
        # an unbounded text field is a cheap way to burn the box's CPU.
        raise HTTPException(
            413, f"preview text is too long ({len(text)} chars, "
                 f"limit {_MAX_PREVIEW_CHARS})")
    if text:
        # Same preparation the DJ's own lines get: numbers written out, Russian
        # stress marks normalised into the form the engine obeys — otherwise the
        # preview shows a line that will not sound like the preview.
        text = dj.prepare_script(text, voice=req.voice, language=req.language)
    track = None
    if not text:
        if req.track_id:
            track = library.get_track(req.track_id)
        if track is None:
            tracks = library.query_tracks(limit=1, random_order=True)
            track = tracks[0] if tracks else None
        if track is None:
            raise HTTPException(400, "library is empty")
        text = dj.generate_script(track, voice=req.voice, language=req.language)
    audio = dj.synthesize(
        text,
        voice=req.voice,
        language=req.language,
        params=req.params,
    )
    return {
        "text": text,
        "track": track,
        "voice": dj.effective_voice(req.voice),
        "language": dj.language_for(req.voice, req.language),
        "audio_url": f"/api/dj/audio/{audio.name}" if audio else None,
        "duration": dj.audio_duration(audio) if audio else None,
    }


@app.get("/api/dj/audio/{name}")
def api_dj_audio(name: str):
    safe = (config.DJ_CACHE_DIR / name).resolve()
    if safe.parent != config.DJ_CACHE_DIR.resolve() or not safe.exists():
        raise HTTPException(404, "not found")
    return FileResponse(safe, media_type="audio/mpeg")


# --- presets ---------------------------------------------------------------

class PresetRequest(BaseModel):
    name: str
    payload: dict[str, Any] | None = None


@app.get("/api/presets")
def api_presets():
    return db.list_presets()


@app.post("/api/presets")
def api_save_preset(req: PresetRequest):
    if not req.name.strip():
        raise HTTPException(400, "preset name required")
    payload = req.payload
    if payload is None:
        cfg = config.load_config()
        payload = {"playback": cfg["playback"], "dj": cfg["dj"]}
    db.save_preset(req.name.strip(), payload)
    return {"ok": True, "presets": db.list_presets()}


@app.post("/api/presets/{name}/apply")
def api_apply_preset(name: str):
    payload = db.get_preset(name)
    if payload is None:
        raise HTTPException(404, "preset not found")
    # A preset is user data stored earlier; PUT /api/config is strict about key
    # names, so applying a preset must be too — otherwise an old preset (or one
    # posted straight to /api/presets) reintroduces keys nothing reads, including
    # privileged ones, and the UI showed them as applied.
    unknown = config.unknown_paths(payload if isinstance(payload, dict) else {})
    if unknown:
        raise HTTPException(422, f"preset {name!r} carries unknown key(s): "
                                 + ", ".join(unknown))
    updated = config.save_config(payload)
    SCHEDULER.clear()
    SCHEDULER.ensure_filled(10)
    return {"ok": True, "config": updated}


@app.delete("/api/presets/{name}")
def api_delete_preset(name: str):
    if not db.delete_preset(name):
        raise HTTPException(404, "preset not found")
    return {"ok": True}


@app.get("/api/history")
def api_history(limit: int = 50):
    return db.recent_history(max(1, min(int(limit), _MAX_ROWS)))


# --- static frontend -------------------------------------------------------

@app.get("/")
def index():
    index_file = config.WEB_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"error": "frontend not built"}, status_code=404)
    return FileResponse(index_file)


if config.WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=config.WEB_DIR), name="static")
