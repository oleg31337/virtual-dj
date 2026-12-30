"""The exposed-port contract: what may be public, what must be authenticated.

The station's audio is deliberately public (Winamp/VLC/Sonos on the Icecast mount,
the browser on ``/stream.mp3``). Everything else — the config, the library, the
queue, the LLM/TTS endpoints, the live socket — is a control surface, and it is
reachable from wherever the port is. These tests pin the boundary and the
hardening that goes with it, so a later change cannot quietly re-open it.
"""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app import auth, config, library, netguard, stream

PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def clean_throttle():
    auth.reset_throttle()
    yield
    auth.reset_throttle()


@pytest.fixture
def client(music_dir, has_ffmpeg, monkeypatch):
    """App with the broadcaster/scheduler stubbed (their own tests cover them)."""
    config.save_config({"music_dir": str(music_dir)})
    library.scan_library(str(music_dir))
    from app import server
    from app.scheduler import SCHEDULER
    from app.stream import BROADCASTER

    monkeypatch.setattr(BROADCASTER, "start", lambda: None)
    monkeypatch.setattr(BROADCASTER, "stop", lambda: None)
    monkeypatch.setattr(SCHEDULER, "start", lambda: None)
    SCHEDULER.clear()
    with TestClient(server.app) as c:
        yield c


def basic(password: str, user: str = "admin") -> dict[str, str]:
    raw = f"{user}:{password}".encode()
    return {"Authorization": f"Basic {base64.b64encode(raw).decode()}"}


# --- the switch itself ------------------------------------------------------

def test_control_surface_is_open_when_no_password_is_set(client, monkeypatch):
    """Default behaviour (LAN install): no password, nothing changes."""
    monkeypatch.delenv("VDJ_AUTH_PASSWORD", raising=False)
    assert auth.enabled() is False
    assert client.get("/api/config").status_code == 200


def test_password_gates_the_control_surface(client, monkeypatch):
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    assert auth.enabled() is True

    unauth = client.get("/api/config")
    assert unauth.status_code == 401
    # A browser needs to know how to ask; without this header it just shows 401.
    assert unauth.headers["WWW-Authenticate"].startswith("Basic ")
    assert "realm=" in unauth.headers["WWW-Authenticate"]

    assert client.get("/api/config", headers=basic(PASSWORD)).status_code == 200
    # Scripts use a bearer token; both spellings must work.
    assert client.get("/api/config",
                      headers={"Authorization": f"Bearer {PASSWORD}"}).status_code == 200


def test_a_wrong_password_is_rejected(client, monkeypatch):
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    assert client.get("/api/config", headers=basic("wrong")).status_code == 401
    # A wrong password must not be a prefix match.
    assert client.get("/api/config", headers=basic(PASSWORD[:-1])).status_code == 401


def test_mutating_routes_are_gated_too(client, monkeypatch):
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    for method, path in (
        ("put", "/api/config"),
        ("post", "/api/queue/clear"),
        ("post", "/api/library/scan"),
        ("post", "/api/transport/skip"),
        ("post", "/api/cache/clean"),
        ("get", "/api/library/tracks"),
        ("get", "/api/history"),
    ):
        resp = getattr(client, method)(path, **({"json": {}} if method != "get" else {}))
        assert resp.status_code == 401, f"{method.upper()} {path} was reachable"


def test_the_ui_itself_is_gated(client, monkeypatch):
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    assert client.get("/").status_code == 401
    assert client.get("/static/app.js").status_code == 401
    assert client.get("/", headers=basic(PASSWORD)).status_code == 200


def test_audio_and_health_stay_public(client, monkeypatch):
    """Listening must never require the control password."""
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    assert client.get("/api/health").status_code == 200
    assert auth.is_public("/stream.mp3")


async def _probe_middleware(path: str) -> bool:
    """True when the auth middleware let the request through to the app."""
    from starlette.requests import Request

    scope = {
        "type": "http", "http_version": "1.1", "method": "GET", "path": path,
        "raw_path": path.encode(), "query_string": b"", "headers": [],
        "client": ("203.0.113.7", 1234), "server": ("testserver", 80),
        "scheme": "http", "root_path": "",
    }
    called = False

    async def call_next(_request):
        nonlocal called
        called = True
        from starlette.responses import JSONResponse
        return JSONResponse({"ok": True})

    await auth.enforce(Request(scope), call_next)
    return called


@pytest.mark.asyncio
async def test_stream_is_the_only_public_path(monkeypatch):
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    assert await _probe_middleware("/stream.mp3") is True
    assert await _probe_middleware("/api/health") is True
    assert await _probe_middleware("/api/config") is False
    assert await _probe_middleware("/") is False
    assert await _probe_middleware("/ws") is False


def test_repeated_failures_are_throttled(client, monkeypatch):
    """Brute force from one address must stop being free."""
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", PASSWORD)
    for _ in range(auth._FAIL_MAX):
        assert client.get("/api/config", headers=basic("wrong")).status_code == 401
    blocked = client.get("/api/config", headers=basic(PASSWORD))
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"]
    # ...and a clean slate restores access (tests must not leak this state).
    auth.reset_throttle()
    assert client.get("/api/config", headers=basic(PASSWORD)).status_code == 200


# --- secrets -----------------------------------------------------------------

def test_config_response_masks_icecast_passwords(client):
    real = config.secret("icecast.source_password")
    admin = config.secret("icecast.admin_password")
    body = client.get("/api/config").json()
    assert body["icecast"]["source_password"] == config.REDACTED
    assert body["icecast"]["admin_password"] == config.REDACTED
    assert real not in str(body) and admin not in str(body)


def test_a_masked_secret_cannot_overwrite_the_real_one(client):
    real = config.secret("icecast.source_password")
    client.put("/api/config", json={"icecast": {"source_password": config.REDACTED}})
    assert config.secret("icecast.source_password") == real


def test_icecast_passwords_are_generated_random_and_stable():
    """A published default ("hackme"/"admin") is not a password on an open port."""
    source = config.secret("icecast.source_password")
    admin = config.secret("icecast.admin_password")
    assert source not in config.WEAK_SECRETS and len(source) >= 24
    assert admin not in config.WEAK_SECRETS and admin != source
    # Stable across calls: the pusher, the rendered icecast.xml and the metadata
    # push all read it, and a container restart must not change it under them.
    assert config.secret("icecast.source_password") == source


def test_rendered_icecast_config_uses_the_generated_password():
    from app import icecast_server

    source = config.secret("icecast.source_password")
    admin = config.secret("icecast.admin_password")
    rendered = open(icecast_server.SERVER.render_config(), encoding="utf-8").read()
    assert source in rendered and admin in rendered
    assert "hackme" not in rendered
    # The mount carries a listener ceiling so an open port cannot be flooded.
    assert "<max-listeners>" in rendered


# --- request forgery / filesystem reach --------------------------------------

@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "gopher://127.0.0.1:11211/",
    "http://169.254.169.254/latest/meta-data/",
    "http://user:pass@192.168.1.222:11434",
    "http://0.0.0.0:11434",
    "",
])
def test_unsafe_outbound_urls_are_refused(url):
    with pytest.raises(netguard.UnsafeURLError):
        netguard.check_outbound_url(url)


@pytest.mark.parametrize("url", [
    "http://192.168.1.222:11434",          # the LAN Ollama: must keep working
    "http://127.0.0.1:11434",
    "https://ollama.example.com:443/base",  # a reverse-proxied endpoint
])
def test_normal_llm_urls_are_accepted(url):
    assert netguard.check_outbound_url(url) == url


def test_llm_endpoints_refuse_unsafe_urls(client):
    for path in ("/api/llm/models", "/api/llm/test"):
        body = client.post(path, json={"base_url": "file:///etc/passwd"}).json()
        assert body["ok"] is False
        assert "http" in body["error"]
        body = client.post(path, json={"base_url": "http://169.254.169.254/x"}).json()
        assert body["ok"] is False


def test_config_save_rejects_an_unsafe_llm_url(client):
    resp = client.put("/api/config", json={"llm": {"base_url": "file:///etc/passwd"}})
    assert resp.status_code == 422
    assert "base_url" in resp.json()["detail"]


@pytest.mark.parametrize("path", ["/", "/proc", "/sys", "/dev", "/etc"])
def test_scan_refuses_system_paths(client, path):
    assert client.post("/api/library/scan", json={"music_dir": path}).status_code == 400


def test_scan_refuses_a_missing_folder(client, tmp_path):
    missing = tmp_path / "nope"
    assert client.post("/api/library/scan",
                       json={"music_dir": str(missing)}).status_code == 400


def test_scan_accepts_a_real_folder(client, music_dir):
    resp = client.post("/api/library/scan", json={"music_dir": str(music_dir)})
    assert resp.status_code == 200
    assert "running" in resp.json() or "seen" in resp.json()


def test_dj_audio_refuses_traversal(client):
    for name in ("../config.json", "..%2Fconfig.json", "/etc/passwd"):
        assert client.get(f"/api/dj/audio/{name}").status_code in (404, 400)


# --- resource ceilings -------------------------------------------------------

def test_listener_ceiling_maths():
    for_listeners = stream.Broadcaster()
    assert for_listeners.under_limit(0) is True       # 0 = unlimited
    assert for_listeners.under_limit(2) is True
    for_listeners.add_listener(audience=True)
    for_listeners.add_listener(audience=True)
    assert for_listeners.connection_count() == 2
    assert for_listeners.under_limit(2) is False
    assert for_listeners.under_limit(3) is True


class _FakeRequest:
    """Just enough of a Request for the stream endpoint."""

    def __init__(self, query: str, host: str):
        from starlette.datastructures import QueryParams
        self.query_params = QueryParams(query)
        self.client = type("C", (), {"host": host})()


@pytest.mark.asyncio
async def test_the_internal_flag_is_only_honoured_for_loopback(monkeypatch):
    """A remote listener must not be able to hide from the presence watcher."""
    from app import server

    seen: list[bool] = []

    def fake_add(audience: bool = True):
        seen.append(audience)
        return None

    monkeypatch.setattr(server.BROADCASTER, "add_listener", fake_add)
    monkeypatch.setattr(server, "_RawStreamResponse", lambda *a, **k: None)
    monkeypatch.setitem(config.DEFAULTS["stream"], "max_listeners", 100)

    await server.stream_mp3(_FakeRequest("internal=1", "203.0.113.9"))
    await server.stream_mp3(_FakeRequest("internal=1", "127.0.0.1"))
    await server.stream_mp3(_FakeRequest("", "203.0.113.9"))
    assert seen == [True, False, True]


@pytest.mark.asyncio
async def test_the_stream_endpoint_enforces_the_ceiling(monkeypatch):
    from fastapi import HTTPException

    from app import server

    monkeypatch.setattr(server, "_RawStreamResponse", lambda *a, **k: None)
    monkeypatch.setitem(config.DEFAULTS["stream"], "max_listeners", 1)

    def add(audience: bool = True):
        return None

    monkeypatch.setattr(server.BROADCASTER, "add_listener", add)
    monkeypatch.setattr(server.BROADCASTER, "connection_count", lambda: 1)

    with pytest.raises(HTTPException) as excinfo:
        await server.stream_mp3(_FakeRequest("", "203.0.113.9"))
    assert excinfo.value.status_code == 503
    # The station's own relay is never refused (it IS the stream).
    assert await server.stream_mp3(_FakeRequest("internal=1", "127.0.0.1")) is None


def test_preview_text_is_bounded(client):
    resp = client.post("/api/dj/preview", json={"text": "x" * 5000})
    assert resp.status_code == 413


def test_list_limits_are_clamped(client):
    body = client.get("/api/library/tracks", params={"limit": 999_999}).json()
    assert isinstance(body, list)
    assert len(body) <= 1000
    # A junk number in a filter is a 400, not a 500.
    assert client.get("/api/library/tracks", params={"decades": "abc"}).status_code == 400
    assert client.get("/api/history", params={"limit": 0}).status_code == 200


# --- response headers --------------------------------------------------------

def test_html_carries_security_headers(client):
    resp = client.get("/")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in resp.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]


def test_json_responses_carry_nosniff_but_no_csp(client):
    resp = client.get("/api/health")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in resp.headers


# --- secrets never leave through another door --------------------------------

def test_status_endpoint_masks_icecast_secrets(client):
    """/api/status embeds the whole config, so it must be the redacted one."""
    real = config.secret("icecast.source_password")
    body = client.get("/api/status").json()
    assert body["config"]["icecast"]["source_password"] == config.REDACTED
    assert real not in str(body)


def test_applying_a_preset_cannot_smuggle_unknown_keys(client):
    """PUT /api/config is strict about key names; applying a preset must be too."""
    made = client.post("/api/presets", json={"name": "sneaky",
                                             "payload": {"icecast": {"nonsense_key": 1}}})
    assert made.status_code == 200
    applied = client.post("/api/presets/sneaky/apply")
    assert applied.status_code == 422
    # Same gate as PUT /api/config, so the same payload: the offending key named.
    assert applied.json()["detail"]["unknown"] == ["icecast.nonsense_key"]


def test_cross_site_state_changes_are_refused(client):
    """A page on another origin must not be able to drive the API (CSRF)."""
    blocked = client.post("/api/queue/clear", headers={"Sec-Fetch-Site": "cross-site"})
    assert blocked.status_code == 403
    # Browsers label same-origin requests too; they must pass, and non-browser
    # clients (curl, players, the healthcheck) send no such header at all.
    assert client.post("/api/queue/clear",
                       headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert client.post("/api/queue/clear").status_code == 200


@pytest.mark.parametrize("patch", [
    {"stream": {"bitrate_kbps": "128k"}},
    {"stream": {"sample_rate": "44.1kHz"}},
    {"icecast": {"public_port": "8008/tcp"}},
    {"dj": {"talk_min": "abc", "talk_max": 4}},
    {"llm": {"timeout_s": "2m"}},
    {"websearch": {"timeout_s": "12s"}},
    {"playback": {"decades": [1990, "90s"]}},
])
def test_junk_numeric_config_never_raises_in_the_hot_paths(patch, music_dir, has_ffmpeg):
    """A hand-edited config must degrade, never raise inside playback.

    Each of these used to raise ValueError out of the broadcast loop / refill /
    scan, which is a silent station: no error in the UI, no failure-breaker.
    """
    from app import config as cfg
    from app import dj, library, stream

    library.scan_library(str(music_dir))
    cfg.save_config(patch)

    assert isinstance(stream._stream_format(), tuple)          # stream.* knobs
    assert isinstance(cfg.randint_range("dj.talk_min", "dj.talk_max", 2, 4), int)
    assert isinstance(dj.list_ollama_models(""), dict)          # no network needed
    from app.scheduler import Scheduler
    sched = Scheduler()
    assert isinstance(sched.refill(5), int)                     # the whole build path
    assert isinstance(stream.Broadcaster().state()["icecast"]["public_port"], int)
