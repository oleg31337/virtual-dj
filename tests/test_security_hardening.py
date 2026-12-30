"""Hardening contracts found by the security audit.

Each test pins one hole that existed and would be silent if it came back:
secrets in an API response, a config-steered delete/sweep, a scan that indexes
the whole box, a failed stream response leaking a listener, and the
non-ASCII password 500.
"""

from __future__ import annotations

import base64
import os
import stat
import threading

import pytest
from fastapi.testclient import TestClient

from app import auth, config, db, server
from app.stream import BROADCASTER


@pytest.fixture
def client(music_dir, has_ffmpeg, monkeypatch):
    config.save_config({"music_dir": str(music_dir)})
    from app.scheduler import SCHEDULER

    monkeypatch.setattr(BROADCASTER, "start", lambda: None)
    monkeypatch.setattr(BROADCASTER, "stop", lambda: None)
    monkeypatch.setattr(SCHEDULER, "start", lambda: None)
    SCHEDULER.clear()
    with TestClient(server.app) as c:
        yield c


# --- secrets stay out of responses -----------------------------------------

def test_put_config_does_not_return_the_icecast_passwords(client):
    """save_config() returns the whole merged config; the response must not.

    GET /api/config masks them, and PUT /api/config used to answer with the
    plaintext — including for a bodyless `{}` patch.
    """
    real_source = config.secret("icecast.source_password")
    real_admin = config.secret("icecast.admin_password")
    assert real_source and real_admin
    body = client.put("/api/config", json={}).json()
    assert body["icecast"]["source_password"] == config.REDACTED
    assert body["icecast"]["admin_password"] == config.REDACTED
    assert real_source not in str(body) and real_admin not in str(body)


def test_preset_apply_does_not_return_the_icecast_passwords(client):
    real = config.secret("icecast.source_password")
    client.post("/api/presets", json={"name": "p", "payload": {"stream": {"bitrate_kbps": 128}}})
    body = client.post("/api/presets/p/apply").json()
    assert body["config"]["icecast"]["source_password"] == config.REDACTED
    assert real not in str(body)


def test_config_file_is_owner_only(client):
    """config.json carries the Icecast passwords; it was written 0664."""
    config.save_config({"stream": {"station_name": "Perms"}})
    mode = stat.S_IMODE(os.stat(config.CONFIG_PATH).st_mode)
    assert mode == 0o600, oct(mode)


# --- config-steered filesystem access ---------------------------------------

def test_voices_dir_is_not_a_writable_config_key(client):
    """It steered the cache sweep (DELETE) and the size report at any path."""
    resp = client.put("/api/config", json={"voices_dir": "/tmp/elsewhere"})
    assert resp.status_code == 422
    assert "voices_dir" not in config.DEFAULTS


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://169.254.169.254/x"])
def test_tts_base_url_is_validated_like_the_llm_one(client, url):
    resp = client.put("/api/config", json={"tts": {"base_url": url}})
    assert resp.status_code == 422, resp.text


@pytest.mark.parametrize("host", ["evil.example/path", "user@evil.example", "evil.example:80"])
def test_icecast_host_must_be_a_bare_host(client, host):
    """The host lands in `icecast://source:<password>@host` — no smuggling."""
    resp = client.put("/api/config", json={"icecast": {"host": host}})
    assert resp.status_code == 422, resp.text


def test_preset_apply_cannot_smuggle_an_unvalidated_url(client):
    client.post("/api/presets", json={
        "name": "bad", "payload": {"llm": {"base_url": "file:///etc/passwd"}}})
    resp = client.post("/api/presets/bad/apply")
    assert resp.status_code == 422, resp.text
    assert config.get("llm.base_url") != "file:///etc/passwd"


# --- scan targets -----------------------------------------------------------

@pytest.mark.parametrize("target", ["/etc", "/etc/ssl", "/proc/1", "/root", "/home"])
def test_scan_refuses_system_trees_by_containment(client, target, tmp_path):
    """The blocklist was an exact match: /etc/ssl and /root/.ssh both passed."""
    resp = client.post("/api/library/scan", json={"music_dir": target})
    assert resp.status_code == 400, resp.text
    assert config.get("music_dir") != target


def test_scan_still_accepts_a_normal_music_folder(client, music_dir, tmp_path):
    library_dir = tmp_path / "another"
    library_dir.mkdir()
    resp = client.post("/api/library/scan", json={"music_dir": str(library_dir)})
    assert resp.status_code == 200, resp.text


# --- stream listener lifecycle ----------------------------------------------

def test_a_failed_response_head_does_not_leak_the_listener():
    """remove_listener lives in a finally; the head send used to sit outside it."""
    before = BROADCASTER.listener_count()
    listener = BROADCASTER.add_listener(audience=True)
    response = server._RawStreamResponse(listener, "Test", 128)

    async def failing_send(_message):
        raise OSError("client is gone")

    async def receive():
        return {"type": "http.disconnect"}

    import asyncio
    with pytest.raises(OSError):
        asyncio.run(response({"type": "http"}, receive, failing_send))
    assert BROADCASTER.listener_count() == before


# --- auth -------------------------------------------------------------------

def test_non_ascii_password_candidate_is_rejected_not_a_500(client, monkeypatch):
    """compare_digest raises TypeError on a non-ASCII str: that was a 500."""
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", "s3cret-pass")
    auth.reset_throttle()
    raw = "admin:pässwörd".encode()
    resp = client.get("/api/config",
                      headers={"Authorization": "Basic " + base64.b64encode(raw).decode()})
    assert resp.status_code == 401, resp.text


def test_a_non_ascii_password_still_authenticates(monkeypatch):
    """Bytes comparison: a non-ASCII password is accepted, not locked out."""
    monkeypatch.setenv("VDJ_AUTH_PASSWORD", "pässwörd-ok")
    raw = "admin:pässwörd-ok".encode()
    header = "Basic " + base64.b64encode(raw).decode()
    assert auth.authorize_header(header) is True


def test_throttle_keys_on_both_the_peer_and_the_forwarded_hop(monkeypatch):
    """Rotating X-Forwarded-For used to dodge the throttle completely."""
    class Req:
        headers = {"x-forwarded-for": "1.2.3.4"}

        class client:
            host = "10.0.0.9"

    monkeypatch.setenv("VDJ_AUTH_PASSWORD", "pw")
    auth.reset_throttle()
    peer_key, hop_key = auth._client_keys(Req())
    assert peer_key == "10.0.0.9"
    assert hop_key == "10.0.0.9|1.2.3.4"
    # The peer bucket has the wider budget; the hop bucket is the tight one.
    for _ in range(auth._FAIL_MAX):
        auth._note_failure(hop_key)
    assert auth._too_many_failures(hop_key, auth._FAIL_MAX) is True
    assert auth._too_many_failures(peer_key, auth._PEER_FAIL_MAX) is False


# --- history ordering -------------------------------------------------------

def test_history_order_is_stable_within_a_second():
    """played_at has one-second resolution; two rows in the same second used to
    come back in arbitrary order and LIMIT could cut the wrong one."""
    conn = db.connect()
    conn.execute("DELETE FROM history")
    conn.execute("DELETE FROM tracks")
    for n in range(1, 6):
        conn.execute(
            "INSERT INTO tracks(id, path, title, artist, album, genre, year, "
            "duration, mtime, size, missing, excluded, meta_source) "
            "VALUES(?, ?, ?, 'A', 'Al', 'Rock', '1999', 1.0, 1, 1, 0, 0, 'tags')",
            (n, f"/m/{n}.mp3", f"T{n}"),
        )
        conn.execute("INSERT INTO history(track_id, played_at) VALUES(?, ?)",
                     (n, 1_700_000_000.0))
    conn.commit()
    rows = db.recent_history(limit=3)
    # The payload's `id` is the TRACK id, so newest-first means 5, 4, 3.
    assert [r["id"] for r in rows] == [5, 4, 3], rows


# --- health probe -----------------------------------------------------------

def test_health_is_memoised_and_carries_no_absolute_paths(client):
    """Unauthenticated, and it used to fan out four outbound probes per hit."""
    first = client.get("/api/health").json()
    # The broadcaster state embeds the track row; /api/health is unauthenticated
    # so the filesystem path must be gone from it.
    track = (first.get("broadcaster") or {}).get("track") or {}
    assert "path" not in track, track
    again = client.get("/api/health").json()
    assert again == first     # served from the short-lived cache
