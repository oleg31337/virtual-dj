"""The Icecast pusher pulls /stream.mp3 from THIS process, so its feed URL must
use the port the server is really bound to.

Regression: the URL took ``VDJ_PORT`` only. ``app.main --port N`` does not set
that variable, so a station started on any other port left the pusher
hammering a dead 8420 socket — the Icecast mount stayed empty and all the log
said was "Connection refused".
"""

from __future__ import annotations

import pytest

from app import config, icecast


@pytest.fixture
def pusher(monkeypatch):
    monkeypatch.setattr(config, "app_port", lambda: 18430)
    return icecast.PUSHER


def test_the_feed_url_uses_the_port_the_server_reports(pusher):
    cmd = pusher._build_cmd()
    feed = cmd[cmd.index("-i") + 1]
    assert ":18430/stream.mp3?internal=1" in feed, feed


def test_app_port_falls_back_to_the_environment_helper(monkeypatch):
    monkeypatch.setattr(config, "_APP_PORT", None)
    monkeypatch.setenv("VDJ_PORT", "9999")
    assert config.app_port() == 9999
    config.set_app_port(18430)
    try:
        assert config.app_port() == 18430
    finally:
        monkeypatch.setattr(config, "_APP_PORT", None)
