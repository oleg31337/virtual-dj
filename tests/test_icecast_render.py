"""The rendered icecast.xml must be XML that icecast can actually parse.

Regression: the template's header comment *named the placeholder tokens*, and
``render_config`` substitutes every placeholder everywhere in the file -- so a
generated password landed in the comment. That leaked the secret into the
comment and, the moment a random password contained a double hyphen (XML
forbids ``--`` inside a comment), libxml rejected the whole file: ``icecast2 -b``
exited before binding 8008, every pusher connection was refused, and the reason
was invisible because the daemon's stderr is empty.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree

import pytest

from app import config, icecast_server


@pytest.fixture
def rendered(tmp_path, monkeypatch):
    """A rendered config with secrets that are hostile to XML."""
    path = tmp_path / "icecast.xml"
    monkeypatch.setattr(icecast_server, "_RENDERED_PATH", str(path))
    monkeypatch.setattr(icecast_server, "_LOGDIR", str(tmp_path))
    monkeypatch.setattr(icecast_server, "_PIDFILE", str(tmp_path / "icecast.pid"))
    monkeypatch.setattr(icecast_server, "_ERROR_LOG", str(tmp_path / "error.log"))
    secrets = {
        "icecast.source_password": "src--pass",
        "icecast.admin_password": "adm--in & <secret>",
    }
    monkeypatch.setattr(config, "secret", lambda key, *a, **k: secrets[key])
    monkeypatch.setattr(icecast_server.config, "secret", lambda key, *a, **k: secrets[key])
    monkeypatch.setattr(
        icecast_server.config, "env_str", lambda _n, default=None: default
    )
    text = open(icecast_server.SERVER.render_config(), encoding="utf-8").read()
    return text, secrets


def test_rendered_config_parses_even_with_hostile_secrets(rendered):
    text, _secrets = rendered
    root = ElementTree.fromstring(text)  # raises on the double hyphen inside a comment
    assert root.tag == "icecast"


def test_secrets_never_appear_in_a_comment(rendered):
    text, secrets = rendered
    comments = [part.split("-->")[0] for part in text.split("<!--")[1:]]
    for name, value in secrets.items():
        for comment in comments:
            assert value not in comment, f"{name} leaked into an XML comment"


def test_no_placeholder_is_left_unsubstituted(rendered):
    text, _secrets = rendered
    assert "${ICECAST_" not in text


def test_validate_rejects_a_config_icecast_would_die_on():
    with pytest.raises(ValueError):
        icecast_server.ManagedIcecast._validate("<icecast><!-- a -- b --></icecast>")


def test_validate_accepts_a_well_formed_config():
    icecast_server.ManagedIcecast._validate("<icecast><location>x</location></icecast>")
