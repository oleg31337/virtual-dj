"""The icecast log dir must stay writable by the user icecast2 *drops to*.

Regression: hard-locking ``/tmp/icecast`` to 0700 as root silently killed the
managed Icecast server. ``icecast2 -b`` starts as root, reads icecast.xml, then
switches to the ``<security><changeowner>`` user (``nobody``) *before* it opens
``error.log``, ``access.log`` and its pidfile -- so a root-owned 0700 directory
made the daemon exit on the spot: no listener on 8008, every pusher connection
refused, and an empty reason in the log because the error log itself could not
be opened.

The contract: after preparing the directory, the user that will actually run
icecast can create files in it -- us (no privilege drop) or the changeowner user
(root, dropping). Privacy is preserved where it can be; a permissive directory
is preferred over a dead mount where it cannot.

The ownership hand-over itself needs real root, so those rows are gated on
``os.geteuid() == 0`` rather than faking it: faking the uid would fake the
precondition without the capability and prove nothing.
"""

from __future__ import annotations

import os
import pwd
import stat

import pytest

from app import icecast_server

root_only = pytest.mark.skipif(os.geteuid() != 0, reason="the chown hand-over needs real root")


@pytest.fixture
def logdir(tmp_path, monkeypatch):
    """Point the module's runtime paths at a temp dir."""
    path = tmp_path / "icecast"
    monkeypatch.setattr(icecast_server, "_LOGDIR", str(path))
    monkeypatch.setattr(icecast_server, "_PIDFILE", str(path / "icecast.pid"))
    monkeypatch.setattr(icecast_server, "_ERROR_LOG", str(path / "error.log"))
    monkeypatch.setattr(icecast_server, "_RENDERED_PATH", str(path / "icecast.xml"))
    return path


def _template() -> str:
    with open(icecast_server.SERVER.template_path(), encoding="utf-8") as fh:
        return fh.read()


def _run_user() -> str | None:
    user, _group = icecast_server.ManagedIcecast._changeowner(_template())
    return user


def _can_write_as(path, run_user: str | None) -> bool:
    """Could ``run_user`` create a file in ``path``? (the daemon's real question)"""
    info = path.stat()
    if info.st_mode & stat.S_IWOTH:
        return True
    if run_user is None or os.geteuid() != 0:
        # No privilege drop happens: icecast keeps our uid.
        return info.st_uid == os.geteuid()
    try:
        return info.st_uid == pwd.getpwnam(run_user).pw_uid
    except KeyError:
        return False


def test_template_declares_the_user_icecast_drops_to():
    assert _run_user(), "the log dir cannot be prepared without <changeowner><user> in the template"


def test_prepared_logdir_is_writable_by_the_icecast_user(logdir):
    tmpl = _template()
    icecast_server.ManagedIcecast._prepare_logdir(tmpl)
    mode = logdir.stat().st_mode & 0o7777
    assert logdir.is_dir()
    assert _can_write_as(logdir, _run_user()), (
        f"{logdir} mode {oct(mode)} owner {logdir.stat().st_uid} is not writable by "
        f"{_run_user() or 'this user'} -- icecast2 would exit without serving the mount"
    )


def test_private_when_no_drop_happens():
    """Not root (bare metal, run.sh): no drop, so a private dir owned by us works."""
    assert icecast_server.ManagedIcecast._logdir_mode(False, False) == 0o700


def test_private_after_a_successful_hand_over():
    assert icecast_server.ManagedIcecast._logdir_mode(True, True) == 0o700


def test_permissive_only_when_the_hand_over_failed():
    """Root but the chown failed: a world-writable dir beats a dead mount."""
    assert icecast_server.ManagedIcecast._logdir_mode(True, False) == 0o1777


@root_only
def test_root_hands_the_dir_to_the_dropped_user(logdir):
    tmpl = _template()
    user = _run_user()
    if not user:
        pytest.skip("template has no changeowner block")
    try:
        target = pwd.getpwnam(user).pw_uid
    except KeyError:
        pytest.skip(f"{user!r} does not exist on this host")
    icecast_server.ManagedIcecast._prepare_logdir(tmpl)
    info = logdir.stat()
    assert info.st_uid == target
    assert not info.st_mode & stat.S_IWOTH, "no need to be world-writable once handed over"


@root_only
def test_root_hands_over_stale_logs_too(logdir):
    """A root-owned log from a previous boot fails exactly like the directory."""
    logdir.mkdir(parents=True)
    stale = logdir / "error.log"
    stale.write_text("old\n", encoding="utf-8")
    user = _run_user()
    if not user:
        pytest.skip("template has no changeowner block")
    try:
        target = pwd.getpwnam(user).pw_uid
    except KeyError:
        pytest.skip(f"{user!r} does not exist on this host")
    icecast_server.ManagedIcecast._prepare_logdir(_template())
    assert stale.stat().st_uid == target


def test_failure_reason_comes_from_icecasts_own_log(logdir):
    """`icecast2 -b` forks before it fails, so stderr is empty: its log is the clue."""
    logdir.mkdir(parents=True)
    (logdir / "error.log").write_text(
        "EROR connection to primary\nEROR Cannot open log file\n", encoding="utf-8"
    )
    tail = icecast_server.ManagedIcecast._error_log_tail()
    assert "Cannot open log file" in tail


def test_missing_error_log_is_not_an_error(logdir):
    assert icecast_server.ManagedIcecast._error_log_tail() == ""
