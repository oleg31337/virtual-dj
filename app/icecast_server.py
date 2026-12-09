"""Managed Icecast2 server (bundled in the same container as the app).

The app owns Icecast end-to-end: it renders icecast.xml from the same
data/config.json the rest of the UI uses, then spawns `icecast2 -b` as root so
Icecast can perform its <changeowner> privilege-drop to the unprivileged
`nobody` user. MP3 source mounts only register and serve when that drop
happens, which is why Icecast must be launched this way (a plain non-root
foreground start silently fails to serve source mounts).

`icecast2 -b` *daemonizes*: the launcher process exits immediately (exit 0)
after forking the background daemon, which then drops to nobody and binds the
port. We therefore supervise the daemon by polling its listening socket (and
its pidfile), NOT by watching the launcher's exit code -- the launcher exiting
0 is success, not a crash. Treating the launcher's exit as a failure causes a
storm of "Could not create listener socket" errors (each relaunch collides
with the already-bound daemon).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import xml.etree.ElementTree as ElementTree
from xml.sax.saxutils import escape as _xml_escape

from . import config

log = logging.getLogger(__name__)

# The template ships at docker/icecast/icecast.xml.tmpl and the Dockerfile also
# copies it to /app/icecast.xml.tmpl. Resolve both: pinning the image path meant a
# checkout (bare metal, `run.sh`, the systemd unit in the README) could not render
# a config at all - managed Icecast died with FileNotFoundError while the bundled
# container worked, which hid the bug.
_TMPL_CANDIDATES = (
    os.path.join(os.path.dirname(__file__), "..", "docker", "icecast", "icecast.xml.tmpl"),
    os.path.join(os.path.dirname(__file__), "..", "icecast.xml.tmpl"),
)
_RENDERED_PATH = "/tmp/icecast/icecast.xml"
_LOGDIR = "/tmp/icecast"
_PIDFILE = os.path.join(_LOGDIR, "icecast.pid")
_ERROR_LOG = os.path.join(_LOGDIR, "error.log")

# `<security><changeowner>` in the template decides which user the daemon runs
# as after it forks. It matters here: `icecast2 -b` reads the config as root,
# then drops to that user *before* opening its logs and pidfile.
_CHANGEOWNER_RE = re.compile(
    r"<changeowner>\s*<user>([^<]+)</user>\s*(?:<group>([^<]+)</group>)?",
    re.IGNORECASE,
)


def _as_int(value: object, default: int) -> int:
    """A config-file integer that never raises: empty/junk -> ``default``."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


class ManagedIcecast:
    """Render config and supervise an ``icecast2 -b`` daemon (managed mode)."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._daemon_pid: int | None = None

    # --- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if not config.get("icecast.enabled", False):
            log.info("icecast delivery disabled; managed server not started")
            return
        if shutil.which("icecast2") is None:
            log.error("icecast2 binary not found; cannot run managed icecast")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._supervise, name="vdj-icecast-server", daemon=True
        )
        self._thread.start()
        log.info("managed icecast server starting")

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            pid = self._daemon_pid
            self._daemon_pid = None
        if pid and self._pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def restart(self) -> None:
        """Restart the Icecast daemon with the current (possibly changed) config.

        Kills the running daemon; the supervise loop notices the port stopped
        listening and re-renders icecast.xml (picking up a new port/mount/...) and
        rebinds. No-op if the server isn't currently up (the supervisor will
        launch it from the latest config on next start()).
        """
        with self._lock:
            pid = self._daemon_pid
            self._daemon_pid = None
        if pid and self._pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            # Wait briefly for the port to free so the relaunch can bind it.
            for _ in range(30):
                if not self._pid_alive(pid):
                    break
                time.sleep(0.1)

    # --- rendering ---------------------------------------------------------

    @staticmethod
    def template_path() -> str:
        """The shipped icecast.xml template (checkout layout or container layout)."""
        for candidate in _TMPL_CANDIDATES:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(
            "icecast.xml.tmpl not found; looked in: " + ", ".join(_TMPL_CANDIDATES))

    @staticmethod
    def _validate(rendered: str) -> None:
        """Fail loudly on a config icecast would reject at startup.

        icecast parses with libxml, which is fatal on things the Python writer
        happily emits: a double hyphen inside a comment, an unescaped ``&``, an
        unclosed tag. Left to icecast, that surfaces as a daemon that exits with
        no stderr and an empty reason; here it is one clear log line.
        """
        try:
            ElementTree.fromstring(rendered)
        except ElementTree.ParseError as exc:
            log.error("rendered icecast config is not valid XML: %s", exc)
            raise ValueError(f"invalid icecast.xml: {exc}") from exc

    def render_config(self) -> str:
        """Render icecast.xml from the app config. Returns the path written."""
        with open(self.template_path(), "r", encoding="utf-8") as fh:
            tmpl = fh.read()
        # Generated-and-persisted when nothing is configured: a well-known
        # source/admin password turns an exposed Icecast port into "anybody can
        # publish over the owner's mount / retitle it / kick the source".
        source_password = config.secret("icecast.source_password")
        admin_password = config.secret("icecast.admin_password")
        relay_password = config.env_str("VDJ_ICECAST_RELAY_PASSWORD", source_password)
        port = int(config.get("icecast.port", 8008))
        hostname = str(config.get("icecast.hostname", "virtual-dj"))
        mount = str(config.get("icecast.mount", "virtualdj")).lstrip("/") or "virtualdj"
        stream_name = str(config.get("stream.station_name", "Virtual DJ"))
        max_listeners = int(config.number("icecast.max_listeners", 100, 0))
        max_clients = int(config.number("icecast.max_clients", 400, 1))
        # The log dir must be writable by the user icecast2 drops to, not just
        # by us (see _prepare_logdir).
        self._prepare_logdir(tmpl)
        rendered = tmpl
        for ph, val in (
            ("${ICECAST_SOURCE_PASSWORD}", source_password),
            ("${ICECAST_ADMIN_PASSWORD}", admin_password),
            ("${ICECAST_RELAY_PASSWORD}", relay_password),
            ("${ICECAST_PORT}", str(port)),
            ("${ICECAST_HOSTNAME}", hostname),
            ("${ICECAST_MOUNT}", mount),
            ("${ICECAST_STREAM_NAME}", stream_name),
            ("${ICECAST_MAX_LISTENERS}", str(max_listeners)),
            ("${ICECAST_MAX_CLIENTS}", str(max_clients)),
        ):
            # XML-escape every substituted value: they come from config.json /
            # the web UI, and one "&" or "<" (a station name, a password) would
            # make icecast reject the whole rendered file.
            rendered = rendered.replace(ph, _xml_escape(val))
        with open(_RENDERED_PATH, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        # The rendered file carries the source and admin passwords: nobody else
        # needs to read it (the daemon runs as the same user that wrote it).
        try:
            os.chmod(_RENDERED_PATH, 0o600)
        except OSError:
            pass
        self._validate(rendered)
        log.info(
            "rendered icecast config -> %s (mount /%s, port %s)",
            _RENDERED_PATH, mount, port,
        )
        return _RENDERED_PATH

    # --- helpers -----------------------------------------------------------

    @staticmethod
    def _changeowner(tmpl: str) -> tuple[str | None, str | None]:
        """The (user, group) icecast2 drops to after forking, from the template."""
        match = _CHANGEOWNER_RE.search(tmpl)
        if not match:
            return None, None
        user = match.group(1).strip() or None
        group = (match.group(2) or "").strip() or None
        return user, group

    @staticmethod
    def _logdir_mode(handover_attempted: bool, handed_over: bool) -> int:
        """Permissions for the log dir: private unless the hand-over failed.

        A directory the dropped user cannot write to is a dead mount, which is
        worse than a permissive one -- so a failed hand-over (root, but the
        changeowner user cannot be applied) falls back to sticky world-writable.
        """
        if handover_attempted and not handed_over:
            return 0o1777
        return 0o700

    @classmethod
    def _hand_over_logdir(cls, logdir: str, user: str, group: str | None) -> bool:
        """Give the log dir (and stale logs) to the user icecast runs as."""
        try:
            shutil.chown(logdir, user=user, group=group)
        except (OSError, LookupError) as exc:
            log.warning(
                "cannot give %s to %s:%s (%s); leaving it world-writable",
                logdir, user, group or "-", exc,
            )
            return False
        # Logs from an earlier run are opened in append mode by the dropped
        # user: root-owned 0600 files from a previous boot fail exactly like
        # the directory did.
        try:
            names = os.listdir(logdir)
        except OSError:
            return True
        for name in names:
            if name.endswith(".log"):
                try:
                    shutil.chown(os.path.join(logdir, name), user=user, group=group)
                except (OSError, LookupError):
                    pass
        return True

    @classmethod
    def _prepare_logdir(cls, tmpl: str) -> None:
        """Create the log dir so the *dropped* icecast user can write to it.

        `icecast2 -b` starts as root, reads icecast.xml, then switches to the
        `<changeowner>` user BEFORE opening error.log / access.log / its pidfile.
        A 0700 root-owned directory therefore kills the daemon at once -- it
        cannot open its own logs, so it exits silently and the mount is simply
        never there (no stderr, "failed to start:" with an empty reason).

        So: hand the directory to that user and keep it private (0700). When we
        are not root there is no privilege drop (icecast keeps our uid) and our
        own ownership already works.
        """
        os.makedirs(_LOGDIR, exist_ok=True)
        user, group = cls._changeowner(tmpl)
        attempted = os.geteuid() == 0 and bool(user)
        handed_over = False
        if attempted:
            handed_over = cls._hand_over_logdir(_LOGDIR, user, group)  # type: ignore[arg-type]
        mode = cls._logdir_mode(attempted, handed_over)
        try:
            os.chmod(_LOGDIR, mode)
        except OSError as exc:
            log.warning("cannot set %s permissions to %o: %s", _LOGDIR, mode, exc)

    @staticmethod
    def _error_log_tail(limit: int = 600) -> str:
        """The last lines icecast itself logged (our only clue for a silent exit)."""
        try:
            with open(_ERROR_LOG, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 4000))
                return fh.read().decode("utf-8", "replace").strip()[-limit:]
        except OSError:
            return ""

    @staticmethod
    def _is_listening(port: int, host: str = "127.0.0.1") -> bool:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            return False

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _read_daemon_pid(self) -> int | None:
        try:
            with open(_PIDFILE, "r", encoding="utf-8") as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            return None

    # --- supervision -------------------------------------------------------

    def _wait_listening(self, port: int, timeout: float = 10.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._stop.is_set():
                return False
            if self._is_listening(port):
                return True
            time.sleep(0.5)
        return False

    def _terminate_daemon(self) -> None:
        """SIGTERM the daemon we recorded, if it is still alive."""
        with self._lock:
            pid = self._daemon_pid
            self._daemon_pid = None
        if pid and self._pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def _kill_pidfile_daemon(self) -> None:
        """SIGTERM the daemon named by the pidfile.

        Used on the stop path *before* the pid has been recorded on
        ``self._daemon_pid``: ``icecast2 -b`` has already forked by then, and a
        daemon nobody remembers is one ``stop()`` cannot kill.
        """
        pid = self._read_daemon_pid()
        if pid and self._pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def _supervise(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            # Drop any stale pidfile from a previous daemon before relaunching.
            if os.path.exists(_PIDFILE):
                try:
                    os.remove(_PIDFILE)
                except OSError:
                    pass
            # Render the config and build the command INSIDE the guard: a
            # missing template or an unwritable log dir must be logged and
            # retried, never allowed to escape and kill the supervisor thread
            # (that is how managed Icecast used to vanish until the whole app
            # was restarted).
            try:
                cfg = self.render_config()
                port = _as_int(config.get("icecast.port", 8008), 8008)
                cmd = ["icecast2", "-b", "-c", cfg]
            except Exception as exc:  # noqa: BLE001 - keep the supervisor alive
                log.error("cannot prepare the icecast server config: %s", exc)
                if self._stop.wait(min(backoff, 15)):
                    break
                backoff = min(backoff * 2, 15)
                continue
            log.info("icecast server launching: %s", " ".join(cmd))
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    bufsize=0,
                )
            except OSError as exc:
                log.error("failed to launch icecast server: %s", exc)
                if not self._stop.wait(min(backoff, 15)):
                    backoff = min(backoff * 2, 15)
                continue

            # `icecast2 -b` daemonizes: the launcher exits (code 0) once forked.
            # We confirm the daemon is actually up by polling the listening
            # socket -- never by the launcher's exit code.
            if not self._wait_listening(port):
                tail = b""
                if proc.stderr:
                    try:
                        tail = proc.stderr.read() or b""
                    except OSError:
                        pass
                # `icecast2 -b` forks before it fails, so its stderr is usually
                # empty and the real reason (an unwritable log dir, a bad
                # element, a port already bound) only lands in its error.log.
                reason = tail.decode("utf-8", "replace").strip()
                detail = self._error_log_tail()
                log.warning(
                    "icecast server failed to start: %s%s",
                    (reason or "(no stderr -- daemonized)"),
                    f" | icecast log: {detail}" if detail else "",
                )
                # `_wait_listening` returns False when a stop was requested
                # mid-start, and `icecast2 -b` may already have forked the
                # daemon by then -- it is recorded only *below*, so clean it up
                # here or it outlives stop().
                if self._stop.is_set():
                    self._kill_pidfile_daemon()
                    break
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, 15)
                continue

            # Reap the launcher (it exited) and record the daemon pid.
            proc.poll()
            with self._lock:
                self._daemon_pid = self._read_daemon_pid()
            log.info("icecast server up (daemon pid %s)", self._daemon_pid)
            backoff = 1.0

            # Healthy: stay up until the daemon stops serving, then relaunch;
            # or stop requested, in which case terminate the daemon.
            while not self._stop.is_set():
                if not self._is_listening(port):
                    log.warning("icecast daemon stopped serving; restarting")
                    # A daemon that is alive but no longer serving would
                    # collide with the relaunch on its own port ("Could not
                    # create listener socket"); terminate it first.
                    self._terminate_daemon()
                    break
                time.sleep(1.0)
            else:
                self._terminate_daemon()
                break


SERVER = ManagedIcecast()
