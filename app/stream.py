"""The always-on broadcast engine.

A single background thread ("the transmitter") decodes each queue item through
ffmpeg into a constant-bitrate MP3 byte stream and paces it out in real time.
Every connected HTTP listener gets its own bounded buffer fed from that one
stream, so 1 listener or 20 listeners cost the same CPU — and everybody hears
the same thing at the same moment, exactly like a real radio station.

Output is plain MP3 over an infinite chunked HTTP response, which is what
Winamp, VLC, Sonos and every other Icecast-compatible client expect.
"""

from __future__ import annotations

import logging
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from . import config, db, loudness
from .scheduler import SCHEDULER
from . import icecast_metadata

log = logging.getLogger(__name__)

# Size of one broadcast chunk. Small enough that clients' buffers are topped up
# continuously (no multi-second silence between clumps), large enough to avoid
# per-byte syscall overhead: at 128 kbps this is ~0.125 s of audio, well within
# any player's jitter buffer. This is what the whole delivery path hands out --
# `_get_chunk` in server.py relays one item at a time.
CHUNK = 2048
# How much audio a slow client may fall behind before we drop it.
CLIENT_BUFFER_CHUNKS = 512
# How far ahead of real time we let the pipeline run. Icecast keeps several
# seconds of cushion so players (VLC's default 1s network cache) never
# underrun on jitter, track boundaries or encoder spawns.
MAX_AHEAD_SECONDS = 3.0
# Consecutive unplayable files before the broadcast loop starts backing off.
# Below it a few bad files are just skipped; at/above it the station treats the
# library as unavailable (share not mounted) and slows to a crawl, so a mass of
# missing files can never spin the CPU or hammer the DJ LLM with refills.
FAILURE_BREAKER = 5
# On connect we replay this much of the recent broadcast to the new listener
# (Icecast's "burst"), so its player can fill its buffer instantly.
BURST_SECONDS = 3.0
# The station must never go quiet for longer than this. Icecast drops a source
# that sends nothing for <source-timeout> (30 s in the icecast.xml that
# app.icecast_server renders for the bundled server; a standalone
# deploy/icecast.xml uses 10 s) and a dropped source takes the mount with it:
# an external player that tunes in then gets nothing at all -- it plays for a
# moment, gives up, and has to be stopped and started again -- while a player
# that was already connected is cut off. Everything that interrupts the audio
# (a pause, the failure backoff when the library is not mounted, an LLM writing
# the next DJ break, piper speaking it, an encoder starting up) is covered by
# _keepalive, which sends silence whenever nothing else has gone out for this
# long.
KEEPALIVE_GAP_S = 1.0
# How often the keep-alive looks. A clock read per tick, and short enough that
# silence resumes within a fraction of a second of any stall.
KEEPALIVE_TICK_S = 0.25
# silencedetect ignores silences shorter than its `d`, and must not be asked for
# 0: with d=0 it reports every single frame (measured: 600 KB of log for a 21 s
# file). This floor is well under any skip threshold, so the playhead below
# decides when a silence is long enough — which keeps the decision independent
# of how far the encoder has decoded ahead of the air.
SILENCE_PROBE_MIN_S = 2.0
# Longest overlap the crossfade controls accept. Beyond ~12 s a "crossfade" is
# two songs playing at once, and the incoming head is longer than most intros.
CROSSFADE_MAX_S = 12.0

# How long a song may hold the air while its level is still being measured.
# The encoder runs up to MAX_AHEAD_SECONDS ahead of the listeners' buffers, so
# a wait this size is inaudible; an unbounded one would be a gap.
GAIN_WAIT_S = 2.0
# Finished gain measurements kept at most (see _warm_gain) — a song is consumed
# as it starts, this only bounds a long uptime's worth of skipped tracks.
GAIN_CACHE_MAX = 64
# How often the silence monitor looks at the encoder's stderr.
SILENCE_POLL_S = 0.2
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)")
# ffmpeg's INFO banner and silencedetect's own lines: noise in a post-mortem
# (see _stderr_text). Matched against the raw line, indentation included.
_FFMPEG_NOISE_RE = re.compile(
    r"^(?:Input #|Output #|Stream mapping|  Stream |    Metadata|      encoder"
    r"|  Duration|  Metadata|Press \[q\]|size=|video:|  configuration"
    r"|\[silencedetect @)")


def _as_number(value: Any, fallback: float) -> float:
    """A config number that never raises: empty/junk -> ``fallback``."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _probe_seconds(path: str, timeout: float = 60.0) -> float | None:
    """The real length of ``path`` in seconds, or None if it cannot be measured.

    Decodes the file to the null muxer and reads ffmpeg's own clock. That is the
    only measurement that is right for every container the library accepts, and
    it is measured rather than estimated: ffprobe's header duration is minutes
    off for a VBR MP3 without a Xing header, and counting packets and
    multiplying by ONE frame size is only true for MPEG-1 layer III. Measured
    against ffmpeg's own decode of the same files: packet counting is exact for
    44.1 kHz MP3, 4x SHORT for FLAC and WAV (the crossfade then cut those tracks
    a quarter of the way in) and 13-20% long for OGG/AAC/Opus, and 2x long for
    a 22 kHz MP3 (so those boundaries never crossfaded at all).

    Never raises: an unreadable or unparseable file just has no known length,
    and the boundary plays as a plain cut.
    """
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", path, "-vn", "-f", "null", "-progress", "pipe:1", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout,
        )
        times = re.findall(rb"out_time_us=(\d+)", proc.stdout or b"")
        if times:
            return int(times[-1]) / 1e6
    except (OSError, ValueError, TypeError, IndexError,
            subprocess.SubprocessError) as exc:
        log.debug("could not measure %s: %s", path, exc)
    return None


def _stream_format() -> tuple[int, int, int]:
    """(bitrate_kbps, sample_rate, channels), tolerant of junk.

    These used to be ``int(config.get(...))`` at four call sites, i.e. a
    hand-edited/UI-saved "128k" raised ValueError inside ``_encode_args`` BEFORE
    ``_play_file``'s try/except: the broadcast loop then discarded one queue item
    per second forever, with no error in the UI and no failure-breaker backoff
    (a silent station that looked healthy).
    """
    bitrate = int(config.number("stream.bitrate_kbps", 128, 8, 320))
    rate = int(config.number("stream.sample_rate", 44100, 8000, 192000))
    channels = int(config.number("stream.channels", 2, 1, 8))
    return bitrate, rate, channels


class FrameAligner:
    """Splits a raw byte feed into complete MPEG audio frames.

    The broadcast stream must never contain partial frames: a frame cut in
    half by a killed encoder or by the burst replay makes every decoder
    (VLC, ffmpeg) emit "Header missing" / "Invalid data" glitches at that
    point — heard as choppiness. Every byte we broadcast is therefore a
    whole number of MPEG frames; a trailing partial frame at end-of-stream
    is discarded (the next track's first frame is a clean resync point).
    """

    # Layer III only (that is what the encoder is asked for). The tables differ
    # per MPEG version: MPEG-2/2.5 uses half-stepped bitrates, its own sample
    # rates, and 72 bytes per frame instead of 144. Guessing MPEG-1 numbers for
    # an MPEG-2 stream (any stream.sample_rate below 32000) mis-sized every
    # frame and cut the broadcast mid-frame — the one thing this class exists to
    # prevent.  keys: 1 = MPEG-1, 2 = MPEG-2, 25 = MPEG-2.5
    _BITRATES = {
        1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
        2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    }
    _SAMPLE_RATES = {
        1: [44100, 48000, 32000],
        2: [22050, 24000, 16000],
        25: [11025, 12000, 8000],
    }
    _VERSIONS = {0: 25, 2: 2, 3: 1}   # bit pattern -> MPEG version (1 is reserved)

    def __init__(self) -> None:
        self._buf = bytearray()

    @staticmethod
    def _frame_size(header: bytes) -> int | None:
        b0, b1, b2, _ = header
        if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
            return None
        if (b1 >> 1) & 0x03 != 1:
            return None  # Layer I/II — not what this app encodes
        version = FrameAligner._VERSIONS.get((b1 >> 3) & 0x03)
        if version is None:
            return None  # reserved version bits: a false sync, not a header
        bitrate_idx = (b2 >> 4) & 0x0F
        sr_idx = (b2 >> 2) & 0x03
        if bitrate_idx in (0, 15) or sr_idx == 3:
            return None  # free-format / reserved
        table = 1 if version == 1 else 2
        bitrate = FrameAligner._BITRATES[table][bitrate_idx] * 1000
        sample_rate = FrameAligner._SAMPLE_RATES[version][sr_idx]
        pad = (b2 >> 1) & 0x01
        return (144 if version == 1 else 72) * bitrate // sample_rate + pad

    def feed(self, data: bytes) -> bytes:
        """Append ``data``; return all complete frames contained in it."""
        self._buf.extend(data)
        out = bytearray()
        while True:
            if len(self._buf) < 4:
                break
            size = self._frame_size(self._buf[:4])
            if size is None:
                del self._buf[0]  # not a frame start: resync one byte at a time
                continue
            if len(self._buf) < size:
                break
            out.extend(self._buf[:size])
            del self._buf[:size]
        return bytes(out)

    def discard_leftover(self) -> None:
        """Drop the trailing partial frame (called at end-of-stream)."""
        self._buf.clear()


def _stderr_sink() -> Any:
    """A child's stderr sink that can never block the child.

    A pipe is the obvious choice and it is a trap: nothing reads it until the
    file is over, so once ffmpeg fills the ~64 KB pipe buffer it blocks inside
    write() — stdout stops and the broadcast hangs for every listener until
    somebody skips the track.
    """
    try:
        return tempfile.TemporaryFile()
    except OSError:
        return None


def _stderr_text(sink: Any, limit: int = 300) -> str:
    """What a child wrote to `_stderr_sink` worth reading, then close it.

    Filtered: when the encoder runs at INFO (it must, for silencedetect to be
    heard at all) the head of its stderr is the banner — input/output/stream
    mapping, encoder names, the closing size line — which would otherwise push
    the actual error out of the ``limit`` and turn every ffmpeg complaint into
    "Input #0, mp3, from ...".
    """
    if sink is None:
        return ""
    try:
        sink.seek(0)
        text = sink.read(64 * 1024).decode("utf-8", "replace")
    except (AttributeError, OSError, ValueError):
        return ""
    finally:
        try:
            sink.close()
        except (AttributeError, OSError):
            pass
    lines = [line for line in text.splitlines()
             if line.strip() and not _FFMPEG_NOISE_RE.match(line)]
    return "\n".join(lines)[:limit].strip()


class Listener:
    """One connected client.

    ``audience`` marks a real listener (a browser player, mpv, curl). The app's
    own Icecast relay also holds a /stream.mp3 connection — it must be served,
    but it must NOT count as somebody listening, or presence could never reach
    zero and the station would never pause itself.
    """

    __slots__ = ("queue", "id", "dropped", "audience")

    def __init__(self, listener_id: int, audience: bool = True) -> None:
        self.id = listener_id
        self.audience = audience
        self.queue: queue.Queue[bytes | None] = queue.Queue(maxsize=CLIENT_BUFFER_CHUNKS)
        self.dropped = False

    def put(self, data: bytes) -> None:
        try:
            self.queue.put_nowait(data)
        except queue.Full:
            # Client cannot keep up: drain half the buffer and continue rather
            # than blocking the transmitter for everyone else.
            if not self.dropped:
                log.warning("listener %s cannot keep up: dropping buffered audio",
                            self.id)
            self.dropped = True
            for _ in range(CLIENT_BUFFER_CHUNKS // 2):
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self.queue.put_nowait(data)
            except queue.Full:
                pass

    def close(self) -> None:
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass


class Broadcaster:
    def __init__(self) -> None:
        self._listeners: dict[int, Listener] = {}
        self._listener_seq = 0
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._skip = threading.Event()
        # A Skip that lands while NO process is running (the gap between items:
        # pop_next + refill + a DJ-break hand-off) has nothing to kill, and
        # _play_file clears _skip when it starts the next item — so the click was
        # silently lost. Remember it here and consume it in _run.
        self._skip_pending = threading.Event()
        self._paused = threading.Event()
        self._proc: subprocess.Popen | None = None
        # Presence watcher (app/listeners.py), attached at startup so state()
        # can report who is listening and who paused the station.
        self._watcher: Any = None
        # Cached silence, encoded once per stream format: what the keep-alive
        # broadcasts whenever nothing else is playing (see _keepalive).
        self._silence: bytes | None = None
        self._silence_key: tuple[int, int, int] | None = None
        # When the last chunk went out, when the next silence frame is due, and
        # the thread that keeps the air filled (see _keepalive).
        self._last_audio_at = 0.0
        self._next_silence_at = 0.0
        self._keepalive_thread: threading.Thread | None = None
        self._keepalive_warned = False
        # How much audio of the current item has actually gone out, in seconds.
        # This — never a wall clock — is the progress the UI shows: it stops
        # when the audio stops (a pause holds it, a stalled decoder too), where
        # `time.time() - started_at` kept the progress bar crawling through a
        # paused, silent song.
        self._played_seconds = 0.0
        # Rolling history of recent broadcast bytes (Icecast-style burst
        # buffer): replayed to new listeners so players start with a full
        # jitter buffer instead of starving for the first few seconds.
        # 256 chunks x 2KB = 512KB (~32s at 128kbps); we only replay the last
        # BURST_SECONDS worth.
        self._history: deque[bytes] = deque(maxlen=256)
        self._now_playing: dict[str, Any] = {
            "kind": "idle", "track": None, "dj_text": None,
            "duration": None,
        }
        # The last DJ phrase spoken, and the id of the track it announced.
        # The "DJ SAID" panel shows the phrase only while that announced track
        # is playing; when the next track starts (the relevant song has ended)
        # the panel clears. Without the id binding the phrase would either
        # vanish the instant the music began, or linger forever.
        self._last_dj_text: str | None = None
        self._dj_for_track_id: int | None = None
        self._listeners_changed: list[Callable[[], None]] = []
        self._on_change: list[Callable[[dict[str, Any]], None]] = []
        self._started_stream_at: float | None = None
        # Circuit breaker for a library that cannot be played at all (share not
        # mounted, folder moved): consecutive failures + the message shown in
        # the UI. Without it the loop spins at ~1000 pops/s.
        self._consecutive_failures = 0
        self._playback_error: str | None = None
        # True while the library looks unmounted (see _note_unplayable). Only
        # here so the "not there to be judged" error is logged once per outage.
        self._library_gone = False
        # When the missing-flag heal last ran, so the empty-queue path cannot
        # run it on every five seconds of idle tone.
        self._healed_at = 0.0
        # Silent stretches the current track has reported, in file seconds:
        # [start, end] with end = math.inf while the stretch is still open.
        # Written by the per-file silence monitor and read by the broadcast loop,
        # which owns the skip decision (see _silence_due). Spans, not just the
        # currently-open one: the decoder runs up to MAX_AHEAD_SECONDS ahead of
        # the air, so by the time the air has carried the configured number of
        # seconds of a silence the decoder has usually already left it.
        self._silence_lock = threading.Lock()
        self._silence_spans: list[list[float]] = []
        # Bumped on every reset: a monitor thread that outlived its item (the
        # join in _play_file is a timeout) must not write its file's timestamps
        # into the next item's spans, where a small old start would look like
        # dead air in a song that is playing fine.
        self._silence_gen = 0
        # Trusted lengths for crossfades, keyed by (path, size, mtime) so a
        # rescan that replaces a file is measured again instead of cut at its
        # predecessor's length. Only ffprobe's packet count (and DJ clips, whose
        # length the TTS service told us) goes in here -- never the catalogue's
        # header estimate, which can be minutes off on a VBR file.
        self._dur_lock = threading.Lock()
        self._dur_cache: dict[tuple[str, int, int], float] = {}
        self._dur_pending: set[str] = set()
        # The tail this item left unplayed, waiting for the next item to fade
        # into it: {"path", "offset", "fade", "prev_gain_db"}. Set only when the
        # item was cut short on purpose for a crossfade.
        self._handoff: dict[str, Any] | None = None
        # Fixed gains being measured in the background, keyed by track (see
        # _warm_gain): the event says "the number is ready", _gain_done holds
        # it until the song starts. They exist so a measurement never delays
        # the air, and so a song never plays on a chain that rides its level
        # just because the number was not ready yet.
        self._gain_lock = threading.Lock()
        self._gain_jobs: dict[tuple[str, Any], threading.Event] = {}
        self._gain_done: dict[tuple[str, Any], float | None] = {}

    # --- listener registry ------------------------------------------------

    def add_listener(self, audience: bool = True) -> Listener:
        """Register a client. ``audience=False`` for the app's own relay."""
        # The burst is measured in BYTES of audio, not in history entries.
        # Entries are CHUNK-sized while a song plays (0.13 s at 128 kbps), but
        # the keep-alive and the idle tone append a whole second as ONE entry —
        # so counting entries handed a listener that connected to a paused (or
        # just-started) station a couple of dozen seconds of silence, which its
        # player then had to play out before the music it asked for arrived.
        # Measured on a paused station at 128 kbps: 26.6 s received where
        # BURST_SECONDS (3 s) was intended, and it grows with the bitrate
        # (46 s at 256 kbps). The last entry may overshoot by up to one entry.
        budget = int(BURST_SECONDS * self._bytes_per_second())
        with self._lock:
            self._listener_seq += 1
            listener = Listener(self._listener_seq, audience=audience)
            # Nothing is on the air (paused for want of listeners, or idle with
            # nothing playable): the history is silence, so priming the buffer
            # with it would only make this listener wait through it. The
            # keep-alive feeds the connection a second at a time meanwhile.
            kind = (self._now_playing or {}).get("kind")
            priming = not self._paused.is_set() and kind in ("track", "dj")
            burst: list[bytes] = []
            total = 0
            for item in (reversed(self._history) if priming else ()):
                if total >= budget:
                    break
                burst.append(item)
                total += len(item)
            for item in reversed(burst):
                listener.put(item)
            self._listeners[listener.id] = listener
        self._notify_change()
        self._notify_listeners_changed()
        return listener

    def remove_listener(self, listener: Listener) -> None:
        with self._lock:
            self._listeners.pop(listener.id, None)
        listener.close()
        self._notify_change()
        self._notify_listeners_changed()

    def listener_count(self) -> int:
        """How many people are listening (the app's own relay does not count)."""
        with self._lock:
            return sum(1 for listener in self._listeners.values() if listener.audience)

    def connection_count(self) -> int:
        """Every open /stream.mp3 connection, the app's own relay included."""
        with self._lock:
            return len(self._listeners)

    def under_limit(self, limit: int) -> bool:
        """True when another listener may connect (``limit`` <= 0 = unlimited).

        Each connection costs a socket, a task and a bounded buffer, so an
        internet-reachable port needs a ceiling; without one, opening thousands
        of connections is a trivial way to exhaust the box.
        """
        if limit <= 0:
            return True
        return self.connection_count() < limit

    def on_listeners_changed(self, callback: Callable[[], None]) -> None:
        """Called when a listener connects or leaves (never on a track change).

        The presence watcher uses this to react the instant a browser connects
        instead of waiting for its next tick.
        """
        self._listeners_changed.append(callback)

    def _notify_listeners_changed(self) -> None:
        for callback in list(self._listeners_changed):
            try:
                callback()
            except Exception:
                log.debug("listeners-changed callback failed", exc_info=True)

    def set_listener_watcher(self, watcher: Any) -> None:
        """Attach the presence watcher so ``state()`` can report it."""
        self._watcher = watcher

    def _broadcast(self, data: bytes) -> None:
        with self._lock:
            # Stamped here, not by the callers: every path that puts audio on
            # the wire (a track, a DJ break, the idle tone, the keep-alive's
            # silence) goes through this method, so the keep-alive can never
            # send a second of silence on top of audio that just left.
            self._last_audio_at = time.monotonic()
            listeners = list(self._listeners.values())
            self._history.append(data)
        for listener in listeners:
            listener.put(data)

    # --- observers --------------------------------------------------------

    def on_change(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._on_change.append(callback)

    def _notify_change(self) -> None:
        state = self.state()
        for callback in list(self._on_change):
            try:
                callback(state)
            except Exception:
                log.debug("on_change callback failed", exc_info=True)

    # --- transport controls -----------------------------------------------

    def skip(self) -> None:
        self._skip.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        else:
            # Between items: nothing to kill, so remember the request for the
            # item that is about to start (see _run).
            self._skip_pending.set()

    def pause(self) -> None:
        """Pause = broadcast silence, keeping every client connected."""
        self._paused.set()
        self._notify_change()

    def resume(self) -> None:
        self._paused.clear()
        self._notify_change()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # --- encoding ---------------------------------------------------------

    @staticmethod
    def _gain_filter(gain_db: float | None) -> str:
        """The audio filter that sets this item's level — ONE fixed gain.

        A song plays at the gain ``app/loudness.py`` measured for it, as a
        constant multiplier for its whole length: nothing rides, nothing ramps
        in. ``None`` means "leave the level alone" — normalization is switched
        off, or the item is a DJ clip, which is mastered (loudnorm + trim) when
        it is rendered and cached.

        There is deliberately NO dynamic ``loudnorm`` here. Single-pass loudnorm
        adjusts the gain as it goes: it pumps inside a song (quiet passages
        lifted), it ramps in at every track start, and on a crossfade the two
        sides were ridden independently, so the level jumped in the overlap.
        """
        if gain_db is None:
            return "anull"
        try:
            value = float(gain_db)
        except (TypeError, ValueError):
            return "anull"
        if not loudness.settings()["enabled"] or abs(value) < 0.005:
            return "anull"
        return f"volume={value:.2f}dB"

    def _silence_settings(self) -> tuple[float, int]:
        """(skip seconds, silence threshold dBFS) — 0 seconds means off."""
        limit = _as_number(config.get("playback.silence_skip_s", 10), 10.0)
        threshold = _as_number(config.get("playback.silence_db", -50), -50.0)
        return max(0.0, limit), int(max(-100.0, min(-1.0, threshold)))

    def _silence_filter(self) -> str | None:
        """The ffmpeg analysis filter, or None when dead-air skipping is off."""
        limit, threshold = self._silence_settings()
        if limit <= 0:
            return None
        probe = min(SILENCE_PROBE_MIN_S, limit)
        return f"silencedetect=noise={threshold}dB:d={probe:g}"

    def _align_filter(self) -> str:
        """Force both sides of a crossfade onto the stream's own format.

        ``acrossfade`` refuses inputs that differ in sample rate or layout, and
        a library mixes 44.1/48 kHz stereo with mono rips: aligning each input
        first means the filter only ever sees one format.
        """
        _bitrate, rate, channels = _stream_format()
        layout = "stereo" if channels == 2 else "mono"
        return (f"aresample={rate},"
                f"aformat=sample_fmts=fltp:channel_layouts={layout}")

    def _encode_args(self, path: str, gain_db: float | None = None,
                     prelude: dict[str, Any] | None = None) -> list[str]:
        """ffmpeg argv for one item, optionally opening with a crossfade.

        With ``prelude`` the command takes two inputs: the last ``fade`` seconds
        of the previous item and this file from its start, mixes them with
        ``acrossfade`` (equal-power `qsin`: no dip, no bump), and then plays
        the rest of this file. Both sides are processed by their own fixed gain
        (``_gain_filter`` — the outgoing song's own number, the incoming song's
        own number, the DJ's untouched clip), so the overlap is at the same
        level as the audio either side of it and nothing rides during the fade.
        Dead-air detection stays on this file's own input, ahead of the gain
        stage, so a quietly mastered track cannot look silent.
        """
        bitrate, rate, channels = _stream_format()
        silence = self._silence_filter()
        # silencedetect reports at INFO; with -loglevel error it would say
        # nothing at all. -nostats keeps the progress line (and the file it
        # writes to) out of it.
        level = "info" if silence else "error"
        head = [
            "ffmpeg", "-hide_banner", "-loglevel", level, "-nostats", "-nostdin",
        ]
        tail = [
            "-c:a", "libmp3lame", "-b:a", f"{bitrate}k",
            "-ar", str(rate), "-ac", str(channels),
            "-f", "mp3", "-write_xing", "0", "-id3v2_version", "0",
            "pipe:1",
        ]
        if prelude:
            fade = float(prelude.get("fade") or 0.0)
            offset = float(prelude.get("offset") or 0.0)
            align = self._align_filter()
            # A `-ss`-seeked MP3 tail is a frame or two short of the arithmetic,
            # and acrossfade refuses an input shorter than `d` -- it then emits
            # nothing at all (measured: an empty stream, not an error). Pad and
            # trim to exactly `fade`: the real tail is kept untouched, and only a
            # genuinely short tail gets silence appended.
            tail_fit = (f"apad=pad_dur={fade:.3f},atrim=duration={fade:.3f},"
                        f"asetpts=PTS-STARTPTS")
            # The outgoing side gets exactly the treatment it had while it was
            # playing (its own fixed gain, or the DJ's untouched clip), so the
            # overlap does not step in level at the hand-off.
            first = f"{tail_fit},{self._gain_filter(prelude.get('prev_gain_db'))},{align}"
            second = [self._gain_filter(gain_db), align]
            if silence:
                # Measure the source, ahead of the gain stage (pass-through).
                second.insert(0, silence)
            # qsin/qsin = equal POWER (cos/sin of a quarter turn, i.e. the two
            # gains squared sum to 1). The default tri/tri is equal GAIN, and
            # two different songs are uncorrelated, so their powers add to 0.5
            # in the middle: measured through this encoder, tri/tri dipped
            # -2.9 dB at the centre of every crossfade while qsin/qsin measured
            # flat (0.0 dB) across the whole overlap.
            chains = [
                f"[0:a]{first}[xf0]",
                f"[1:a]{','.join(second)}[xf1]",
                f"[xf0][xf1]acrossfade=d={fade:.3f}:c1=qsin:c2=qsin[out]",
            ]
            return [
                *head,
                "-ss", f"{offset:.3f}", "-i", str(prelude.get("path")),
                "-i", path,
                "-filter_complex", ";".join(chains), "-map", "[out]",
                *tail,
            ]
        filters = [self._gain_filter(gain_db)]
        if silence:
            # Measure the file as it is, ahead of the gain stage: the threshold
            # is a property of the recording, so changing the loudness settings
            # cannot move what counts as dead air. silencedetect passes the
            # audio through untouched.
            filters.insert(0, silence)
        return [
            *head,
            "-i", path,
            "-vn", "-map", "0:a:0",
            "-af", ",".join(filters),
            *tail,
        ]

    def _bytes_per_second(self) -> float:
        return _stream_format()[0] * 1000.0 / 8.0

    # --- crossfade --------------------------------------------------------

    def _fade_settings(self) -> tuple[float, float]:
        """(song -> song, anything involving the DJ) fade seconds; 0 = hard cut."""
        song = _as_number(config.get("stream.crossfade_s", 2.0), 2.0)
        dj_fade = _as_number(config.get("dj.crossfade_s", 0.5), 0.5)
        return (min(CROSSFADE_MAX_S, max(0.0, song)),
                min(CROSSFADE_MAX_S, max(0.0, dj_fade)))

    @staticmethod
    def _fade_for(prev_kind: str | None, next_kind: str | None,
                  song: float, dj_fade: float) -> float:
        """Which setting a boundary uses: an overlap with the DJ is its own knob.

        A missing kind (nothing before, nothing after) means this is the edge of
        the station's output, not a boundary between two items.
        """
        if not prev_kind or not next_kind:
            return 0.0
        if prev_kind == "dj" or next_kind == "dj":
            return dj_fade
        return song

    def known_duration(self, path: str) -> float | None:
        """A length we can trust for ``path``, or None if it has not been measured.

        Deliberately never the catalogue's header estimate: a VBR file without a
        Xing header reports a length that can be minutes off, and cutting a song
        that far from its end would truncate real music. Only what ffprobe
        actually counted (or a DJ clip, whose length the TTS service reported and
        we rendered ourselves) is trusted.
        """
        try:
            info = os.stat(path)
        except OSError:
            return None
        key = (path, info.st_size, int(info.st_mtime))
        with self._dur_lock:
            cached = self._dur_cache.get(key)
        return cached

    def _remember_duration(self, path: str, seconds: float) -> None:
        if seconds <= 0:
            return
        try:
            info = os.stat(path)
        except OSError:
            return
        with self._dur_lock:
            self._dur_cache[(path, info.st_size, int(info.st_mtime))] = seconds

    def probe_duration(self, path: str, meta_duration: Any = None,
                       trust_meta: bool = False) -> None:
        """Learn ``path``'s real length in the background, once.

        ``ffprobe -count_packets`` walks the real packets, which is the only way
        to get an honest length out of a VBR MP3 whose header lies. It runs off
        the broadcast thread while the item is already playing, so its cost (one
        pass over the file) never delays the air.
        """
        if not path or self.known_duration(path) is not None:
            return
        if trust_meta and meta_duration:
            try:
                seconds = float(meta_duration)
            except (TypeError, ValueError):
                seconds = 0.0
            if seconds > 0:
                self._remember_duration(path, seconds)
                return
        with self._dur_lock:
            if path in self._dur_pending:
                return
            self._dur_pending.add(path)

        def work() -> None:
            try:
                seconds = _probe_seconds(path)
                if seconds:
                    self._remember_duration(path, seconds)
            except Exception:  # noqa: BLE001 - a measurement must never escape
                log.debug("duration probe for %s failed", path, exc_info=True)
            finally:
                with self._dur_lock:
                    self._dur_pending.discard(path)

        threading.Thread(target=work, name="vdj-duration", daemon=True).start()

    def _silence_frames(self) -> bytes:
        """One second of MP3 silence as whole frames, cached per format.

        This is what a pause broadcasts (see ``_pause_hold``). Anullsrc goes
        through the same aligner as real audio so the stream never carries a
        partial frame, and the format follows the stream config, so changing
        bitrate/sample rate re-encodes instead of mixing formats.
        """
        bitrate, rate, channels = _stream_format()
        key = (bitrate, rate, channels)
        if self._silence is not None and self._silence_key == key:
            return self._silence
        args = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i",
            f"anullsrc=r={rate}:cl={'stereo' if channels == 2 else 'mono'}",
            "-t", "1", "-c:a", "libmp3lame", "-b:a", f"{bitrate}k",
            "-ar", str(rate), "-ac", str(channels),
            "-f", "mp3", "-write_xing", "0", "-id3v2_version", "0", "pipe:1",
        ]
        try:
            proc = subprocess.run(args, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=20)
            raw = proc.stdout or b""
        except Exception:
            log.warning("could not generate pause silence", exc_info=True)
            return b""
        frames = FrameAligner().feed(raw)  # whole frames only
        self._silence, self._silence_key = frames, key
        return frames

    def _pause_hold(self) -> None:
        """Wait out a pause; ``_keepalive`` keeps the station on air.

        This deliberately sends nothing itself. The audio a paused station
        broadcasts *is* silence, but it must not have two owners: a pause, an
        LLM writing the next DJ break, piper speaking it and the failure
        backoff all need the same guarantee, and two senders would put two
        seconds of audio on the wire per second — growing a latency cushion on
        every listener that never comes back down.
        """
        while self._paused.is_set() and not self._stop.is_set():
            time.sleep(0.05)

    # --- keep-alive -------------------------------------------------------

    def _keepalive_tick(self, now: float) -> bool:
        """Broadcast a second of silence if nothing has gone out recently.

        Split out of the thread loop so the guarantee is testable without
        sleeping. Returns True when frames were sent.
        """
        if now - self._last_audio_at < KEEPALIVE_GAP_S:
            # Something is playing: nothing is owed, so silence must never go
            # out on top of it. Anchor the next silence to that audio — with
            # max(), so that ticking inside the gap cannot walk the deadline
            # forward and halve the audio a stalled station sends.
            self._next_silence_at = max(
                self._next_silence_at, self._last_audio_at + KEEPALIVE_GAP_S)
            return False
        if now < self._next_silence_at:
            return False
        frames = self._silence_frames()
        if not frames:
            self._next_silence_at = now + KEEPALIVE_GAP_S
            if not self._keepalive_warned:
                self._keepalive_warned = True
                log.error("cannot keep the station on air: no silence frames to "
                          "send, so Icecast will time the source out and drop "
                          "the mount (external players then get no stream)")
            return False
        self._broadcast(frames)
        # Advance the deadline by exactly one gap, not from `now`: the audio a
        # stalled station sends has to be real time. Sending 1 s every 1.1 s
        # (a tick's jitter, each time) would slowly drain every listener's
        # cushion — the pause that ran for 32 h before the library was
        # unmounted would have leaked minutes of it.
        self._next_silence_at += KEEPALIVE_GAP_S
        if self._next_silence_at < now:  # fell behind: re-anchor, never burst
            self._next_silence_at = now + KEEPALIVE_GAP_S
        return True

    def _keepalive(self) -> None:
        """Never let the station go silent for longer than KEEPALIVE_GAP_S.

        The stream Icecast relays is what keeps the mount alive, and every
        stall in the broadcast loop used to leave it idle for long enough to
        trip ``source-timeout``: the backoff after a run of unplayable files (up
        to 30 s, measured against the real server — the pusher's socket was
        broken off exactly that long after the library went missing), the LLM
        writing a DJ break and piper speaking it (which is precisely the path a
        resuming listener waits on), an encoder starting up, a pause. When the
        source is dropped the mount disappears with it, so an external player
        connecting at that moment gets nothing and has to be restarted by hand
        once the source is back.

        Sending silence whenever nothing else is playing makes "there is always
        a stream on the mount" true for all of those at once.
        """
        while not self._stop.is_set():
            if self._stop.wait(KEEPALIVE_TICK_S):
                break
            try:
                self._keepalive_tick(time.monotonic())
            except Exception:  # never let the guarantee die with the thread
                log.debug("keep-alive failed", exc_info=True)

    def _note_true_duration(self, kind: str, meta: dict[str, Any], played: float,
                            returncode: int | None, reason: str) -> None:
        """Replace a track's guessed length with the one we just measured.

        The scanner stores mutagen's header estimate, which is wrong for VBR
        files without a Xing header — often by a minute or more. The UI's
        progress bar then reaches 100% while the song is still playing. A full
        decode measures the file exactly (bytes broadcast / bytes per second),
        so keep it: the scanner only rewrites `duration` for files whose size or
        mtime changed, so this survives a rescan.
        """
        if kind != "track" or reason != "eof" or returncode != 0 or played < 1.0:
            return
        track = meta.get("track") or {}
        track_id = track.get("id")
        if not track_id:
            return
        stored = track.get("duration")
        if stored and abs(played - float(stored)) <= max(3.0, 0.03 * float(stored)):
            return  # the header estimate was close enough
        try:
            db.set_duration(int(track_id), played)
            log.info("track %s measured at %.1fs (catalogue said %s)",
                     track_id, played, stored)
        except Exception:
            log.debug("could not store the measured duration", exc_info=True)

    def _note_unplayable(self, kind: str, meta: dict[str, Any], path: str) -> None:
        """Take a track whose file is gone out of the playable pool.

        A missing file makes ``_play_file`` return instantly, so without this the
        broadcast loop consumes the whole queue in a fraction of a second,
        refills, and repeats — forever. Every refill also stamps new DJ talks,
        so the LLM gets hammered while the station plays nothing. Flagging the
        row (``missing = 1``) removes it from ``query_tracks`` so each dead file
        costs exactly one attempt; a rescan then deletes the row properly.

        A stale share (NFS mount gone, disk unmounted) makes *every* file look
        missing, and the flag is permanent until a rescan — so one unmounted
        night drains the playable pool a few tracks at a time, and the station
        slowly goes silent even after the share is back (142 rows were lost that
        way). The file's own folder is the discriminator: present means this
        file really is gone, absent means the library is not there to be judged.
        """
        if kind != "track":
            return  # a missing DJ clip is a cache artifact, not a library row
        try:
            share_present = Path(path).parent.is_dir()
        except OSError:
            share_present = False
        if not share_present:
            if not self._library_gone:
                self._library_gone = True
                log.error("music library looks unmounted (%s is not there) — not "
                          "marking tracks missing while it is away",
                          Path(path).parent)
            return
        track_id = (meta.get("track") or {}).get("id")
        if not track_id:
            return
        try:
            db.mark_missing(int(track_id))
        except Exception:
            log.debug("could not flag missing track %s", track_id, exc_info=True)

    def _register_failure(self, path: str) -> float:
        """Count a consecutive playback failure; return how long to back off.

        Returns 0 while below the breaker threshold. Past it, the delay grows
        exponentially (capped), which stops a mass-missing library from
        spinning the CPU, spamming the log and re-triggering refills (and thus
        DJ-break LLM calls) thousands of times per minute.
        """
        self._consecutive_failures += 1
        if self._consecutive_failures < FAILURE_BREAKER:
            return 0.0
        self._playback_error = (
            f"{self._consecutive_failures} queued files in a row could not be "
            f"played (last: {Path(path).name}) — is the music library mounted?"
        )
        log.error("playback stalled: %s", self._playback_error)
        return min(2.0 ** (self._consecutive_failures - FAILURE_BREAKER), 30.0)

    def _register_success(self) -> None:
        recovered = bool(self._consecutive_failures or self._playback_error)
        if recovered:
            log.info("playback recovered after %d failed file(s)",
                     self._consecutive_failures)
        self._consecutive_failures = 0
        self._playback_error = None
        self._library_gone = False
        if recovered:
            self._heal_missing_flags()

    def _heal_missing_flags(self) -> None:
        """Put tracks that are back on disk into the playable pool again.

        ``missing = 1`` excludes a row until a rescan, so an outage that flagged
        rows would outlive the outage: the share comes back, the catalogue still
        refuses those tracks. Every flagged row whose file exists again rejoins
        the pool. Off-thread: the broadcast loop must never wait on the share it
        just recovered from.
        """
        def work() -> None:
            try:
                rows = db.missing_rows()
                back = [track_id for track_id, path in rows if Path(path).exists()]
                if back:
                    db.clear_missing(back)
                    log.info("library is back: %d of %d flagged track(s) returned "
                             "to the playable pool", len(back), len(rows))
            except Exception:  # a heal must never kill its thread's purpose
                log.debug("could not heal missing-track flags", exc_info=True)

        self._healed_at = time.monotonic()
        threading.Thread(target=work, name="vdj-heal-missing", daemon=True).start()

    def _heal_missing_flags_if_flagged(self) -> None:
        """Retry the heal from the empty-queue path, at most once a minute.

        The recovery heal fires on the first file that plays — which a fully
        drained pool can never produce (no playable track → idle tone → no
        success → no heal). So the idle path retries it, and a pool emptied by
        an old outage refills itself as soon as the library is there again
        instead of waiting for a manual rescan.
        """
        if time.monotonic() - self._healed_at < 60.0:
            return
        self._heal_missing_flags()

    def _watch_silence(self, sink: Any, done: threading.Event) -> None:
        """Follow ffmpeg's silencedetect output for the file being played.

        The encoder's stderr lands in a temporary file (a pipe would block it
        once full), so this reads that file forward and keeps the start time of
        the current silence. It decides nothing: the broadcast loop does, against
        the audio it has actually sent — see ``_silence_due``.
        """
        leftover = ""
        position = 0
        gen = self._silence_gen
        while not done.wait(SILENCE_POLL_S):
            try:
                sink.seek(position)
                chunk = sink.read()
                position = sink.tell()
            except (AttributeError, OSError, ValueError):
                return  # the sink was closed: the file is over
            if not chunk:
                continue
            text = leftover + chunk.decode("utf-8", "replace")
            leftover = text[text.rfind("\n") + 1:]  # an unfinished line
            for line in text.splitlines():
                start = _SILENCE_START_RE.search(line)
                if start:
                    self._silence_begin(float(start.group(1)), gen)
                elif (end := _SILENCE_END_RE.search(line)):
                    self._silence_finish(float(end.group(1)), gen)

    def _silence_begin(self, at: float, gen: int | None = None) -> None:
        """The decoder entered a silent stretch at file time ``at``."""
        with self._silence_lock:
            if gen is not None and gen != self._silence_gen:
                return  # a monitor from an earlier item, still winding down
            self._silence_spans.append([at, math.inf])

    def _silence_finish(self, at: float, gen: int | None = None) -> None:
        """The decoder left the open silent stretch at file time ``at``."""
        with self._silence_lock:
            if gen is not None and gen != self._silence_gen:
                return
            for span in reversed(self._silence_spans):
                if span[1] == math.inf:
                    span[1] = at
                    return

    def _silence_reset(self) -> None:
        with self._silence_lock:
            self._silence_spans.clear()
            self._silence_gen += 1

    def _silence_span_due(self, played: float) -> float | None:
        """Start of the silence that has now been on the air long enough, or None.

        Counts seconds the AIR has carried, not seconds the decoder has: the
        encoder runs up to ``MAX_AHEAD_SECONDS`` ahead of the listener, so a
        silence is already over in decode time when the air reaches the skip
        threshold. That is why the spans are kept after they close — using only
        the currently-open stretch meant a silence shorter than
        ``limit + MAX_AHEAD_SECONDS`` was never skipped at all (measured: a 12 s
        gap with the default 10 s limit played straight through, and a track
        with a 12 s silent intro was not cut).
        """
        limit, _ = self._silence_settings()
        if not limit:
            return None
        with self._silence_lock:
            # A span that is closed and already behind the air can never grow.
            self._silence_spans[:] = [
                span for span in self._silence_spans if span[1] > played]
            spans = [tuple(span) for span in self._silence_spans]
        for start, end in spans:
            if start >= played:
                continue
            if min(played, end) - start >= limit:
                return start
        return None

    def _silence_due(self, played: float) -> bool:
        """True once the air has carried ``silence_skip_s`` of this track's silence."""
        return self._silence_span_due(played) is not None

    def _crossfade_due(self, path: str, played: float, reserve: float,
                       kind: str, gain_db: Any) -> bool:
        """Stop this item early, leaving ``reserve`` seconds for the next one.

        Returns True when the item was cut for a crossfade (and records the tail
        for the next item to fade into). Requires a *measured* length: a wrong
        one would truncate the song, so an unmeasured file simply plays to the
        end and the next item starts with a plain cut.
        """
        total = self.known_duration(path)
        if total is None or total < reserve * 2:
            return False  # not measured yet, or too short to give a tail away
        if played < total - reserve:
            return False
        self._handoff = {
            "path": path,
            "offset": max(0.0, total - reserve),
            "fade": reserve,
            "prev_gain_db": gain_db,
            "prev_kind": kind,
        }
        log.info("crossfading out of %s %.1fs before its end (%.2fs overlap)",
                 Path(path).name, reserve, reserve)
        return True

    def _warm_gain(self, track: dict[str, Any]) -> threading.Event:
        """Start measuring a song's fixed gain in the background (idempotent).

        One whole-file ebur128 pass costs ~1.25 s for a 4-minute MP3. Starting
        it while something else is still on air means the song knows its gain
        before it is due, so the air never waits for it (see ``_track_gain``).
        """
        key = self._gain_key(track)
        if not loudness.settings()["enabled"]:
            done = threading.Event()
            done.set()          # nothing to measure: the filter is anull anyway
            return done
        with self._gain_lock:
            event = self._gain_jobs.get(key)
            if event is not None:
                return event
            event = threading.Event()
            self._gain_jobs[key] = event
            # Bounded: a long uptime plays (and skips) thousands of tracks, so
            # finished measurements are forgotten past GAIN_CACHE_MAX entries.
            for old in list(self._gain_jobs):
                if len(self._gain_jobs) <= GAIN_CACHE_MAX:
                    break
                if self._gain_jobs[old].is_set():
                    self._gain_jobs.pop(old, None)
                    self._gain_done.pop(old, None)

        def run() -> None:
            try:
                value = loudness.ensure_gain(track)
            except Exception:  # noqa: BLE001 - a measurement never stops the air
                log.exception("could not measure the gain of %s",
                              track.get("path"))
                value = 0.0
            with self._gain_lock:
                self._gain_done[key] = value
            event.set()

        threading.Thread(target=run, name="vdj-gain", daemon=True).start()
        return event

    @staticmethod
    def _gain_key(track: dict[str, Any]) -> tuple[str, Any]:
        """Cache key for a track's pending measurement (a row id when known)."""
        if track.get("id") is not None:
            return ("id", track["id"])
        return ("path", track.get("path"))

    def _track_gain(self, meta: dict[str, Any]) -> float | None:
        """The fixed gain this song plays at, resolved before ffmpeg starts.

        Waits for the background measurement at most ``GAIN_WAIT_S``: the
        encoder is allowed to run ``MAX_AHEAD_SECONDS`` ahead of the air, so a
        short wait is inaudible, while an unbounded one would be a gap. If the
        measurement is still running after that, the song airs untouched and
        the finished number is used next time it plays.
        """
        track = meta.get("track") or {}
        if not loudness.settings()["enabled"]:
            return None
        key = self._gain_key(track)
        event = self._warm_gain(track)
        if not event.wait(timeout=GAIN_WAIT_S):
            log.warning("gain for %s is still being measured; airing it at the "
                        "file's own level", Path(str(track.get("path"))).name)
            return 0.0
        with self._gain_lock:
            value = self._gain_done.pop(key, 0.0)
            self._gain_jobs.pop(key, None)
        return value

    def _warm_gain_ahead(self) -> None:
        """Measure the next queued song's gain while the current one plays."""
        try:
            upcoming = SCHEDULER.peek(1)
        except Exception:  # noqa: BLE001 - never stall the air over a peek
            return
        if not upcoming:
            return
        track = upcoming[0].get("track") or {}
        if track.get("id") is not None or track.get("path"):
            self._warm_gain(track)

    def _play_file(self, path: str, kind: str, meta: dict[str, Any],
                   prelude: dict[str, Any] | None = None,
                   reserve: float = 0.0) -> bool:
        """Stream one file to all listeners, paced in real time.

        ``prelude`` opens this item with a crossfade from the previous item's
        unplayed tail (see ``_encode_args``); ``reserve`` is how many seconds of
        THIS item's tail must be left for the next one to fade into.
        """
        if not Path(path).exists():
            log.warning("missing media file: %s", path)
            self._note_unplayable(kind, meta, path)
            return False

        self._skip.clear()
        self._handoff = None
        self._silence_reset()
        # Music plays at the fixed gain measured for it, for the whole song
        # (measured on demand if the background pass has not graded it yet).
        # The DJ voice is left alone: its clip was mastered at render time
        # (loudnorm + dj.gain_db trim), so it is already at the common level.
        gain_db = None
        if kind == "track":
            gain_db = self._track_gain(meta)
        # Learn this item's real length while it plays, so the tail it has to
        # leave for a crossfade is measured rather than guessed. DJ clips carry a
        # length the TTS service reported for audio we rendered ourselves, which
        # is trustworthy on its own.
        self.probe_duration(path, meta.get("duration"), trust_meta=(kind == "dj"))
        args = self._encode_args(path, gain_db=gain_db, prelude=prelude)
        err_sink = _stderr_sink()
        try:
            proc = subprocess.Popen(
                args, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL if err_sink is None else err_sink,
                bufsize=0,
            )
        except OSError as exc:
            log.error("failed to launch ffmpeg: %s", exc)
            _stderr_text(err_sink, 0)  # closes the sink
            return False

        self._proc = proc
        # Follow the encoder's silence report while the file plays. Music only: a
        # DJ talk is speech, and the idle tone is silence by construction.
        silence_done: threading.Event | None = None
        silence_thread: threading.Thread | None = None
        if kind == "track" and err_sink is not None and self._silence_filter():
            silence_done = threading.Event()
            silence_thread = threading.Thread(
                target=self._watch_silence, args=(err_sink, silence_done),
                name="vdj-silence", daemon=True)
            silence_thread.start()
        with self._lock:  # one atomic switch-over for state()'s readers
            self._played_seconds = 0.0
            self._now_playing = {
                "kind": kind,
                "track": meta.get("track"),
                "dj_text": meta.get("dj_text"),
                "program": meta.get("program"),
                "duration": meta.get("duration"),
            }
        # A DJ break carries the spoken phrase and the id of the track it
        # introduces; remember both so the UI can show the phrase for exactly
        # the duration of that track. The binding is overwritten by the next
        # DJ break, and a non-matching track id simply stops showing it
        # (handled in state()), so we never need to clear it explicitly.
        if meta.get("dj_text") and meta.get("track"):
            self._last_dj_text = meta["dj_text"]
            self._dj_for_track_id = meta["track"].get("id")
        self._notify_change()
        # Push the now-playing title to Icecast off-thread (best-effort): a
        # slow/unreachable Icecast admin API must never stall the broadcast
        # loop, which would underrun the pusher and can drop Winamp listeners.
        icecast_metadata.push_async(kind, meta)

        bps = self._bytes_per_second()
        sent = 0
        start = time.monotonic()
        aligner = FrameAligner()
        reason = "eof"
        try:
            while not self._stop.is_set() and not self._skip.is_set():
                raw = proc.stdout.read(CHUNK)
                if not raw:
                    break
                data = aligner.feed(raw)
                if not data:
                    continue

                # Pace: keep a MAX_AHEAD_SECONDS cushion of audio ahead of
                # real time so client-side jitter buffers (VLC's 1s network
                # cache) never run dry on scheduler jitter or track changes.
                while not self._stop.is_set() and not self._skip.is_set():
                    ahead = (sent / bps) - (time.monotonic() - start)
                    if ahead <= MAX_AHEAD_SECONDS:
                        break
                    time.sleep(min(ahead - MAX_AHEAD_SECONDS, 0.25))

                if self._paused.is_set():
                    # Hold the decoder where it is (so resuming continues the
                    # same track). The air time is the keep-alive's job. The
                    # progress counter is deliberately NOT advanced here: the
                    # audio is not moving, so neither is the UI's bar.
                    self._pause_hold()
                    start = time.monotonic() - (sent / bps)

                self._broadcast(data)
                sent += len(data)
                with self._lock:
                    self._played_seconds = sent / bps
                    played_seconds = self._played_seconds
                if reserve > 0 and self._crossfade_due(path, played_seconds, reserve,
                                                       kind, gain_db):
                    break
                silence_from = self._silence_span_due(sent / bps)
                if silence_from is not None:
                    # Dead air: an album's hidden gap, a silent tail, or a file
                    # that decodes to nothing. Skipping is deliberate, so it goes
                    # through the same path as the Skip button (the caller treats
                    # a skipped item as played, not as a failure).
                    limit, _ = self._silence_settings()
                    log.info("skipping %s: %.0fs of silence from %.1fs",
                             Path(path).name, limit, silence_from)
                    self._skip.set()
                    break
        except Exception:
            reason = "error"
            log.exception("error while streaming %s", path)
        finally:
            if silence_done is not None:
                silence_done.set()      # the monitor must not read a closed sink
                if silence_thread is not None:
                    silence_thread.join(timeout=2.0)
            aligner.discard_leftover()  # never broadcast a partial frame
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                code = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
            text = _stderr_text(err_sink)  # also closes it
            if code is not None and code not in (0, -9) and text:
                log.warning("ffmpeg: %s", text)
            self._proc = None
        # A skipped or stopped item only got part way through, so its byte count
        # is not the file's length — only a natural end measures the whole file.
        # A crossfade hand-off is the same: it stopped early on purpose, so its
        # length must not be recorded as shorter than it is (that would shorten
        # the song a little on every play).
        if self._skip.is_set() or self._stop.is_set():
            reason = "cut"
        if self._handoff is not None:
            reason = "crossfade"
        self._note_true_duration(kind, meta, sent / bps, proc.returncode, reason)
        if prelude and sent == 0:
            # The overlap could not be built (the tail moved, a corrupt file, a
            # killed encoder): play the item plainly instead of serving silence
            # in its place. `sent == 0` means nothing of it reached the air.
            log.warning("crossfade into %s produced no audio (%s); playing it "
                        "without the overlap", Path(path).name,
                        (text or "no ffmpeg output")[:200])
            return self._play_file(path, kind, meta, reserve=reserve)
        # A deliberate skip is not a playback failure. Counting it as one means
        # five quick skips (each landing before the first chunk) look like an
        # unmounted library: the loop backs off and the UI shows "could not be
        # played — is the music library mounted?".
        if self._skip.is_set():
            return True
        return sent > 0

    # --- main loop --------------------------------------------------------

    def _idle_tone(self) -> None:
        """Broadcast a short silence when the library yields nothing."""
        bitrate, rate, channels = _stream_format()
        args = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i",
            f"anullsrc=r={rate}:cl={'stereo' if channels == 2 else 'mono'}",
            "-t", "5", "-c:a", "libmp3lame", "-b:a", f"{bitrate}k",
            "-f", "mp3", "-write_xing", "0", "pipe:1",
        ]
        self._skip.clear()  # a skip aimed at the previous item, not at silence
        with self._lock:  # one atomic switch-over for state()'s readers
            self._played_seconds = 0.0
            self._now_playing = {
                "kind": "idle", "track": None, "dj_text": None,
                "duration": 5.0,
            }
        self._notify_change()
        # Clear Icecast "now playing" while idle so players don't keep showing
        # the last song over silence. Off-thread so it can't stall the loop.
        icecast_metadata.push_async("idle", {})
        try:
            proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, bufsize=0)
        except OSError:
            time.sleep(5)
            return
        # Published like any other item, so skip()/stop() can kill the encoder
        # instead of waiting out the full 5 s of silence.
        self._proc = proc
        bps = self._bytes_per_second()
        sent, start = 0, time.monotonic()
        aligner = FrameAligner()
        while not self._stop.is_set() and not self._skip.is_set():
            raw = proc.stdout.read(CHUNK)
            if not raw:
                break
            data = aligner.feed(raw)
            if not data:
                continue
            while (sent / bps) - (time.monotonic() - start) > MAX_AHEAD_SECONDS:
                time.sleep(0.1)
                if self._stop.is_set() or self._skip.is_set():
                    break
            self._broadcast(data)
            sent += len(data)
            with self._lock:
                self._played_seconds = sent / bps
        aligner.discard_leftover()
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)  # reap the child instead of leaving a zombie
        except subprocess.TimeoutExpired:
            pass
        self._proc = None

    def _upcoming_kind(self) -> str:
        """What will follow the item being started: ``"dj"``, ``"track"`` or "".

        Needed because the fade settings are per boundary: a song that runs into
        the DJ uses ``dj.crossfade_s``, a song that runs into another song uses
        ``stream.crossfade_s``. The queue knows (``dj_requested`` is stamped at
        enqueue time), so the outgoing item can reserve exactly the right tail
        instead of guessing.
        """
        try:
            upcoming = SCHEDULER.peek(1)
        except Exception:  # noqa: BLE001 - never stall the air over a peek
            log.debug("could not peek the queue", exc_info=True)
            return "track"
        if not upcoming:
            return ""
        first = upcoming[0]
        # `dj_requested` is the plan stamped at enqueue time. Waiting for
        # `dj_ready` instead looked safer, but breaks are prepared just before
        # they play, so at this instant the flag is often still false -- and the
        # boundary then used the song setting while a DJ break was actually
        # coming (measured: a 2.0 s overlap where the DJ knob said 1.5 s).
        return "dj" if first.get("dj_requested") else "track"

    def _run(self) -> None:
        log.info("broadcaster started")
        while not self._stop.is_set():
            try:
                if self._paused.is_set():
                    # Nobody is listening: stay off the queue entirely, so no
                    # track is consumed and no DJ break is aired to an empty
                    # house, while the silence keeps the mount alive.
                    self._pause_hold()
                    continue
                nxt = SCHEDULER.pop_next()
                if nxt is None:
                    # Nothing playable: an outage may have drained the pool, so
                    # retry the heal before standing idle. A tail left over from
                    # the last track has nothing to fade into now.
                    self._handoff = None
                    self._heal_missing_flags_if_flagged()
                    self._idle_tone()
                    continue
                track, dj_break, program = nxt

                # A Skip pressed during the gap between items: apply it to the
                # item it was aimed at instead of losing it (and do NOT count it
                # as a failed play — the breaker must stay for real failures).
                if self._skip_pending.is_set():
                    self._skip_pending.clear()
                    self._skip.clear()
                    self._handoff = None
                    log.info("skip consumed before the next item")
                    continue

                items: list[tuple[str, str, dict[str, Any]]] = []
                if dj_break and dj_break.get("audio_path"):
                    items.append(("dj", dj_break["audio_path"], {
                        "track": track, "dj_text": dj_break.get("text"),
                        "duration": dj_break.get("duration"),
                        "program": program,
                    }))
                items.append(("track", track["path"], {
                    "track": track, "duration": track.get("duration"),
                    "program": program,
                }))
                # The last item of this group runs into whatever the queue says
                # comes next (its DJ break, or straight into the following song).
                after_group = self._upcoming_kind()
                song_fade, dj_fade = self._fade_settings()
                # Measure the songs' fixed gains while there is still time on
                # air: this group's song during its DJ break, the next queued
                # song during this one. A measurement is ~1.25 s of ffmpeg, and
                # the air must never wait for it.
                self._warm_gain(track)
                self._warm_gain_ahead()

                for index, (kind, path, meta) in enumerate(items):
                    if self._stop.is_set():
                        break
                    next_kind = (items[index + 1][0] if index + 1 < len(items)
                                else after_group)
                    reserve = self._fade_for(kind, next_kind, song_fade, dj_fade)
                    prelude = self._handoff
                    played = self._play_file(path, kind, meta,
                                             prelude=prelude, reserve=reserve)
                    if kind != "track":
                        continue  # a DJ break is not a library track: no bookkeeping
                    if played:
                        self._register_success()
                        try:
                            db.record_play(track.get("id"))
                        except Exception:
                            log.debug("could not record play", exc_info=True)
                    else:
                        # Back off once files keep failing: a missing library used
                        # to let this loop consume thousands of queue items per
                        # second (refill → new DJ talks → LLM storm) playing nothing.
                        backoff = self._register_failure(track["path"])
                        if backoff:
                            if self._stop.wait(backoff):
                                break
            except Exception:
                log.exception("broadcast loop error; continuing")
                time.sleep(1)
        log.info("broadcaster stopped")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found on PATH")
        self._stop.clear()
        self._started_stream_at = time.time()
        self._last_audio_at = time.monotonic()
        self._next_silence_at = time.monotonic() + KEEPALIVE_GAP_S
        # The keep-alive starts first: from the very first moment the station is
        # up, silence stands in for whatever is not playing, so the Icecast
        # source never sees an idle socket and the mount is never missing.
        self._keepalive_warned = False
        self._keepalive_thread = threading.Thread(
            target=self._keepalive, name="vdj-keepalive", daemon=True)
        self._keepalive_thread.start()
        log.info("keep-alive started: silence whenever nothing plays, so the "
                 "Icecast source never idles out")
        self._thread = threading.Thread(target=self._run, name="vdj-broadcast",
                                        daemon=True)
        self._thread.start()
        # Flags left behind by an outage that ended while the app was down would
        # otherwise keep those tracks out until somebody rescans by hand.
        self._heal_missing_flags_if_flagged()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        with self._lock:
            listeners = list(self._listeners.values())
        for listener in listeners:
            listener.close()
        if self._thread:
            self._thread.join(timeout=5)
        if self._keepalive_thread:
            self._keepalive_thread.join(timeout=5)
            self._keepalive_thread = None

    # --- introspection ----------------------------------------------------

    def state(self) -> dict[str, Any]:
        # One lock for the whole snapshot: these fields are written by the
        # broadcast thread, and read separately they could disagree with each
        # other (the previous track paired with this one's elapsed time). The
        # lock is released before anything that calls out — the presence watcher
        # and the scheduler take their own locks.
        with self._lock:
            now = self._now_playing
            elapsed = round(self._played_seconds, 1)
            now_track = now.get("track") or {}
            spoken, spoken_for = self._last_dj_text, self._dj_for_track_id
        # Progress = audio actually broadcast for the current item, so it stands
        # still while the audio does (a pause, or a stalled decoder). It used to
        # be `time.time() - started_at`, which kept the UI's progress bar
        # crawling through a paused, silent song — the bar's clock and the audio
        # were never the same thing.
        # The DJ phrase shows only for the track it introduced. Once the next
        # track starts (the announced song has ended) it clears.
        show_dj = (spoken is not None
                   and spoken_for is not None
                   and now_track.get("id") == spoken_for
                   and now.get("kind") in ("dj", "track"))
        dj_text = spoken if show_dj else None
        return {
            "kind": now.get("kind"),
            "track": now.get("track"),
            # The theme being aired. The web UI's "ON AIR · Rock (genre)" badge
            # reads this key; without it the badge was permanently hidden even
            # though the program travelled all the way from the scheduler.
            "program": now.get("program"),
            "dj_text": dj_text,
            "elapsed": elapsed,
            "duration": now.get("duration"),
            "paused": self.paused,
            "listeners": self.listener_count(),
            # Who is listening and who paused the station (web + Icecast, with
            # "unknown" spelled out), so the UI can explain an auto-pause.
            "listeners_detail": (self._watcher.status() if self._watcher else None),
            # Set when queued files keep failing to play (library not mounted /
            # moved). The UI shows this as a warning instead of looking idle.
            "error": self._playback_error,
            "uptime": (round(time.time() - self._started_stream_at, 1)
                       if self._started_stream_at else None),
            "scheduler": SCHEDULER.status(),
            # Icecast delivery info so the web UI can point external players
            # (Winamp/VLC/Sonos) at the mount. Browser clients keep using the
            # app's own /stream.mp3.
            "icecast": {
                "enabled": bool(config.get("icecast.enabled", False)),
                "mount": config.get("icecast.mount", "virtualdj"),
                "public_port": int(config.number("icecast.public_port", 8008, 1, 65535)),
                "public_host": config.get("icecast.public_host", "") or "",
                # "" = the UI follows its own page protocol.
                "public_scheme": config.get("icecast.public_scheme", "") or "",
            },
        }


BROADCASTER = Broadcaster()
