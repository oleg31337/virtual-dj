"""Configuration handling for Virtual DJ.

Settings live in a JSON file under the data directory (never in code, never in
git). Secrets, if any are ever needed, are read from the environment only.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import secrets
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent

log = logging.getLogger("virtual_dj.config")


def env_str(name: str, default: str) -> str:
    """Read a string knob from the environment, treating empty as unset.

    Compose forwards ``"${VAR:-}"`` for optional knobs, which arrives as an
    EMPTY string when the variable is unset in ``.env``. A plain
    ``os.environ.get(name, default)`` would then return ``""`` and silently
    override the default — that is how an unset ``VDJ_OLLAMA_URL`` used to blank
    the DJ's LLM endpoint (and ``VDJ_OLLAMA_MODEL`` the model name).
    """
    return (os.environ.get(name) or "").strip() or default


def env_int(name: str, default: int) -> int:
    """Read an integer knob from the environment, never raising.

    Unset/empty/junk falls back to ``default``: compose's ``"${VAR:-}"`` is an
    empty string, and ``int("")`` used to crash the app at import time (an empty
    ``ICECAST_PORT=`` in ``.env`` was enough).
    """
    try:
        return int((os.environ.get(name) or "").strip())
    except ValueError:
        return default


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean knob: 1/true/yes/on (case-insensitive). Empty → default."""
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


# The port the HTTP server is really bound to. app.main takes --port, which
# does NOT set VDJ_PORT, and the Icecast pusher pulls its /stream.mp3 feed over
# HTTP from this same process — so it has to know the actual port (a --port
# that disagreed with VDJ_PORT pointed the pusher at a dead port: the mount
# stayed empty and the log only said "Connection refused").
_APP_PORT: int | None = None


def set_app_port(port: int) -> None:
    global _APP_PORT
    _APP_PORT = int(port)


def app_port() -> int:
    """The port this process serves on (see ``set_app_port``)."""
    return _APP_PORT if _APP_PORT is not None else env_int("VDJ_PORT", 8420)


DATA_DIR = Path(env_str("VDJ_DATA_DIR", str(BASE_DIR / "data")))
WEB_DIR = BASE_DIR / "web"
CACHE_DIR = DATA_DIR / "cache"
DJ_CACHE_DIR = CACHE_DIR / "dj"
VOICES_DIR = DATA_DIR / "voices"


def voices_dir() -> Path:
    """Where app-side voice files live — always under DATA_DIR.

    This used to be a ``voices_dir`` config key. It is now fixed at
    ``$VDJ_DATA_DIR/voices``: the housekeeping sweep walks this directory and
    DELETES stale downloads in it, so a config-supplied path turned
    ``POST /api/cache/clean`` into an arbitrary-directory file delete. Speech
    models belong to the TTS service and its own volume anyway.
    """
    return VOICES_DIR
CONFIG_PATH = DATA_DIR / "config.json"
DB_PATH = Path(env_str("VDJ_DB_PATH", str(DATA_DIR / "vdj.sqlite3")))


DEFAULTS: dict[str, Any] = {
    # Where to look for music. Set it in the web UI (Library panel), or
    # override at first boot with VDJ_MUSIC_DIR.
    "music_dir": env_str("VDJ_MUSIC_DIR", str(Path.home() / "Music")),
    "stream": {
        "bitrate_kbps": 128,
        "sample_rate": 44100,
        "channels": 2,
        "station_name": "Virtual DJ",
        # How many /stream.mp3 connections the app serves at once. Each one holds
        # a buffer and a task, so an open port needs a ceiling (0 = unlimited,
        # for a trusted LAN). The app's own Icecast relay is always allowed.
        "max_listeners": env_int("VDJ_STREAM_MAX_LISTENERS", 100),
        # Seconds of overlap between the end of one song and the start of the
        # next: the outgoing tail and the incoming head are mixed with an equal
        # -power curve instead of butting up against each other. 0 = a hard cut
        # (the old behaviour). A fade is only used when both files' lengths are
        # known, so a truncated or unusual file simply plays normally.
        "crossfade_s": 2.0,
    },
    "dj": {
        "enabled": True,
        "style": "warm, witty late-night radio host",
        # The DJ voice, chosen from what the TTS service offers (voices are
        # engine-defined — the app never hardcodes a catalogue). M2 is the
        # station owner's pick: the most natural Russian of Supertonic's ten
        # styles, and it speaks English too.
        "voice": "M2",
        # The language the DJ speaks: the script language and the synthesis
        # language. Must be one of the chosen voice's languages; an English
        # voice makes English breaks, a Russian voice Russian ones.
        "language": "ru",
        # Engine-defined synthesis parameters (speed, expressiveness, ...),
        # exactly as the TTS service declares them in /v1/capabilities. The DJ
        # card renders one control per declared parameter, and whatever the user
        # sets is stored here — so swapping engines never needs an app change.
        "tts_params": {
            "speed": 1.0,
            "sentence_pause": 0.3,
        },
        # --- legacy Piper knobs -------------------------------------------
        # Kept in DEFAULTS only so an old config.json (and an old saved preset)
        # still validates; a one-time migration folds them into ``tts_params``
        # and nothing in the app reads them any more.
        "speed": 1.0,
        "noise_scale": 0.667,
        "noise_w": 0.8,
        "sentence_silence": 0.25,
        # Talk cadence: the DJ speaks after a random number of tracks between
        # talk_min and talk_max (inclusive). Equal values give a fixed cadence.
        # 0 means the DJ never talks (regardless of max).
        "talk_min": 2,
        "talk_max": 4,
        # Number of sentences per DJ line: randomized within sent_min..sent_max
        # (inclusive) so the breaks feel less mechanical. Equal values fix it.
        "sent_min": 1,
        "sent_max": 3,
        # Gain applied to the DJ voice segment, in dB.
        "gain_db": 0.0,
        # Seconds of overlap at a DJ boundary: the tail of the song runs into the
        # first words, and the DJ's last words run into the next song's intro --
        # the way a real host talks over the music instead of waiting for a gap.
        # 0 = the DJ waits for the music to stop completely.
        "crossfade_s": 0.5,
        "prefetch_depth": 3,
    },
    # The standalone speech service (container "tts"). Everything about voices,
    # languages and synthesis parameters is discovered from its /v1/capabilities
    # endpoint, so pointing this at a different engine needs no code change.
    "tts": {
        "base_url": env_str("VDJ_TTS_URL", "http://127.0.0.1:9000"),
    },
    "llm": {
        "enabled": True,
        # Ollama endpoint. Override per-install without touching source via
        # the VDJ_OLLAMA_URL env var or "llm.base_url" in data/config.json.
        "base_url": env_str("VDJ_OLLAMA_URL", "http://127.0.0.1:11434"),
        "model": env_str("VDJ_OLLAMA_MODEL", "qwen3.5:9b"),
        "timeout_s": 120,
        "temperature": 0.7,
        # Connection attempts per DJ line before falling back to a templated
        # line. A few retries let a briefly-restarting or model-loading Ollama
        # recover without dropping the break.
        "retries": 2,
    },
    "ai": {
        # Use the local LLM to fill genres web search couldn't. "unknown genre"
        # is never acceptable for a playable track, so the AI is the guaranteed
        # last resort.
        "free_text_genre": True,
    },
    # Loudness normalization (ReplayGain-style, EBU R128). Every track is
    # measured ONCE (integrated loudness + true peak) and then played with a
    # fixed gain, so loud songs are pulled down and quiet ones lifted to one
    # common target instead of being ridden dynamically within the song.
    # Measurement runs in the background at low priority; a track the pass has
    # not reached yet is measured on demand just before it airs, so no song
    # ever plays on a chain that rides its level.
    "loudness": {
        # Off = songs play at their own recorded level (no gain applied).
        "enabled": True,
        # Perceived-loudness target for music. -16 LUFS ≈ what the old
        # dynamic loudnorm chain produced, so overall level does not shift.
        "target_lufs": -16.0,
        # Ceiling for the true (inter-sample) peak after the gain is applied.
        "true_peak_ceiling": -1.5,
        # Never boost a quiet track by more than this — it would amplify hiss,
        # room noise and fade-in silence.
        "max_boost_db": 6.0,
        # Never attenuate more than this.
        "min_gain_db": -12.0,
        # Seconds analyzed from the START of each file (0 = analyze the whole
        # file). Default is the WHOLE file: analyzing only the first 120 s
        # biased the gain whenever a track's loud part comes later. Measured
        # through the encoder: a 160 s track (100 s at -20 LUFS, then -8 LUFS)
        # measured -20.6 over a 120 s window vs -14.8 whole, so the gain was
        # +4.6 dB instead of -1.2 and the song played 5 dB over the target.
        "window_seconds": 0,
        # Bookkeeping for the one-time 120 s -> whole-file migration (see
        # _migrate_loudness_window). Listed here so the strict config API accepts
        # the key if a client ever round-trips the loudness block.
        "window_migrated": False,
        # Parallel ffmpeg analyses (each one is single-threaded). Default 2
        # keeps the box responsive while the station streams; set
        # VDJ_LOUDNESS_WORKERS in .env / docker-compose.yml (or the web card)
        # to finish a big library faster — measured on a 6-core host for 8,800
        # files: ~1 h at 2 workers, ~28 min at 4, ~24 min at 6. A value saved by
        # the web UI into data/config.json wins over the .env default (same
        # precedence as the LLM settings).
        "workers": env_int("VDJ_LOUDNESS_WORKERS", 2),
        # Start draining the queue at boot and after every library scan.
        "autostart": True,
    },
    "enrich": {
        # Look up extra facts on MusicBrainz / Wikipedia.
        "enabled": True,
        "user_agent": (
            "VirtualDJ/1.0 (https://github.com/virtual-dj/virtual-dj; "
            "self-hosted personal radio)"
        ),
        "timeout_s": 15,
    },
    "websearch": {
        # Confirm filename-guessed tracks on the web and infer their genre.
        # Uses keyless public APIs (MusicBrainz, iTunes, DuckDuckGo) and
        # caches every answer, so a rescan costs nothing for known tracks.
        "enabled": True,
        "timeout_s": 12,
    },
    # Logging. Console always; the rotating file lives under DATA_DIR/logs and is
    # bounded by max_mb x backups (app/__init__.py wires it up).
    "logging": {"to_file": True, "max_mb": 5, "backups": 3},
    # Housekeeping. Temporary data (rendered DJ audio, TTS scratch, partial
    # downloads) is pruned automatically — see app/maintenance.py. The defaults
    # keep a comfortable buffer for repeat playback of the same lines while
    # never letting the directory grow without limit.
    "cache": {
        "enabled": True,
        "cleanup_interval_minutes": 10,
        "dj_keep_files": 100,
        "dj_max_age_hours": 48,
        "dj_max_mb": 256,
        "tmp_grace_minutes": 60,
        # dj_scripts is an append-only log of generated DJ lines (one row per
        # break). Nothing reads old rows, so they are pruned; 0 keeps them all.
        "dj_script_max_age_days": 30,
    },
    "playback": {
        "shuffle": True,
        # Active filters applied when auto-filling the queue.
        "genres": [],
        # Decades selected in the Genres/decades card (e.g. [1980, 1990]).
        # Empty = every decade; a non-empty list narrows the queue to those
        # decades (and narrows the decade program rotation, like genres do).
        "decades": [],
        "artists": [],
        "search": "",
        "program": {
            # Group tracks into themed "programs" the way a real DJ would: a run
            # of tracks that share a genre/era/mood, announced together, then a
            # DJ break before the next program switches the vibe. Adjustable.
            "enabled": True,
            # MOST tracks in one program before a DJ break announces the switch.
            # Programs scale with their theme's track count (a small genre gets a
            # shorter run) and this is the ceiling, taken by the biggest theme.
            "size": 6,
            # Shortest a program may be, so a small genre still gets airtime.
            "min_size": 2,
            # How programs are themed: "genre" (same genre), "artist" (same
            # artist run), or "decade" (same era).
            "strategy": "genre",
            # How many themes are eligible for programs, biggest by track count
            # first. The Programs card lists exactly these, so switching one off
            # there is authoritative. 20 keeps the card readable; raise it to
            # widen the rotation — artists hold far fewer tracks each than
            # genres, so a low limit covers much less of the library in
            # "artist" mode (measured: top 20 = 86% of candidate tracks in
            # genre mode but 39% in artist mode).
            "limit": 20,
            # Themes switched OFF in the Programs card, per strategy. Stored as
            # the EXCLUSION set (not the selected set) so a theme that first
            # appears later — a new genre after a scan, a new decade — starts
            # ENABLED, which is the documented default.
            "disabled": {"genre": [], "artist": [], "decade": []},
            # Never play more than this many songs IN A ROW by the same band /
            # artist, in any mode (programs and flat shuffle alike), including
            # across program and refill boundaries. A program that cannot be
            # filled without breaking the rule is skipped and the next theme is
            # tried ("not enough songs -> another program").
            #
            # Set 1 to never repeat an artist back-to-back.
            "max_consecutive_artist": 2,
        },
        # Don't play the same song again for at least this many songs. The queue
        # builder keeps the last N plays (and everything already queued) out of
        # the playlist, so a 10k-track library does not serve the same track
        # twice in an evening. 0 disables it. Falls back to ignoring the window
        # when the library is too small to fill the queue otherwise.
        "repeat_window": 50,
        # "The same artist shall not repeat for at least N tracks." Enforced
        # across programs, refills and the flat shuffle; relaxed (and counted)
        # only when the pool has too few artists to space. 0 disables it.
        "artist_gap": 10,
        # Presence: stop the station when nobody is listening, start it again
        # the moment somebody connects. Counts both the app's own /stream.mp3
        # clients (the web player) and Icecast mount listeners (Winamp / VLC /
        # Sonos), which are polled from Icecast's own status page.
        "pause_without_listeners": env_flag("VDJ_PAUSE_WITHOUT_LISTENERS", True),
        # How long the station keeps playing after the last listener leaves, so
        # a player that reconnects (or a Sonos that reloads) does not make the
        # music stop and start. 0 = pause immediately.
        "listener_grace_s": env_int("VDJ_LISTENER_GRACE_S", 30),
        # How often Icecast is asked how many listeners the mount has.
        "listener_poll_s": env_int("VDJ_LISTENER_POLL_S", 5),
        # Dead air: a track that goes silent for this many seconds is skipped.
        # Albums hide silent gaps and silent tails (The Offspring's "Smash" ends
        # "Come Out and Play" with one), and a broken file can decode to nothing
        # at all — the station would sit in silence with a listener connected.
        # 0 disables it.
        "silence_skip_s": env_int("VDJ_SILENCE_SKIP_S", 10),
        # What counts as silence, in dBFS (ffmpeg silencedetect). -50 is below
        # anything audible in a normal master but above digital silence only:
        # quiet passages and fades stay untouched.
        "silence_db": env_int("VDJ_SILENCE_DB", -50),
    },
    # Icecast delivery. When enabled, the app runs a *managed* Icecast2 server
    # (bundled in the same container) and a background ffmpeg ("the pusher")
    # relays the internal MP3 feed into it. Winamp / VLC / Sonos consume
    # Icecast natively (a real SHOUTcast/Icecast stream with proper client-side
    # buffering) instead of the app's custom HTTP sender that those players
    # choke on. The web player keeps using the app's own /stream.mp3, which also
    # remains the pusher's source.
    "icecast": {
        "enabled": env_flag("VDJ_ICECAST_ENABLED", False),
        # Hostname reported in Icecast's status / YP listings.
        "hostname": env_str("VDJ_ICECAST_HOSTNAME", "virtual-dj"),
        # Host the pusher's ffmpeg connects to. 127.0.0.1 (loopback) when
        # Icecast runs in the same container as the app (managed mode).
        "host": env_str("VDJ_ICECAST_HOST", "127.0.0.1"),
        # Port the pusher connects to (the Icecast listen port).
        "port": env_int("VDJ_ICECAST_PORT", 8008),
        # Mountpoint the pusher publishes to.
        "mount": env_str("VDJ_ICECAST_MOUNT", "virtualdj"),
        # Source (relay) password — must match the rendered icecast.xml. Empty
        # means "generate one and keep it" (see config.secret): the old default,
        # "hackme", is a known credential, and this port is often reachable from
        # the internet so an attacker could publish over our own mount.
        "source_password": env_str("VDJ_ICECAST_SOURCE_PASSWORD", ""),
        # Icecast's admin password (metadata pushes, killsource). Same rule: the
        # old "admin"/"admin" default let anyone retitle the stream or kick the
        # source once the Icecast port was exposed.
        "admin_password": env_str("VDJ_ICECAST_ADMIN_PASSWORD", ""),
        # Per-mount listener ceiling rendered into icecast.xml (0 = unlimited).
        "max_listeners": env_int("VDJ_ICECAST_MAX_LISTENERS", 100),
        # Total client slots for the whole Icecast server (must exceed the mount's
        # ceiling; filling it is otherwise a way to lock listeners out).
        "max_clients": env_int("VDJ_ICECAST_MAX_CLIENTS", 400),
        # Scheme clients should use for the external URL, for the display in the
        # Streaming card. Empty = follow the page's own protocol (so an
        # https-fronted UI does not hand out a cleartext URL).
        "public_scheme": env_str("VDJ_ICECAST_PUBLIC_SCHEME", ""),
        # Port external players hit (the published Docker port / the host's
        # Icecast port). The web UI builds the external URL from this. In the
        # single-container deployment this must match ``port`` (the container's
        # listen port) so the published Docker mapping reaches Icecast.
        "public_port": env_int("VDJ_ICECAST_PUBLIC_PORT", 8008),
        # Host clients connect to for the external URL (e.g. 192.168.1.50 or a
        # DNS name). Empty means "derive from the browser's address" at display
        # time, which works when you open the UI from the same host Winamp/VLC
        # will point at. Set it explicitly when those differ (reverse proxy,
        # different LAN hostname, public DNS, ...).
        "public_host": env_str("VDJ_ICECAST_PUBLIC_HOST", ""),
    },
}

_LOCK = threading.RLock()
_CACHE: dict[str, Any] | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def flattened_paths() -> set[str]:
    """Every config path the app knows (dotted, e.g. ``playback.program.size``).

    Used to reject unknown keys on a config write: a typo'd key used to be merged
    into config.json and silently ignored forever — the harshest kind of bug,
    because the UI shows the setting as saved.
    """
    paths: set[str] = set()

    def walk(node, prefix: str) -> None:
        for key, value in (node or {}).items():
            path = f"{prefix}.{key}" if prefix else str(key)
            paths.add(path)
            if isinstance(value, dict):
                walk(value, path)

    walk(DEFAULTS, "")
    return paths


# Subtrees whose KEYS are not known to the app on purpose and therefore cannot
# be validated against DEFAULTS. ``dj.tts_params`` holds whatever parameters the
# TTS engine declares (speed today; expressiveness/rhythm with the Piper engine,
# anything tomorrow), so its keys are free-form by design.
FREE_FORM_PREFIXES: tuple[str, ...] = ("dj.tts_params",)


def unknown_paths(patch: dict[str, Any], *, allow_prefixes: tuple[str, ...] = ()) -> list[str]:
    """Dotted paths in ``patch`` that no part of the app reads.

    Only dicts are recursed into (a list value is a leaf); ``allow_prefixes``
    whitelists whole subtrees (used for stored presets, which may legitimately
    carry keys from an older schema). ``FREE_FORM_PREFIXES`` is always allowed.
    """
    known = flattened_paths()
    prefixes = tuple(allow_prefixes) + FREE_FORM_PREFIXES
    bad: list[str] = []

    def walk(node, prefix: str) -> None:
        for key, value in (node or {}).items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).startswith("_"):
                # `config.example.json` documents every knob with `_`-prefixed
                # comment keys (and the README tells users to copy that file to
                # data/config.json), so a stored comment must not turn a later
                # write into a 422.
                continue
            if any(path == p or path.startswith(p + ".") for p in prefixes):
                continue
            if path not in known:
                bad.append(path)
                continue
            if isinstance(value, dict):
                walk(value, path)

    walk(patch, "")
    return sorted(set(bad))


def ensure_dirs() -> None:
    for path in (DATA_DIR, CACHE_DIR, DJ_CACHE_DIR, VOICES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _migrate_tts_settings(stored: dict[str, Any]) -> dict[str, Any]:
    """Fold the old Piper-only DJ settings into ``dj.tts_params`` + ``dj.language``.

    Before the TTS service existed the app owned four Piper knobs
    (speed/noise_scale/noise_w/sentence_silence) and derived the DJ's language
    from the voice id. Both assumptions died with the engine swap, so an
    existing config.json is migrated once, here, on load — on the STORED config,
    before the defaults are merged in, so "the user never had tts_params" is
    still visible:

    * ``dj.tts_params`` carries the four knobs under engine-agnostic names (the
      TTS service ignores names it does not know and reports them back, so
      nothing is lost when engines change again). A config that already has
      ``dj.tts_params`` keeps it untouched;
    * ``dj.language`` is NOT invented from an English legacy voice id. A Piper id
      names a model the service does not offer any more
      (``en_GB-alan-medium``), so the language it implies would pin the station
      to a language its *new* default voice was not chosen for; the configured
      default applies instead and the DJ card shows the switch;
    * the legacy voice id is left alone — the DJ resolves it to a voice the
      service actually offers (``tts_client.default_voice``) and the card shows
      the resolved one, so saving once fixes the config for good.
    """
    dj = stored.get("dj")
    if not isinstance(dj, dict):
        return stored
    legacy_keys = ("speed", "noise_scale", "noise_w", "sentence_silence")
    has_legacy = any(key in dj for key in legacy_keys)
    params = dj.get("tts_params")
    if has_legacy and not (isinstance(params, dict) and params):
        dj["tts_params"] = {
            "speed": dj.get("speed", 1.0),
            "expressiveness": dj.get("noise_scale", 0.667),
            "rhythm": dj.get("noise_w", 0.8),
            "sentence_pause": dj.get("sentence_silence", 0.25),
        }
    # A legacy Russian voice id is the one honest hint about the language; an
    # English Piper id is not (see the docstring) — leave those to the default.
    if not dj.get("language"):
        voice = str(dj.get("voice") or "").lower()
        if voice.startswith(("ru_", "ru-")):
            dj["language"] = "ru"
    return stored


def _migrate_loudness_window(stored: dict[str, Any]) -> bool:
    """One-time: move a stored 120 s analysis window to whole-file (0).

    120 was the shipped default and it biased the gain on any track whose loud
    part is past two minutes (measured: 5 dB over the target). The flag makes
    this run once, so an operator who deliberately sets 120 again keeps it.
    Returns True when the stored config was changed (the caller persists it).
    """
    loud = stored.get("loudness")
    if not isinstance(loud, dict) or loud.get("window_migrated"):
        return False
    if loud.get("window_seconds") == 120:
        loud["window_seconds"] = 0
    loud["window_migrated"] = True
    return True


def load_config(force: bool = False) -> dict[str, Any]:
    global _CACHE
    with _LOCK:
        if _CACHE is not None and not force:
            return deepcopy(_CACHE)
        ensure_dirs()
        stored: dict[str, Any] = {}
        if CONFIG_PATH.exists():
            try:
                stored = json.loads(CONFIG_PATH.read_text("utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                # Never fatal — but never silent either: running entirely on
                # DEFAULTS means the user's music_dir, voice and filters are all
                # gone, which otherwise looks like "the library emptied itself".
                log.warning("could not read %s (%s); using defaults",
                            CONFIG_PATH, exc)
                stored = {}
            if not isinstance(stored, dict):
                # A JSON array/string/scalar here would make the merge below
                # raise AttributeError and take the whole app down at startup.
                log.warning("%s does not hold a JSON object (%s); using defaults",
                            CONFIG_PATH, type(stored).__name__)
                stored = {}
        migrated_window = _migrate_loudness_window(stored)
        _CACHE = _deep_merge(DEFAULTS, _migrate_tts_settings(stored))
        if migrated_window:
            # Persist the one-time migration (+ its flag) so a deliberate later
            # choice of the old window is never rewritten again on load.
            try:
                _write_config(_CACHE)
            except OSError as exc:
                log.warning("could not persist the loudness window migration (%s)",
                            exc)
        return deepcopy(_CACHE)


def save_config(patch: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``patch`` into the stored config and persist it.

    Unknown keys are logged rather than rejected here: ``save_config`` is also the
    path presets and internal callers use. The HTTP API is strict (422) so the
    web UI cannot silently store a typo.
    """
    global _CACHE
    unknown = unknown_paths(patch)
    if unknown:
        log.warning("config write carries unknown key(s): %s", ", ".join(unknown))
    with _LOCK:
        current = load_config()
        merged = _deep_merge(current, patch)
        ensure_dirs()
        _write_config(merged)
        _CACHE = merged
        return deepcopy(merged)


def _write_config(data: dict[str, Any]) -> None:
    """Persist the config atomically, owner-only.

    config.json holds the Icecast source and admin passwords, so it must not be
    world-readable: it was written with the ambient umask (0664 on a typical
    host) while only the rendered icecast.xml was chmod 0600.
    """
    tmp = CONFIG_PATH.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.chmod(tmp, 0o600)
    tmp.replace(CONFIG_PATH)


def get(dotpath: str, default: Any = None) -> Any:
    node: Any = load_config()
    for part in dotpath.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def number(dotpath: str, default: float, lo: float | None = None,
           hi: float | None = None) -> float:
    """Read a numeric setting, tolerating junk in a hand-edited config.

    ``int(config.get("cache.dj_keep_files"))`` raises on "100 files" or on a
    list, and a config file is editable by hand and through ``PUT /api/config``
    (which validates key NAMES, not types). A junk value must never kill the
    thread or the endpoint that reads it, so every numeric knob goes through here.
    """
    try:
        value = float(get(dotpath, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(value, hi)
    return value


def randint_range(dot_min: str, dot_max: str, default_min: int,
                  default_max: int) -> int:
    """Return a random int in [min, max] read from config dotpaths.

    Used for randomized DJ cadence (tracks between talks) and randomized
    sentence counts. If the configured max < min the values are swapped, and
    negatives are clamped to 0, so a mis-set config can never raise here.
    """
    # Through number(): a hand-edited or UI-saved "abc" used to raise ValueError
    # out of the queue builder (refill aborts -> silent station) and out of every
    # DJ script. This function's whole point is that a mis-set config cannot.
    lo = int(number(dot_min, default_min, 0))
    hi = int(number(dot_max, default_max, 0))
    lo, hi = max(0, min(lo, hi)), max(0, max(lo, hi))
    if lo == hi:
        return lo
    return random.randint(lo, hi)


# --- secrets that must survive a restart -----------------------------------

REDACTED = "***"

# Values that are published credentials rather than secrets. A station whose
# Icecast port is reachable from the internet must not keep using them.
WEAK_SECRETS = frozenset({"", "hackme", "admin", "changeme", "password", "secret"})

# Paths whose values are credentials: masked on the way OUT to the web UI (a
# GET /api/config on an internet-reachable port used to hand out the Icecast
# source password, i.e. the ability to publish over the owner's own mount).
SECRET_PATHS: tuple[str, ...] = (
    "icecast.source_password",
    "icecast.admin_password",
)


def secret(dotpath: str, *, length: int = 24) -> str:
    """Return a persisted secret for ``dotpath``, generating one on first use.

    Icecast's source and admin passwords defaulted to the well-known "hackme" /
    "admin". That is only harmless while the port is LAN-only, and this station's
    stream is meant to be reachable from the internet. So: use the value from the
    environment or ``data/config.json`` when one is set, otherwise mint a random
    one ONCE, store it, and hand the same value to the pusher, the rendered
    icecast.xml and the metadata client — a container rebuild therefore never
    silently changes the password under a running pusher.
    """
    value = str(get(dotpath, "") or "").strip()
    if value and value not in WEAK_SECRETS:
        return value
    with _LOCK:
        value = str(get(dotpath, "") or "").strip()
        if value and value not in WEAK_SECRETS:
            return value
        value = secrets.token_urlsafe(length)
        parts = dotpath.split(".")
        patch: dict[str, Any] = {}
        node = patch
        for part in parts[:-1]:
            node[part] = {}
            node = node[part]
        node[parts[-1]] = value
        save_config(patch)
        log.info("%s was unset or a published default: generated a random one "
                 "and stored it in %s", dotpath, CONFIG_PATH.name)
        return value


def redacted(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """A copy of the config safe to hand to a client (secrets masked)."""
    data = deepcopy(cfg if cfg is not None else load_config())
    for dotpath in SECRET_PATHS:
        parts = dotpath.split(".")
        node: Any = data
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if isinstance(node, dict) and str(node.get(parts[-1]) or "").strip():
            node[parts[-1]] = REDACTED
    return data


def strip_redacted(patch: dict[str, Any]) -> dict[str, Any]:
    """Drop masked values from an incoming patch so they cannot overwrite a secret.

    The UI round-trips whatever GET /api/config returned; without this, saving a
    card would write the literal ``***`` over the real Icecast password.
    """
    if not isinstance(patch, dict):
        return patch
    for dotpath in SECRET_PATHS:
        parts = dotpath.split(".")
        node: Any = patch
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict) and node.get(parts[-1]) == REDACTED:
            node.pop(parts[-1], None)
    return patch
