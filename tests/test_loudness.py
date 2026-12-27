"""Loudness normalization: gain math, real measurement, analyzer, encoding.

The policy (target, true-peak cap, boost/cut limits) is pure math and is
asserted exhaustively; the measurement and the analyzer are exercised against
REAL ffmpeg-generated files, and the API surface is driven through TestClient.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import config, db, library, loudness
from app.stream import BROADCASTER, Broadcaster
from tests.conftest import make_mp3

# --- gain policy (pure) -----------------------------------------------------


def test_gain_follows_the_target():
    # -16 target, a track 4 dB quieter gets +4 dB back.
    assert loudness.gain_for(-20.0, None) == 4.0
    # The gain is always relative to the configured target.
    assert loudness.gain_for(-20.0, None, target_lufs=-14.0) == 6.0
    assert loudness.gain_for(-10.0, None) == -6.0


def test_true_peak_cap_prevents_clipping():
    # With real headroom the target wins.
    assert loudness.gain_for(-20.0, -10.0) == 4.0
    # A loud, already-clipped source is only ever attenuated.
    assert loudness.gain_for(-7.0, 1.5) == -9.0
    # A quiet track that is already peaking hot cannot take the full boost: +4
    # would push a -2.0 dBFS peak over the -1.5 ceiling. The cap holds, but the
    # track would land far short of the target, so it gets NO static gain and
    # stays on the dynamic chain (measured: a static +0.5 put such material
    # 3.5 dB under target where the dynamic chain reaches it).
    assert loudness.gain_for(-20.0, -2.0) is None
    # A cap that still lands within the tolerance keeps the static gain: needs
    # +5.2, capped at +4.7, on-air -16.3.
    assert loudness.gain_for(-21.2, -6.2) == 4.7


def test_boost_and_cut_caps():
    # The caps still bound the gain...
    assert loudness.gain_for(-22.0, None) == 6.0      # max_boost, lands on target
    assert loudness.gain_for(-3.4, None) == -12.0     # min_gain, -15.4 on air
    # ...but a track a cap stops far short of the target gets no static gain:
    # 11.8 dB under (measured) is not normalization, and the dynamic chain gets
    # within a fraction of a dB of the target instead.
    assert loudness.gain_for(-40.0, None) is None     # needs +24, capped +6
    assert loudness.gain_for(0.0, None) is None       # needs -16, capped -12
    assert loudness.gain_for(-1.0, None) is None      # needs -15, capped -12


def test_unmeasurable_inputs_yield_no_gain():
    for bad in (None, float("nan"), float("-inf"), float("inf"), -80.0, -120.0):
        assert loudness.gain_for(bad) is None
    assert loudness.gain_for("nonsense") is None  # type: ignore[arg-type]


def test_settings_are_clamped_against_a_silly_config():
    config.save_config({"loudness": {"target_lufs": -500, "workers": 999,
                                     "max_boost_db": "loud", "window_seconds": -5}})
    s = loudness.settings()
    assert -30.0 <= s["target_lufs"] <= -6.0
    assert 1 <= s["workers"] <= 16
    assert s["max_boost_db"] == 6.0          # junk falls back to the default
    assert s["window_seconds"] >= 0


def test_worker_count_defaults_to_two(monkeypatch):
    """Requirement: without a .env / config value, analysis uses 2 workers."""
    monkeypatch.delenv("VDJ_LOUDNESS_WORKERS", raising=False)
    assert config.DEFAULTS["loudness"]["workers"] == 2
    config.save_config({"loudness": {"workers": "lots"}})   # junk in config
    assert loudness.settings()["workers"] == 2              # -> same default


def test_workers_env_var_is_read_and_tolerates_junk(monkeypatch):
    """`VDJ_LOUDNESS_WORKERS` (compose forwards "${VAR:-}") must never crash
    the app, and must be honoured when it holds a real number."""
    monkeypatch.delenv("VDJ_TEST_WORKERS", raising=False)
    assert config.env_int("VDJ_TEST_WORKERS", 2) == 2      # unset
    monkeypatch.setenv("VDJ_TEST_WORKERS", "")
    assert config.env_int("VDJ_TEST_WORKERS", 2) == 2      # empty string
    monkeypatch.setenv("VDJ_TEST_WORKERS", "  ")
    assert config.env_int("VDJ_TEST_WORKERS", 2) == 2      # whitespace
    monkeypatch.setenv("VDJ_TEST_WORKERS", "six")
    assert config.env_int("VDJ_TEST_WORKERS", 2) == 2      # junk
    monkeypatch.setenv("VDJ_TEST_WORKERS", "4")
    assert config.env_int("VDJ_TEST_WORKERS", 2) == 4      # honoured


def test_stored_workers_win_over_the_env_default(monkeypatch):
    """Precedence (same as the LLM settings): the web card's saved value in
    data/config.json beats the .env default."""
    monkeypatch.setenv("VDJ_LOUDNESS_WORKERS", "8")
    config.save_config({"loudness": {"workers": 3}})
    assert loudness.settings()["workers"] == 3


# --- measurement (real ffmpeg) ---------------------------------------------


def test_measure_real_file_with_head_window(has_ffmpeg, tmp_path):
    path = make_mp3(tmp_path / "tone.mp3", seconds=3.0)
    result = loudness.measure(path, window_seconds=2)
    assert result is not None
    assert result["seconds"] == 2                    # the head window
    assert -70.0 < result["lufs_i"] < 0.0
    assert result["true_peak_dbfs"] is not None


def test_measure_rejects_broken_and_missing_files(has_ffmpeg, tmp_path):
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"this is not audio at all" * 50)
    assert loudness.measure(broken, window_seconds=5) is None
    assert loudness.measure(tmp_path / "nope.mp3", window_seconds=5) is None


def test_measure_tolerates_non_utf8_filenames(has_ffmpeg, tmp_path):
    """Real libraries contain names whose bytes are not valid UTF-8; the
    analyzer must not die decoding ffmpeg's stderr."""
    name = tmp_path / "b\xe9rk - junk.mp3"      # latin-1 bytes, not UTF-8
    path = make_mp3(name, seconds=3.0)
    assert loudness.measure(path, window_seconds=2) is not None


# --- analyzer (real files, real DB) ----------------------------------------


@pytest.fixture
def analyzed_library(music_dir, has_ffmpeg):
    """Scan a small library and drain the loudness queue with one worker."""
    config.save_config({"music_dir": str(music_dir)})
    library.scan_library(str(music_dir))
    assert loudness.ANALYZER.queue_size() == 3

    loudness.ANALYZER.start(workers=1)
    deadline = time.time() + 60
    while time.time() < deadline and loudness.ANALYZER.running:
        time.sleep(0.2)
    loudness.ANALYZER.stop()
    return music_dir


def test_analyzer_measures_every_track(analyzed_library):
    assert not loudness.ANALYZER.running
    assert loudness.ANALYZER.analyzed == 3
    assert loudness.ANALYZER.failed == 0
    assert loudness.ANALYZER.queue_size() == 0      # nothing left to do

    rows = db.connect().execute(
        "SELECT lufs_i, true_peak_dbfs, gain_db, loudness_analyzed_at, "
        "loudness_algo FROM tracks"
    ).fetchall()
    assert len(rows) == 3
    for row in rows:
        assert row["loudness_analyzed_at"] is not None
        assert row["loudness_algo"] == loudness.algo_for(
            loudness.settings()["window_seconds"])
        if row["lufs_i"] is not None:               # measured
            assert -12.0 <= row["gain_db"] <= 6.0
        else:                                       # unmeasurable
            assert row["gain_db"] is None


def test_measured_gain_reaches_the_ui_query(analyzed_library):
    tracks = library.query_tracks(limit=10)
    assert len(tracks) == 3
    assert all("gain_db" in t and "lufs_i" in t for t in tracks)


def test_changing_the_window_requeues_the_library(analyzed_library):
    assert loudness.ANALYZER.queue_size() == 0
    # The analyzed window is part of the stored algo id: changing it must make
    # every track pending again instead of silently mixing two estimates.
    config.save_config({"loudness": {"window_seconds": 60}})
    assert loudness.ANALYZER.queue_size() == 3
    config.save_config({"loudness": {"window_seconds": 0}})


def test_the_default_analysis_is_the_whole_song(monkeypatch):
    """Analyzing the first 120 s biased the gain on any track whose loud part is
    past two minutes (measured: a 160 s track 5 dB over the target on air)."""
    assert config.DEFAULTS["loudness"]["window_seconds"] == 0
    monkeypatch.delenv("VDJ_LOUDNESS_WINDOW", raising=False)
    config.save_config({"loudness": {"window_seconds": None}})
    config.CONFIG_PATH.write_text('{"loudness": {"enabled": true}}', "utf-8")
    config.load_config(force=True)
    assert loudness.settings()["window_seconds"] == 0
    config.CONFIG_PATH.unlink()
    config.load_config(force=True)


def test_a_stored_120_window_is_migrated_once():
    """The old shipped default is moved to whole-file on load, once: an operator
    who then deliberately sets 120 again keeps it."""
    config.CONFIG_PATH.write_text(
        '{"loudness": {"window_seconds": 120, "enabled": true}}', "utf-8")
    config.load_config(force=True)
    assert loudness.settings()["window_seconds"] == 0
    stored = json.loads(config.CONFIG_PATH.read_text("utf-8"))
    assert stored["loudness"]["window_seconds"] == 0     # persisted, with its flag
    assert stored["loudness"]["window_migrated"] is True
    # A deliberate later choice of the old value survives the next load.
    config.save_config({"loudness": {"window_seconds": 120}})
    config.load_config(force=True)
    assert loudness.settings()["window_seconds"] == 120
    config.CONFIG_PATH.unlink()
    config.load_config(force=True)


def test_gains_are_regraded_when_the_target_changes(analyzed_library):
    """A stored gain belongs to the settings it was computed under. Changing the
    target used to leave every measured track on the OLD gain while new
    measurements used the new one — a library at two levels."""
    conn = db.connect()
    before = {r["id"]: r["gain_db"] for r in conn.execute(
        "SELECT id, gain_db FROM tracks WHERE lufs_i IS NOT NULL")}
    assert before and any(g is not None for g in before.values())
    config.save_config({"loudness": {"target_lufs": -14.0}})
    assert loudness.recompute_gains() == 3
    rows = conn.execute(
        "SELECT id, lufs_i, true_peak_dbfs, gain_db FROM tracks "
        "WHERE lufs_i IS NOT NULL").fetchall()
    for row in rows:
        assert row["gain_db"] == loudness.gain_for(row["lufs_i"],
                                                   row["true_peak_dbfs"])
        if before[row["id"]] is not None:
            assert row["gain_db"] is None or row["gain_db"] > before[row["id"]]


def test_saving_the_volume_card_regrades_the_library(loudness_client):
    """PUT /api/config must re-derive the stored gains: storing the new target
    while every measured track keeps the old gain splits the library in two."""
    conn = db.connect()
    conn.execute(
        "UPDATE tracks SET lufs_i = -18.0, true_peak_dbfs = -6.0, gain_db = 6.0, "
        "loudness_analyzed_at = 1.0, loudness_algo = ?",
        (loudness.algo_for(loudness.settings()["window_seconds"]),))
    conn.commit()
    r = loudness_client.put("/api/config", json={"loudness": {"target_lufs": -14.0}})
    assert r.status_code == 200
    gains = [row["gain_db"] for row in conn.execute("SELECT gain_db FROM tracks")]
    assert gains and all(g == 4.0 for g in gains), gains   # -14 target, +4 dB


def test_reset_forgets_every_measurement(analyzed_library):
    assert loudness.ANALYZER.queue_size() == 0
    assert loudness.ANALYZER.reset() == 3
    assert loudness.ANALYZER.queue_size() == 3
    row = db.connect().execute(
        "SELECT COUNT(*) AS n FROM tracks WHERE gain_db IS NOT NULL"
    ).fetchone()
    assert row["n"] == 0


# --- broadcast encoding -----------------------------------------------------


def _gain_chain(args: list[str]) -> str:
    """The level stage of the encoder's filter chain.

    The dead-air analyser (``silencedetect``) rides in front of it and passes the
    audio through untouched, so these tests are about what comes after it.
    """
    chain = args[args.index("-af") + 1]
    return chain.split(",", 1)[1] if chain.startswith("silencedetect=") else chain


def test_encode_args_use_static_gain_when_measured():
    args = Broadcaster()._encode_args("/tmp/x.mp3", gain_db=-4.2)
    filters = _gain_chain(args)
    assert filters == "volume=-4.20dB"
    assert "loudnorm" not in filters


def test_encode_args_fall_back_to_dynamic_loudnorm():
    # No measurement yet -> the legacy dynamic chain (unchanged behaviour).
    args = Broadcaster()._encode_args("/tmp/x.mp3")
    filters = _gain_chain(args)
    assert filters.startswith("loudnorm=")
    assert "I=-16.0" in filters


def test_disabled_normalization_ignores_measured_gains():
    config.save_config({"loudness": {"enabled": False}})
    args = Broadcaster()._encode_args("/tmp/x.mp3", gain_db=-4.2)
    assert "loudnorm" in _gain_chain(args)


def test_encode_args_tolerate_a_junk_gain():
    args = Broadcaster()._encode_args("/tmp/x.mp3", gain_db="not-a-number")  # type: ignore[arg-type]
    assert "loudnorm" in args[args.index("-af") + 1]


def test_play_file_uses_the_track_gain_only_for_music(music_dir, has_ffmpeg,
                                                      monkeypatch):
    b = Broadcaster()
    seen: dict[str, object] = {}
    original = b._encode_args

    def spy(path, gain_db=None, prelude=None):
        seen["gain_db"] = gain_db
        seen["prelude"] = prelude
        return original(path, gain_db=gain_db, prelude=prelude)

    monkeypatch.setattr(b, "_encode_args", spy)
    b.add_listener()

    music = {"path": str(music_dir / "a.mp3"), "title": "Alpha", "gain_db": -3.5}
    b._play_file(music["path"], "track", {"track": music})
    assert seen["gain_db"] == -3.5

    # The DJ voice keeps the dynamic chain (one Piper model -> consistent).
    b._play_file(music["path"], "dj",
                 {"track": music, "dj_text": "hello"})
    assert seen["gain_db"] is None


# --- HTTP API ---------------------------------------------------------------


@pytest.fixture
def loudness_client(music_dir, has_ffmpeg, monkeypatch):
    """Real app, broadcaster stubbed, loudness autostart OFF for determinism."""
    config.save_config({"music_dir": str(music_dir),
                        "loudness": {"autostart": False}})
    library.scan_library(str(music_dir))

    from app import server
    from app.scheduler import SCHEDULER

    monkeypatch.setattr(BROADCASTER, "start", lambda: None)
    monkeypatch.setattr(BROADCASTER, "stop", lambda: None)
    monkeypatch.setattr(SCHEDULER, "start", lambda: None)
    SCHEDULER.clear()
    with TestClient(server.app) as c:
        yield c
    loudness.ANALYZER.stop()


def test_loudness_status_endpoint(loudness_client):
    body = loudness_client.get("/api/loudness/status").json()
    assert body["running"] is False
    assert body["enabled"] is True
    assert body["queue"] == 3
    assert body["settings"]["target_lufs"] == -16.0
    # Library-scoped progress: the card's bar/status line must work even when no
    # run has happened in this process (a run's counters reset on restart).
    assert body["library_total"] == 3
    assert body["library_measured"] == 0
    assert body["library_graded"] == 0
    assert body["done"] == 0 and body["total"] == 0
    # The UI's main status payload carries it too.
    assert "loudness" in loudness_client.get("/api/status").json()


def test_loudness_config_roundtrip(loudness_client):
    r = loudness_client.put("/api/config", json={
        "loudness": {"target_lufs": -14.0, "max_boost_db": 3.0, "workers": 2}})
    assert r.status_code == 200
    cfg = loudness_client.get("/api/config").json()["loudness"]
    assert cfg["target_lufs"] == -14.0
    assert cfg["max_boost_db"] == 3.0
    assert cfg["workers"] == 2
    assert cfg["window_seconds"] == 0              # untouched defaults survive


def test_analyze_stop_reset_endpoints(loudness_client, has_ffmpeg):
    started = loudness_client.post("/api/loudness/analyze",
                                   json={"workers": 1}).json()
    assert started["enabled"] is True
    # Wait for the pass to finish (three 1-second files).
    deadline = time.time() + 60
    while time.time() < deadline:
        status = loudness_client.get("/api/loudness/status").json()
        if not status["running"] and status["queue"] == 0:
            break
        time.sleep(0.3)
    status = loudness_client.get("/api/loudness/status").json()
    assert status["analyzed"] == 3
    assert status["queue"] == 0
    # Library progress reflects the finished pass (this is what the card shows).
    assert status["library_total"] == 3
    assert status["library_measured"] == 3
    assert status["library_graded"] == 3

    # Measured gains are visible to the library list the UI renders.
    tracks = loudness_client.get("/api/library/tracks").json()
    assert all(t["gain_db"] is not None for t in tracks)

    loudness_client.post("/api/loudness/stop")
    assert loudness_client.get("/api/loudness/status").json()["running"] is False

    reset = loudness_client.post("/api/loudness/reset").json()
    assert reset["reset"] == 3
    assert reset["status"]["queue"] == 3


# --- the analyzer versus a broken environment -------------------------------


@pytest.fixture
def pending_library(music_dir, has_ffmpeg):
    """A scanned library whose loudness queue has not been drained yet."""
    config.save_config({"music_dir": str(music_dir)})
    library.scan_library(str(music_dir))
    loudness.ANALYZER.stop()
    assert loudness.ANALYZER.queue_size() == 3
    yield music_dir
    loudness.ANALYZER.stop()


def _drain(analyzer, timeout_s=60.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline and analyzer.running:
        time.sleep(0.1)


def test_a_true_peak_that_cannot_be_capped_uses_the_dynamic_chain():
    """The true-peak cap is a promise: for a source so hot that holding the
    ceiling would cut past the allowed floor, there is no static gain at all
    (the dynamic chain limits the peak itself) — never a boost over the cap."""
    assert loudness.gain_for(-10.0, 20.0) is None
    # The cap is applied after the clamp, so nothing can exceed the ceiling —
    # and whenever a static gain is returned it also lands within tolerance of
    # the target (a clamped miss returns None instead).
    target = loudness.settings()["target_lufs"]
    for lufs in (-24.0, -18.0, -12.0, -8.0):
        for peak in (-12.0, -6.0, -1.0, 3.0, 8.0):
            gain = loudness.gain_for(lufs, peak)
            if gain is None:
                continue
            assert peak + gain <= loudness.settings()["true_peak_ceiling"] + 1e-9
            assert abs(lufs + gain - target) <= loudness._CLAMP_TOLERANCE_LU


def test_digital_silence_at_the_gate_is_not_a_maximum_boost():
    assert loudness.gain_for(-70.0) is None      # the gate is inclusive
    assert loudness.gain_for(-70.01) is None
    # Just above the gate is a measurement, but nothing that quiet can be
    # brought near the target by a static gain, so it has none either.
    assert loudness.gain_for(-69.9) is None
    assert loudness.gain_for(-20.0) is not None


def test_an_unavailable_ffmpeg_leaves_the_library_queued(pending_library, monkeypatch):
    """If ffmpeg cannot run at all nothing may be stamped: recording "measured,
    no gain" would drain the queue and nothing would ever retry it."""
    analyzer = loudness.ANALYZER

    def boom(path, *args, **kwargs):
        raise loudness.AnalysisUnavailable("ffmpeg: No such file or directory")

    monkeypatch.setattr(loudness, "measure", boom)
    analyzer.start(workers=1)
    _drain(analyzer, 30.0)

    assert analyzer.analyzed == 0
    assert analyzer.queue_size() == 3                 # nothing was stamped
    assert analyzer._claimed == set()                 # and no claim was left
    assert analyzer.error and "unavailable" in analyzer.error


def test_a_failed_store_is_not_counted_as_analyzed(pending_library, monkeypatch):
    """A database that refuses the write must leave the row pending (and its
    claim released) instead of reporting the pass as done."""
    analyzer = loudness.ANALYZER

    def boom(track_id, result):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(analyzer, "_store", boom)
    analyzer.start(workers=1)
    _drain(analyzer)

    assert analyzer.analyzed == 0
    assert analyzer.failed == 1
    assert analyzer.queue_size() == 3
    assert analyzer._claimed == set()
    assert analyzer.error and "store" in analyzer.error


def test_a_reset_mid_analysis_is_not_overwritten(pending_library, monkeypatch):
    """Reset lands while a worker is inside ffmpeg (it can be minutes): that
    worker's result must be dropped, not written back over the cleared library."""
    analyzer = loudness.ANALYZER
    real_measure = loudness.measure

    def measure_then_reset(path, *args, **kwargs):
        result = real_measure(path, *args, **kwargs)
        analyzer.reset()          # the operator's Reset, mid-analysis
        return result

    monkeypatch.setattr(loudness, "measure", measure_then_reset)
    analyzer.start(workers=1)
    _drain(analyzer)

    assert analyzer.analyzed == 0
    assert analyzer.queue_size() == 3
    row = db.connect().execute(
        "SELECT COUNT(*) AS n FROM tracks WHERE loudness_analyzed_at IS NOT NULL"
    ).fetchone()
    assert row["n"] == 0          # the stale measurement never landed


def test_a_start_that_arrives_mid_pass_is_honoured(pending_library, monkeypatch):
    """A scan that finishes while the pool is winding down calls start(): that
    must not be swallowed by `if running` — the new rows have to be measured."""
    analyzer = loudness.ANALYZER
    gate = threading.Event()
    real_measure = loudness.measure

    def slow_measure(path, *args, **kwargs):
        gate.wait(10.0)
        return real_measure(path, *args, **kwargs)

    monkeypatch.setattr(loudness, "measure", slow_measure)

    calls: list[float] = []
    real_start = analyzer.start

    def counting_start(workers=None):
        calls.append(time.monotonic())
        return real_start(workers)

    monkeypatch.setattr(analyzer, "start", counting_start)
    analyzer.start(workers=1)          # first pass, parked inside measure()
    assert analyzer.running
    analyzer.start(workers=1)          # the scan's autostart, mid-pass
    assert analyzer._pending is True   # remembered, not dropped
    gate.set()
    deadline = time.time() + 60
    while time.time() < deadline and analyzer._pending:
        time.sleep(0.1)
    assert len(calls) >= 3, "the request must have started a second pass"
