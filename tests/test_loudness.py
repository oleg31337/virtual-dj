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
    # would push a -2.0 dBFS peak over the -1.5 ceiling. The ceiling wins over
    # the target — the track still gets a FIXED gain (+0.5), it just lands
    # 3.5 dB under target. A dynamic chain would reach the target by riding the
    # level inside the song, which is the one thing this must not do.
    assert loudness.gain_for(-20.0, -2.0) == 0.5
    # A cap that still lands on target keeps the full gain: needs +5.2, capped
    # at +4.7, on-air -16.3.
    assert loudness.gain_for(-21.2, -6.2) == 4.7


def test_boost_and_cut_caps():
    # The caps bound the gain...
    assert loudness.gain_for(-22.0, None) == 6.0      # max_boost, lands on target
    assert loudness.gain_for(-3.4, None) == -12.0     # min_gain, -15.4 on air
    # ...and a track a cap stops short of the target keeps its clamped FIXED
    # gain: no amount of clamping may hand it to a chain that rides the level
    # (that pumped inside the song and jumped across crossfades).
    assert loudness.gain_for(-40.0, None) == 6.0      # needs +24, capped +6
    assert loudness.gain_for(0.0, None) == -12.0      # needs -16, capped -12
    assert loudness.gain_for(-1.0, None) == -12.0     # needs -15, capped -12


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
        old = before[row["id"]]
        if old is not None:
            # A higher target never lowers a gain; rows already sitting on a cap
            # (max boost / the true-peak ceiling) stay where they are.
            assert row["gain_db"] >= old
    assert any(row["gain_db"] > (before[row["id"]] or -99.0) for row in rows)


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


def test_encode_args_never_use_a_dynamic_chain():
    """One fixed gain or nothing: a single-pass loudnorm rides the level inside
    the song and pumps. No input may put a dynamic filter on the air."""
    b = Broadcaster()
    for gain in (None, 0.0, "not-a-number", 3.5):
        args = b._encode_args("/tmp/x.mp3", gain_db=gain)  # type: ignore[arg-type]
        assert "loudnorm" not in args[args.index("-af") + 1]
    assert _gain_chain(b._encode_args("/tmp/x.mp3")) == "anull"
    assert _gain_chain(b._encode_args("/tmp/x.mp3", gain_db=0.0)) == "anull"
    assert _gain_chain(b._encode_args("/tmp/x.mp3", gain_db="junk")) == "anull"  # type: ignore[arg-type]


def test_disabled_normalization_ignores_measured_gains():
    config.save_config({"loudness": {"enabled": False}})
    args = Broadcaster()._encode_args("/tmp/x.mp3", gain_db=-4.2)
    chain = _gain_chain(args)
    assert "volume" not in chain
    assert "loudnorm" not in chain


def test_crossfade_uses_each_side_s_own_fixed_gain():
    """Both sides of an overlap play at the gain they play at alone, so the
    level neither steps nor drifts during the fade (it used to run two dynamic
    chains side by side)."""
    args = Broadcaster()._encode_args(
        "/music/next.mp3", gain_db=-2.5,
        prelude={"path": "/music/prev.mp3", "offset": 178.0, "fade": 2.0,
                 "prev_gain_db": -6.0},
    )
    graph = args[args.index("-filter_complex") + 1]
    assert "loudnorm" not in graph
    assert "volume=-6.00dB" in graph          # the outgoing song
    assert "volume=-2.50dB" in graph          # the incoming song
    assert "acrossfade=d=2.000" in graph


def test_play_file_resolves_the_gain_per_song(music_dir, has_ffmpeg, monkeypatch):
    """A song asks for its own measured gain; a DJ clip is left alone (it was
    mastered, and trimmed by dj.gain_db, when it was rendered)."""
    b = Broadcaster()
    seen: dict[str, object] = {}
    original = b._encode_args

    def spy(path, gain_db=None, prelude=None):
        seen["gain_db"] = gain_db
        return original(path, gain_db=gain_db, prelude=prelude)

    asked: list[object] = []

    def fake_gain(track):
        asked.append(track.get("id"))
        return -3.5

    monkeypatch.setattr(loudness, "ensure_gain", fake_gain)
    monkeypatch.setattr(b, "_encode_args", spy)
    b.add_listener()

    music = {"id": 7, "path": str(music_dir / "a.mp3"), "title": "Alpha"}
    b._play_file(music["path"], "track", {"track": music})
    assert seen["gain_db"] == -3.5
    assert asked == [7]

    b._play_file(music["path"], "dj",
                 {"track": music, "dj_text": "hello"})
    assert seen["gain_db"] is None
    assert asked == [7]                        # the DJ clip was not measured


# --- the gain for the air: resolved per song, measured on demand -----------


def test_ensure_gain_measures_a_song_that_was_never_analyzed(music_dir, has_ffmpeg):
    """The air never waits for the background pass: a song with no measurement
    is measured here, stored, and plays at THAT fixed gain for its whole
    length (the alternative used to be a dynamic chain that rode the level)."""
    config.save_config({"music_dir": str(music_dir)})
    library.scan_library(str(music_dir))
    loudness.ANALYZER.stop()
    row = db.connect().execute(
        "SELECT id, path, gain_db FROM tracks WHERE path LIKE '%a.mp3'"
    ).fetchone()
    assert row is not None and row["gain_db"] is None
    assert loudness.ANALYZER.queue_size() == 3        # nothing analyzed yet

    gain = loudness.ensure_gain({"id": row["id"], "path": row["path"]})

    assert gain is not None
    stored = db.connect().execute(
        "SELECT lufs_i, true_peak_dbfs, gain_db, loudness_algo FROM tracks "
        "WHERE id = ?", (row["id"],),
    ).fetchone()
    assert stored["lufs_i"] is not None
    assert stored["gain_db"] == pytest.approx(gain)
    assert stored["gain_db"] == pytest.approx(
        loudness.gain_for(stored["lufs_i"], stored["true_peak_dbfs"]))
    assert stored["loudness_algo"] == loudness.algo_for(
        loudness.settings()["window_seconds"])
    assert loudness.ANALYZER.queue_size() == 2        # one fewer for the pass


def test_ensure_gain_reads_the_stored_row_without_measuring(analyzed_library,
                                                            monkeypatch):
    """The normal path costs one SELECT and zero ffmpeg."""
    row = db.connect().execute(
        "SELECT id, path, gain_db FROM tracks WHERE path LIKE '%a.mp3'"
    ).fetchone()
    assert row["gain_db"] is not None

    def no_measure(*args, **kwargs):
        raise AssertionError("a graded track must not be measured again")

    monkeypatch.setattr(loudness, "measure", no_measure)
    track = {"id": row["id"], "path": row["path"]}
    assert loudness.ensure_gain(track) == pytest.approx(row["gain_db"])


def test_ensure_gain_grades_a_measured_row_stored_without_a_gain(analyzed_library):
    """A row measured under the old policy (lufs + peak stored, no gain) must
    not cost a second ffmpeg pass — the numbers are already in the row."""
    row = db.connect().execute(
        "SELECT id, path, gain_db FROM tracks WHERE path LIKE '%a.mp3'"
    ).fetchone()
    conn = db.connect()
    conn.execute("UPDATE tracks SET gain_db = NULL WHERE id = ?", (row["id"],))
    conn.commit()

    gain = loudness.ensure_gain({"id": row["id"], "path": row["path"]})

    assert gain is not None and gain != 0.0
    stored = db.connect().execute(
        "SELECT gain_db FROM tracks WHERE id = ?", (row["id"],)).fetchone()
    assert stored["gain_db"] == pytest.approx(gain)


def test_ensure_gain_is_none_when_normalization_is_off(music_dir, has_ffmpeg):
    config.save_config({"loudness": {"enabled": False}})
    assert loudness.ensure_gain({"id": 1, "path": str(music_dir / "a.mp3")}) is None


def test_ensure_gain_airs_an_unmeasurable_file_untouched(tmp_path, has_ffmpeg):
    """Garbage or a vanished file: 0 dB (its own level), never a boost and
    never a dynamic chain."""
    junk = tmp_path / "broken.mp3"
    junk.write_bytes(b"not audio at all " * 200)
    assert loudness.ensure_gain({"path": str(junk)}) == 0.0
    assert loudness.ensure_gain({"path": str(tmp_path / "gone.mp3")}) == 0.0


def test_broadcaster_uses_the_warmed_gain(monkeypatch):
    b = Broadcaster()
    monkeypatch.setattr(loudness, "ensure_gain", lambda track: -5.25)
    assert b._track_gain({"track": {"id": 42, "path": "/x.mp3"}}) == -5.25


def test_broadcaster_never_waits_unbounded_for_a_gain(monkeypatch):
    """A measurement that outruns GAIN_WAIT_S must not hold the air: the song
    plays at its own level and the finished number is used next time."""
    from app import stream

    gate = threading.Event()

    def slow(track):
        gate.wait(timeout=10)
        return -5.25

    monkeypatch.setattr(loudness, "ensure_gain", slow)
    monkeypatch.setattr(stream, "GAIN_WAIT_S", 0.2)
    b = Broadcaster()
    started = time.monotonic()
    assert b._track_gain({"track": {"id": 43, "path": "/x.mp3"}}) == 0.0
    assert time.monotonic() - started < 3.0
    gate.set()
    # Once ready, the same track's number is there without a new measurement.
    assert b._track_gain({"track": {"id": 43, "path": "/x.mp3"}}) == -5.25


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
    # A fresh app process has no run counters; the module-level analyzer may
    # still carry the totals of an earlier test's pass in this process.
    loudness.ANALYZER.stop()
    loudness.ANALYZER.total = loudness.ANALYZER.analyzed = 0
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


def test_a_true_peak_that_cannot_be_capped_still_gets_a_fixed_gain():
    """The true-peak cap is a promise and it wins over the cut floor: a source
    so hot that holding the ceiling needs a deeper cut than min_gain_db gets
    that cut anyway. A very quiet airing is a much smaller sin than a clipped
    one — and handing the file to a dynamic chain (which used to happen here)
    is not an option: it rides the level inside the song."""
    assert loudness.gain_for(-10.0, 20.0) == -21.5     # ceiling -1.5 - 20
    target = loudness.settings()["target_lufs"]
    for lufs in (-24.0, -18.0, -12.0, -8.0):
        for peak in (-12.0, -6.0, -1.0, 3.0, 8.0):
            gain = loudness.gain_for(lufs, peak)
            assert gain is not None                # measurable => a fixed gain
            assert peak + gain <= loudness.settings()["true_peak_ceiling"] + 1e-9
            assert abs(lufs + gain - target) <= max(
                loudness.settings()["max_boost_db"],
                abs(loudness.settings()["min_gain_db"])) + abs(peak) + 1e-9


def test_digital_silence_at_the_gate_is_not_a_maximum_boost():
    assert loudness.gain_for(-70.0) is None      # the gate is inclusive
    assert loudness.gain_for(-70.01) is None
    # Anything above the gate is a measurement and plays at its fixed gain.
    assert loudness.gain_for(-69.9) == 6.0
    assert loudness.gain_for(-20.0) == 4.0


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
