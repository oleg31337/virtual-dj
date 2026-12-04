"""Scheduler: queue mechanics and DJ-break cadence."""

from __future__ import annotations

from app import config, library
from app.scheduler import Scheduler


def _fresh(music_dir):
    library.scan_library(str(music_dir))
    return Scheduler()


def test_refill_pulls_from_library(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    assert sched.refill(10) > 0
    # All three are playable: the two tagged files, plus the untagged
    # "Band Three - Gamma.mp3" whose clean filename guess is kept (web
    # confirmation no longer excludes a usable guess).
    assert len(sched.peek()) == 3


def test_pop_next_returns_tracks(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(10)
    track, _, _ = sched.pop_next()
    assert track["path"]


def test_queue_auto_refills_when_drained(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(3)
    for _ in range(10):
        assert sched.pop_next() is not None  # never runs dry


def test_enqueue_specific_tracks(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    ids = [t["id"] for t in library.query_tracks()]
    assert sched.enqueue_track_ids(ids[:2]) == 2
    assert [i["track"]["id"] for i in sched.peek()] == ids[:2]


def test_enqueue_next_jumps_the_line(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    ids = [t["id"] for t in library.query_tracks()]
    sched.enqueue_track_ids([ids[0]])
    sched.enqueue_track_ids([ids[1]], position="next")
    assert sched.peek()[0]["track"]["id"] == ids[1]


def test_enqueue_ignores_unknown_ids(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    assert sched.enqueue_track_ids([999999]) == 0


def test_remove_and_clear(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(10)
    uid = sched.peek()[0]["uid"]
    assert sched.remove(uid) is True
    assert sched.remove(uid) is False
    sched.clear()
    assert sched.peek() == []


def test_move_reorders(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(10)
    items = sched.peek()
    last_uid = items[-1]["uid"]
    assert sched.move(last_uid, 0) is True
    assert sched.peek()[0]["uid"] == last_uid


def test_replace_swaps_the_whole_queue(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(10)
    ids = [t["id"] for t in library.query_tracks()][:1]
    assert sched.replace(ids) == 1
    assert len(sched.peek()) == 1


def test_dj_cadence_fixed_when_min_equals_max():
    # When talk_min == talk_max the interval is deterministic (no randomness).
    config.save_config({"dj": {"enabled": True, "talk_min": 3, "talk_max": 3}})
    sched = Scheduler()
    # Simulate filling the queue: each wrap stamps a dj_requested decision.
    items = [sched._wrap({"id": i}) for i in range(9)]
    due = [bool(it["dj_requested"]) for it in items]
    # First talk lands on index 3, then every 3 tracks -> indices 3 and 6.
    assert due == [False, False, False, True, False, False, True, False, False]


def test_dj_cadence_zero_means_never():
    config.save_config({"dj": {"enabled": True, "talk_min": 0, "talk_max": 0}})
    sched = Scheduler()
    items = [sched._wrap({"id": i}) for i in range(6)]
    assert not any(it["dj_requested"] for it in items)


def test_dj_disabled_overrides_cadence():
    config.save_config({"dj": {"enabled": False, "talk_min": 1, "talk_max": 1}})
    sched = Scheduler()
    items = [sched._wrap({"id": i}) for i in range(4)]
    assert not any(it["dj_requested"] for it in items)


def test_dj_random_interval_stays_in_range():
    # Over many rolls the stamped gaps should all fall inside [talk_min, talk_max].
    config.save_config({"dj": {"enabled": True, "talk_min": 2, "talk_max": 5}})
    sched = Scheduler()
    items = [sched._wrap({"id": i}) for i in range(600)]
    talks = [i for i, it in enumerate(items) if it["dj_requested"]]
    gaps = [talks[i + 1] - talks[i] for i in range(len(talks) - 1)]
    assert gaps, "expected some talks to occur"
    assert all(2 <= g <= 5 for g in gaps)


def test_prefetch_and_consumer_agree_on_dj_decision():
    # Both paths read the same stamped dj_requested flag, so they can never
    # disagree (no double-talk, no missed gap).
    config.save_config({"dj": {"enabled": True, "talk_min": 1, "talk_max": 2}})
    sched = Scheduler()
    items = [sched._wrap({"id": i}) for i in range(50)]
    for it in items:
        assert sched._dj_due(it, 0) == bool(it["dj_requested"])


def test_genre_filter_applies_to_refill(music_dir, has_ffmpeg):
    library.scan_library(str(music_dir))
    config.save_config({"playback": {"genres": ["Rock"], "shuffle": False}})
    sched = Scheduler()
    sched.refill(10)
    assert [i["track"]["title"] for i in sched.peek()] == ["Alpha"]


def test_impossible_filter_falls_back_to_whole_library(music_dir, has_ffmpeg):
    """The stream must never go silent because a filter matched nothing."""
    library.scan_library(str(music_dir))
    config.save_config({"playback": {"genres": ["NoSuchGenreAnywhere"]}})
    sched = Scheduler()
    assert sched.refill(10) > 0


def test_status_reports_counts(music_dir, has_ffmpeg):
    sched = _fresh(music_dir)
    sched.refill(10)
    status = sched.status()
    assert status["queue_length"] == 3
    assert status["tracks_played"] == 0
    sched.pop_next()
    assert sched.status()["tracks_played"] == 1


def test_leftover_language_strategy_degrades_to_genre(monkeypatch):
    # The "language" program strategy was removed (language detection is gone).
    # A config that still has strategy:"language" saved must degrade to genre
    # grouping instead of crashing on a missing dimension.
    config.save_config({"playback": {
        "genres": [], "artists": [], "shuffle": True,
        "program": {"enabled": True, "size": 5, "strategy": "language"}}})

    themes_called = []
    monkeypatch.setattr(
        library, "program_themes",
        lambda strategy: themes_called.append(strategy) or [])
    monkeypatch.setattr(
        library, "query_tracks",
        lambda **kw: [
            {"id": 1, "path": "/x/1.mp3", "title": "t", "artist": "A",
             "album": "Al", "genre": "G", "year": "2000", "duration": 10.0},
            {"id": 2, "path": "/x/2.mp3", "title": "t2", "artist": "A",
             "album": "Al", "genre": "G", "year": "2000", "duration": 10.0},
        ])

    sched = Scheduler()
    items = sched._build_programs(3)
    # No language themes exist, so nothing is built; the important assertion
    # is that program_themes was consulted with the coerced "genre" strategy.
    assert themes_called == ["genre"]
    for it in items:
        assert it["program"]["kind"] != "language"


def test_break_preparation_attempts_are_bounded(music_dir, has_ffmpeg, monkeypatch):
    """A break that cannot be prepared must not be retried forever.

    The prefetch loop runs every 5 s (and on every refill). Retrying an
    unpreparable item each time meant an LLM call every few seconds forever —
    the incident where an unmounted library saturated the DJ model.
    """
    from app import dj, scheduler
    library.scan_library(str(music_dir))
    sched = Scheduler()
    sched.refill(6)

    calls = {"n": 0}

    def failing_prepare(*a, **kw):
        calls["n"] += 1
        return None

    monkeypatch.setattr(dj, "prepare_break", failing_prepare)
    # Force every queued item to want a break, so the prefetch loop always has
    # something to work on.
    with sched._lock:
        for item in sched._queue:
            item["dj_requested"] = True

    for _ in range(10):
        sched._prefetch_once()

    flagged = len(sched._queue)
    assert calls["n"] <= flagged * scheduler.MAX_BREAK_ATTEMPTS, (
        f"prepared {calls['n']} times for {flagged} items — retries are not "
        "bounded")
    assert calls["n"] > 0, "the prefetch loop should still try"


def test_break_attempts_are_cleared_when_the_queue_is_rebuilt(music_dir, has_ffmpeg):
    from app import scheduler
    library.scan_library(str(music_dir))
    sched = Scheduler()
    sched.refill(6)
    sched._attempts[12345] = 2
    sched.clear()
    assert sched._attempts == {}


def test_peek_window_is_clamped():
    """The queue endpoint takes its limit from the query string."""
    sched = Scheduler()
    with sched._lock:
        sched._queue = [
            {"uid": i, "track": {"id": i, "path": f"/x/{i}.mp3"}}
            for i in range(20)
        ]
    assert len(sched.peek(5)) == 5
    assert len(sched.peek(99999)) == 20
    assert len(sched.peek(-1)) == 1          # negatives no longer mean "all"


def test_wrap_hands_out_unique_uids_under_concurrency():
    """`_wrap` stamps both the DJ cadence counter and the queue uid, and it is
    called from API threads, the broadcaster and the prefetch worker.

    Without the lock two producers could hand out the same uid — and then a DJ
    break prepared for one queue item would be played against another track.
    """
    import sys
    import threading

    sched = Scheduler()
    track = {"id": 1, "path": "/x/a.mp3"}
    seen: list[int] = []
    collect = threading.Lock()
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)          # force frequent thread switches
    try:
        def worker():
            mine = [sched._wrap(dict(track))["uid"] for _ in range(200)]
            with collect:
                seen.extend(mine)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert len(seen) == 1600
    assert len(set(seen)) == 1600, "duplicate queue uids handed out"


def test_repeat_window_below_the_floor_does_not_break_the_ladder(music_dir, has_ffmpeg):
    """A 1-song window is a valid request, not an IndexError.

    The ladder used to be built with `while current >= REPEAT_WINDOW_FLOOR`, so
    ``playback.repeat_window == 1`` produced an empty list and ``ladder[-1]``
    raised inside refill — the queue could never fill again and the station went
    silent. (The web slider steps by 10, but the API and a hand-edited
    config.json both accept 1.)
    """
    from app import config

    config.save_config({"playback": {"repeat_window": 1}})
    assert Scheduler._repeat_ladder() == [1, 0]
    # ...and the queue still fills with that setting in force.
    sched = _fresh(music_dir)
    assert sched.refill(10) > 0
    assert len(sched.peek()) > 0


def test_repeat_window_ladders_shrink_to_the_floor(music_dir, has_ffmpeg):
    from app import config

    config.save_config({"playback": {"repeat_window": 50}})
    ladder = Scheduler._repeat_ladder()
    assert ladder[0] == 50 and ladder[-1] == 0
    assert all(a >= b for a, b in zip(ladder, ladder[1:]))  # monotonic
    config.save_config({"playback": {"repeat_window": 0}})
    assert Scheduler._repeat_ladder() == [0]


def test_refill_is_serialized(music_dir, has_ffmpeg):
    """Two producers must not build a queue from the same pre-append snapshot.

    The broadcast thread (pop_next -> ensure_filled) and the look-ahead thread
    (_prefetch_once -> ensure_filled) both call refill(). Without a mutex they
    fetched from the same queue snapshot and enqueued the SAME tracks twice into
    one queue (measured: 40 queued, 30 unique), defeating repeat_window and the
    artist-spacing rule.
    """
    import threading
    import time as _time

    sched = _fresh(music_dir)
    inside = []
    peak = [0]
    lock = threading.Lock()

    def slow_refill(_count=10):
        with lock:
            inside.append(1)
            peak[0] = max(peak[0], len(inside))
        _time.sleep(0.15)          # widen the window the mutex has to close
        with lock:
            inside.pop()
        return 0

    sched._refill_locked = slow_refill     # the body the mutex protects
    threads = [threading.Thread(target=sched.refill, args=(10,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert peak[0] == 1, f"{peak[0]} refills ran concurrently"
