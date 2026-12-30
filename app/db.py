"""SQLite storage for the music library, DJ scripts, presets and history."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from . import config

_LOCAL = threading.local()

# Every connection this process has opened, keyed by id(). Thread-local
# storage alone cannot reach another thread's connection, and both shutdown
# and the test fixtures need to drop them ALL: a request served on a worker
# thread (Starlette's TestClient, the broadcaster) would otherwise keep a
# connection to a *previous* database file alive and silently write there.
_OPEN: dict[int, sqlite3.Connection] = {}
_OPEN_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT NOT NULL UNIQUE,
    title       TEXT,
    artist      TEXT,
    album       TEXT,
    genre       TEXT,
    year        TEXT,
    duration    REAL,
    mtime       REAL,
    size        INTEGER,
    missing     INTEGER NOT NULL DEFAULT 0,
    -- Tracks we cannot announce (unreadable script, no usable name) are kept
    -- in the table for the stats panel but excluded from every playlist.
    excluded    INTEGER NOT NULL DEFAULT 0,
    exclude_reason TEXT,
    -- Where title/artist ultimately came from: tags, path, or web.
    meta_source TEXT,
    added_at    REAL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks(artist);
CREATE INDEX IF NOT EXISTS idx_tracks_genre  ON tracks(genre);
CREATE INDEX IF NOT EXISTS idx_tracks_missing ON tracks(missing);

-- Cache of web confirmation lookups, keyed on "artist|title".
CREATE TABLE IF NOT EXISTS web_lookups (
    query       TEXT PRIMARY KEY,
    result      TEXT NOT NULL,
    fetched_at  REAL DEFAULT (strftime('%s','now'))
);

-- Cache of local-LLM metadata resolutions (genre + corrupt-tag name recovery),
-- keyed on the inputs. Same idea as web_lookups: a rescan costs nothing.
CREATE TABLE IF NOT EXISTS ai_lookups (
    query       TEXT PRIMARY KEY,
    result      TEXT NOT NULL,
    fetched_at  REAL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS enrichment (
    track_id    INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    facts       TEXT,
    source      TEXT,
    fetched_at  REAL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS dj_scripts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER REFERENCES tracks(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    audio_path  TEXT,
    duration    REAL,
    created_at  REAL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_dj_track ON dj_scripts(track_id);

CREATE TABLE IF NOT EXISTS presets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    payload     TEXT NOT NULL,
    created_at  REAL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER,
    played_at   REAL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_history_played ON history(played_at);
"""


def connect() -> sqlite3.Connection:
    """Return a thread-local connection (SQLite objects are not thread-safe)."""
    conn = getattr(_LOCAL, "conn", None)
    if conn is not None:
        # Another thread may have closed it (``close_all`` at shutdown or in
        # the test fixtures) — never hand back a dead connection.
        with _OPEN_LOCK:
            alive = _OPEN.get(id(conn)) is conn
        if not alive:
            conn = None
    if conn is None:
        config.ensure_dirs()
        Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _LOCAL.conn = conn
        with _OPEN_LOCK:
            _OPEN[id(conn)] = conn
    return conn


def init_db() -> None:
    conn = connect()
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()


# Columns added after the first release. ``CREATE TABLE IF NOT EXISTS`` is a
# no-op on an existing database, so new columns must be added explicitly.
_ADDED_COLUMNS = (
    ("tracks", "excluded", "INTEGER NOT NULL DEFAULT 0"),
    ("tracks", "exclude_reason", "TEXT"),
    ("tracks", "meta_source", "TEXT"),
    ("tracks", "ai_resolved", "INTEGER NOT NULL DEFAULT 0"),
    ("tracks", "ai_genre", "INTEGER NOT NULL DEFAULT 0"),
    # Loudness normalization (EBU R128). ``gain_db`` is the fixed gain the
    # broadcaster applies for the whole song; NULL means "not measured yet"
    # (measured on demand before the song airs — see loudness.ensure_gain).
    ("tracks", "lufs_i", "REAL"),
    ("tracks", "true_peak_dbfs", "REAL"),
    ("tracks", "gain_db", "REAL"),
    ("tracks", "loudness_analyzed_at", "REAL"),
    ("tracks", "loudness_algo", "TEXT"),
)


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring an older database up to the current schema, in place."""
    for table, column, decl in _ADDED_COLUMNS:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})")
        }
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    # The playable index spans a column added after release; create it here so
    # it exists for both brand-new and pre-existing databases.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tracks_playable "
        "ON tracks(missing, excluded)"
    )
    # The loudness analyzer scans "everything not measured yet" on every
    # tick/claim, so the queue predicate gets an index of its own.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tracks_loudness "
        "ON tracks(loudness_analyzed_at)"
    )
    # ai_lookups may not exist on databases created before this release.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ai_lookups ("
        "query TEXT PRIMARY KEY, result TEXT NOT NULL, "
        "fetched_at REAL DEFAULT (strftime('%s','now')));"
    )
    # Per-song language detection was removed as unreliable (the DJ language
    # is now a property of the chosen voice, not of each track). Drop the
    # leftover column, its index, and the artist-origin cache table from
    # databases created by older releases.
    track_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(tracks)")
    }
    if "language" in track_cols:
        conn.execute("DROP INDEX IF EXISTS idx_tracks_language")
        conn.execute("ALTER TABLE tracks DROP COLUMN language")
    conn.execute("DROP TABLE IF EXISTS artist_origin")


def close() -> None:
    """Close this thread's connection (other threads keep theirs)."""
    conn = getattr(_LOCAL, "conn", None)
    if conn is not None:
        _LOCAL.conn = None
        with _OPEN_LOCK:
            _OPEN.pop(id(conn), None)
        conn.close()


def close_all() -> None:
    """Close every connection this process opened, on whatever thread.

    Shutdown and the test fixtures use this: closing only the caller's
    connection leaves a worker thread holding the old database file open.
    """
    with _OPEN_LOCK:
        conns = list(_OPEN.values())
        _OPEN.clear()
    for conn in conns:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    if getattr(_LOCAL, "conn", None) is not None:
        _LOCAL.conn = None


def rows_to_dicts(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


# --- presets ---------------------------------------------------------------

def save_preset(name: str, payload: dict[str, Any]) -> None:
    conn = connect()
    conn.execute(
        "INSERT INTO presets(name, payload) VALUES(?, ?) "
        "ON CONFLICT(name) DO UPDATE SET payload=excluded.payload",
        (name, json.dumps(payload)),
    )
    conn.commit()


def list_presets() -> list[dict[str, Any]]:
    rows = connect().execute(
        "SELECT id, name, payload, created_at FROM presets ORDER BY name"
    ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["payload"] = json.loads(item["payload"])
        except (TypeError, json.JSONDecodeError):
            item["payload"] = {}
        out.append(item)
    return out


def get_preset(name: str) -> dict[str, Any] | None:
    row = connect().execute(
        "SELECT payload FROM presets WHERE name = ?", (name,)
    ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except (TypeError, json.JSONDecodeError):
        return None


def delete_preset(name: str) -> bool:
    conn = connect()
    cur = conn.execute("DELETE FROM presets WHERE name = ?", (name,))
    conn.commit()
    return cur.rowcount > 0


# --- library health --------------------------------------------------------

def mark_missing(track_id: int | None) -> None:
    """Flag a track whose file could not be played.

    ``query_tracks`` filters ``missing = 0``, so the row immediately leaves the
    playable pool. Without this, a library whose files vanished (unmounted
    share, moved folder) makes the broadcaster burn through the whole queue at
    ~1000 items/s and refill forever — which also hammers the DJ LLM, because
    every refill stamps new talks. A scan later deletes the row for real.
    """
    if track_id is None:
        return
    conn = connect()
    conn.execute("UPDATE tracks SET missing = 1 WHERE id = ?", (int(track_id),))
    conn.commit()


def unplayable_count() -> int:
    """Rows flagged as missing by playback (not by a scan)."""
    row = connect().execute(
        "SELECT COUNT(*) AS n FROM tracks WHERE missing = 1").fetchone()
    return int(row["n"] or 0)


def missing_rows() -> list[tuple[int, str]]:
    """``(id, path)`` of every flagged row, for the post-outage heal."""
    conn = connect()
    return [(int(row["id"]), str(row["path"])) for row in conn.execute(
        "SELECT id, path FROM tracks WHERE missing = 1 ORDER BY id")]


def clear_missing(track_ids: list[int]) -> int:
    """Return flagged tracks to the playable pool (their files are back)."""
    if not track_ids:
        return 0
    conn = connect()
    conn.executemany("UPDATE tracks SET missing = 0 WHERE id = ?",
                     [(int(track_id),) for track_id in track_ids])
    conn.commit()
    return len(track_ids)


# --- history ---------------------------------------------------------------

def set_duration(track_id: int, seconds: float) -> None:
    """Store the length we actually played, in seconds.

    The scan writes mutagen's header estimate, which is short (or long) for VBR
    files without a Xing header, so the UI's progress bar hits 100% while the
    song is still playing. A full decode knows the true length; the scanner only
    rewrites `duration` for files whose size or mtime changed, so this sticks.
    """
    seconds = float(seconds)
    if seconds <= 0:
        return
    conn = connect()
    conn.execute("UPDATE tracks SET duration = ? WHERE id = ?",
                 (round(seconds, 1), int(track_id)))
    conn.commit()


def record_play(track_id: int | None) -> None:
    if track_id is None:
        return
    conn = connect()
    conn.execute("INSERT INTO history(track_id) VALUES(?)", (track_id,))
    conn.commit()


def recent_track_ids(window: int = 50) -> list[int]:
    """Ids of the last ``window`` plays, newest first.

    Ordered by the autoincrement ``id`` (true insertion order) rather than
    ``played_at``, whose one-second resolution ties on fast queues. Repeats are
    kept: the queue builder just needs the SET of songs it must not play again.
    """
    window = int(window)
    if window <= 0:
        return []
    rows = connect().execute(
        "SELECT track_id FROM history WHERE track_id IS NOT NULL "
        "ORDER BY id DESC LIMIT ?", (window,),
    ).fetchall()
    return [int(r["track_id"]) for r in rows]


def recent_played_artists(window: int = 50) -> list[str]:
    """Raw artist tags of the last ``window`` plays, OLDEST first.

    The artist-spacing rule needs positions, not just a set: "this artist last
    played 3 songs ago" is what decides when it may come back, so insertion
    order is preserved (``id``, like ``recent_track_ids``). Normalization to
    identity keys happens in ``library.recent_played_artist_keys``.
    """
    window = int(window)
    if window <= 0:
        return []
    rows = connect().execute(
        "SELECT t.artist AS artist FROM history h "
        "LEFT JOIN tracks t ON t.id = h.track_id "
        "WHERE h.track_id IS NOT NULL ORDER BY h.id DESC LIMIT ?", (window,),
    ).fetchall()
    return [str(r["artist"] or "") for r in reversed(rows)]


def recent_history(limit: int = 50) -> list[dict[str, Any]]:
    """The last ``limit`` plays for the History panel.

    Clamped: this comes straight from a query string, and SQLite reads
    ``LIMIT -1`` as *no limit* — so ``?limit=-1`` used to return the whole play
    history, and ``?limit=99999999`` the same.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(limit, 500))
    # ORDER BY h.id, not played_at: played_at has one-second resolution, so rows
    # written in the same second (a DJ break plus its track, a burst of skips)
    # came back in arbitrary order and LIMIT could cut the wrong one.
    rows = connect().execute(
        "SELECT h.played_at, t.id, t.title, t.artist, t.album "
        "FROM history h LEFT JOIN tracks t ON t.id = h.track_id "
        "ORDER BY h.id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return rows_to_dicts(rows)
