"""Connections are thread-local, but shutting down must reach all of them.

Regression for the leak that broke five API tests once Starlette's TestClient
started serving requests on a worker thread: ``close()`` only ever closed the
calling thread's connection, so a request thread kept using the *previous*
database file after the fixtures moved to a new one.
"""

from __future__ import annotations

import queue
import threading

from app import config, db


def _worker(script, out, back):
    """Run ``script`` on a worker thread, keeping its thread-local conn alive."""
    try:
        out.put(("ready", script(db)))
        back.get(timeout=10)
        out.put(("second", script(db)))
    except Exception as exc:  # noqa: BLE001 - reported to the assertion below
        out.put(("error", repr(exc)))


def test_close_all_closes_a_connection_opened_on_another_thread(tmp_path,
                                                                monkeypatch):
    first = tmp_path / "first.sqlite3"
    monkeypatch.setattr(config, "DB_PATH", first)
    db.close_all()
    db.init_db()

    out: queue.Queue = queue.Queue()
    back: queue.Queue = queue.Queue()

    def script(mod):
        conn = mod.connect()
        conn.execute(
            "INSERT INTO tracks(path,title,artist,album,genre,year,duration,"
            "mtime,size,missing,excluded,meta_source) "
            "VALUES('/m/x.mp3','X','A','Al','Rock','1999',1.0,1,1,0,0,'tags')"
        )
        conn.commit()
        return str(mod.connect().execute("PRAGMA database_list").fetchone()["file"])

    worker = threading.Thread(target=_worker, args=(script, out, back), daemon=True)
    worker.start()
    assert out.get(timeout=10)[0] == "ready"

    # What the test fixtures do between two tests: a brand-new database file.
    second = tmp_path / "second.sqlite3"
    db.close_all()
    monkeypatch.setattr(config, "DB_PATH", second)
    db.init_db()

    back.put(None)
    kind, value = out.get(timeout=10)
    worker.join(timeout=10)

    assert kind == "second", value
    # The worker's cached connection was closed underneath it, so connect()
    # handed out a fresh one — pointed at the database that is current NOW.
    assert value == str(second), value
    # And the row it wrote after the swap landed in the new file, not the old.
    rows = db.connect().execute(
        "SELECT COUNT(*) AS n FROM tracks WHERE path = '/m/x.mp3'"
    ).fetchone()
    assert rows["n"] == 1
    assert first.exists() and second.exists()


def test_close_all_leaves_the_database_usable_in_the_calling_thread(tmp_path,
                                                                    monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "one.sqlite3")
    db.close_all()
    db.init_db()
    db.connect().execute("SELECT 1")
    db.close_all()
    # connect() after a close_all must not return the dead connection.
    conn = db.connect()
    assert conn.execute("SELECT 1 AS one").fetchone()["one"] == 1
