"""SQLite store: runs, events, approvals, artefacts and the append-only, hash-chained decision log."""
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

WORKSPACE = Path(os.environ.get("LANGEVIN_WORKSPACE") or Path(__file__).resolve().parents[2] / "workspace")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, prompt TEXT, status TEXT, created REAL, plan TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts REAL, type TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, name TEXT, created REAL);
CREATE TABLE IF NOT EXISTS approvals(id TEXT PRIMARY KEY, run_id TEXT, kind TEXT, title TEXT, payload TEXT,
  status TEXT, decision TEXT, comment TEXT, created REAL, resolved REAL);
CREATE TABLE IF NOT EXISTS artifacts(sha256 TEXT, run_id TEXT, kind TEXT, name TEXT, path TEXT, size INTEGER,
  created REAL, PRIMARY KEY(run_id, name));
CREATE TABLE IF NOT EXISTS log(seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts REAL, actor TEXT,
  action TEXT, data TEXT, prev_hash TEXT, hash TEXT);
CREATE TRIGGER IF NOT EXISTS log_no_update BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, 'log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS log_no_delete BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, 'log is append-only'); END;
"""


def _hash(prev, run_id, ts, actor, action, body):
    return hashlib.sha256(f"{prev}|{run_id}|{ts!r}|{actor}|{action}|{body}".encode()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        have = {r[1] for r in self.db.execute("PRAGMA table_info(runs)")}
        for col in ("study_id", "note"):  # columns added after the first release
            if col not in have:
                self.db.execute(f"ALTER TABLE runs ADD COLUMN {col} TEXT")
        self.lock = threading.Lock()

    def q(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def x(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args)

    def emit(self, run_id, type_, **data):
        return self.x("INSERT INTO events(run_id, ts, type, data) VALUES(?,?,?,?)",
                      run_id, time.time(), type_, json.dumps(data, default=str)).lastrowid

    def events_after(self, run_id, after):
        return self.q("SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id", run_id, after)

    def log(self, run_id, actor, action, **data):
        body = json.dumps(data, sort_keys=True, default=str)
        with self.lock:
            row = self.db.execute("SELECT hash FROM log ORDER BY seq DESC LIMIT 1").fetchone()
            prev = row[0] if row else "0" * 64
            ts = time.time()
            self.db.execute("INSERT INTO log(run_id, ts, actor, action, data, prev_hash, hash) VALUES(?,?,?,?,?,?,?)",
                            (run_id, ts, actor, action, body, prev, _hash(prev, run_id, ts, actor, action, body)))

    def verify_log(self):
        prev, n = "0" * 64, 0
        for r in self.q("SELECT * FROM log ORDER BY seq"):
            n += 1
            if r["prev_hash"] != prev or r["hash"] != _hash(prev, r["run_id"], r["ts"], r["actor"], r["action"], r["data"]):
                return {"ok": False, "entries": n, "broken_at": r["seq"]}
            prev = r["hash"]
        return {"ok": True, "entries": n, "head": prev}

    def add_artifact(self, run_id, path: Path, kind):
        sha = sha256_file(path)
        self.x("INSERT OR REPLACE INTO artifacts VALUES(?,?,?,?,?,?,?)",
               sha, run_id, kind, path.name, str(path), path.stat().st_size, time.time())
        return sha


STORE = Store(WORKSPACE / "langevin.sqlite")
