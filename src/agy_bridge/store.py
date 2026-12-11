"""Persistent checkpoint store (SQLite).

A *checkpoint* is the state of a native agy conversation right after one assistant reply.
It is addressed by the hash chain of the visible dialogue (see convo.chain_keys) and
records which ACP session holds it and the agent `messageId` needed to fork from it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass


@dataclass
class Checkpoint:
    key: str  # canonical key
    session_id: str
    message_id: str | None
    parent: str | None
    depth: int
    ctx: list[str]  # system-context paragraphs in effect at this point
    reply: str  # normalized assistant reply text (for fuzzy re-matching)
    model: str
    tail: str | None = None  # hash of the last few visible messages (front-trim tolerant)


SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
  key TEXT PRIMARY KEY, session_id TEXT NOT NULL, message_id TEXT, parent TEXT,
  depth INTEGER NOT NULL, ctx TEXT NOT NULL, reply TEXT NOT NULL, model TEXT NOT NULL,
  created REAL NOT NULL, used REAL NOT NULL, tail TEXT);
CREATE INDEX IF NOT EXISTS cp_parent ON checkpoints(parent);
CREATE INDEX IF NOT EXISTS cp_tail ON checkpoints(tail);
CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, tip TEXT, model TEXT, created REAL NOT NULL, used REAL NOT NULL,
  parent TEXT, fork_depth INTEGER);
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(checkpoints)")]
        if cols and "tail" not in cols:
            self.db.execute("ALTER TABLE checkpoints ADD COLUMN tail TEXT")
        scols = [r[1] for r in self.db.execute("PRAGMA table_info(sessions)")]
        if scols and "parent" not in scols:
            self.db.execute("ALTER TABLE sessions ADD COLUMN parent TEXT")
            self.db.execute("ALTER TABLE sessions ADD COLUMN fork_depth INTEGER")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _row(self, r) -> Checkpoint | None:
        if not r:
            return None
        return Checkpoint(r[0], r[1], r[2], r[3], r[4], json.loads(r[5]), r[6], r[7])

    _COLS = "key, session_id, message_id, parent, depth, ctx, reply, model"

    def get(self, key: str) -> Checkpoint | None:
        with self.lock:
            r = self.db.execute(f"SELECT {self._COLS} FROM checkpoints WHERE key=?", (key,)).fetchone()
            if not r:
                a = self.db.execute("SELECT key FROM aliases WHERE alias=?", (key,)).fetchone()
                if a:
                    r = self.db.execute(
                        f"SELECT {self._COLS} FROM checkpoints WHERE key=?", (a[0],)
                    ).fetchone()
            return self._row(r)

    def children(self, parent: str) -> list[Checkpoint]:
        with self.lock:
            rows = self.db.execute(
                f"SELECT {self._COLS} FROM checkpoints WHERE parent=? ORDER BY used DESC LIMIT 50",
                (parent,),
            ).fetchall()
        return [cp for cp in (self._row(r) for r in rows) if cp is not None]

    def put(self, cp: Checkpoint) -> None:
        now = time.time()
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (cp.key, cp.session_id, cp.message_id, cp.parent, cp.depth,
                 json.dumps(cp.ctx), cp.reply, cp.model, now, now, cp.tail),
            )  # fmt: skip

    def by_tail(self, tail: str) -> Checkpoint | None:
        with self.lock:
            r = self.db.execute(
                f"SELECT {self._COLS} FROM checkpoints WHERE tail=? ORDER BY used DESC LIMIT 1",
                (tail,),
            ).fetchone()
        return self._row(r)

    def alias(self, alias: str, key: str) -> None:
        if alias == key:
            return
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO aliases VALUES (?,?)", (alias, key))

    def touch(self, key: str) -> None:
        with self.lock:
            self.db.execute("UPDATE checkpoints SET used=? WHERE key=?", (time.time(), key))

    # sessions -------------------------------------------------------------
    def session_tip(self, session_id: str) -> str | None:
        with self.lock:
            r = self.db.execute("SELECT tip FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return r[0] if r else None

    def session_model(self, session_id: str) -> str | None:
        with self.lock:
            r = self.db.execute("SELECT model FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return r[0] if r else None

    def set_session(self, session_id: str, tip: str | None, model: str | None = None) -> None:
        now = time.time()
        with self.lock:
            self.db.execute(
                "INSERT INTO sessions(session_id, tip, model, created, used) VALUES (?,?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET tip=excluded.tip, "
                "model=COALESCE(excluded.model, sessions.model), used=excluded.used",
                (session_id, tip, model, now, now),
            )

    def all_sessions(self) -> list[tuple[str, float]]:
        with self.lock:
            return self.db.execute("SELECT session_id, used FROM sessions").fetchall()

    def set_fork(self, session_id: str, parent: str, fork_depth: int) -> None:
        with self.lock:
            self.db.execute(
                "UPDATE sessions SET parent=?, fork_depth=? WHERE session_id=?",
                (parent, fork_depth, session_id),
            )

    def forget_sessions(self, ids: list[str]) -> None:
        for sid in ids:
            self.remove_session(sid)

    def remove_session(self, sid: str) -> None:
        """Forget a deleted agy conversation without losing checkpoints its forks still hold.

        A fork contains its parent's history up to the fork point, with the same agent
        message ids, so checkpoints at or above that point are handed to the most recently
        used fork instead of being dropped.
        """
        with self.lock:
            db = self.db
            me = db.execute("SELECT parent, fork_depth FROM sessions WHERE session_id=?", (sid,)).fetchone()
            kids = db.execute(
                "SELECT session_id, fork_depth FROM sessions WHERE parent=? ORDER BY used DESC", (sid,)
            ).fetchall()
            for key, depth in db.execute(
                "SELECT key, depth FROM checkpoints WHERE session_id=?", (sid,)
            ).fetchall():
                heir = next((k for k, fd in kids if fd is not None and fd >= depth), None)
                if heir:
                    db.execute("UPDATE checkpoints SET session_id=? WHERE key=?", (heir, key))
                else:
                    db.execute("DELETE FROM checkpoints WHERE key=?", (key,))
            if me:
                for kid, fd in kids:
                    new_fd = fd if me[1] is None or fd is None else min(fd, me[1])
                    db.execute(
                        "UPDATE sessions SET parent=?, fork_depth=? WHERE session_id=?",
                        (me[0], new_fd if me[0] else None, kid),
                    )
            db.execute("DELETE FROM sessions WHERE session_id=?", (sid,))
            db.execute("DELETE FROM aliases WHERE key NOT IN (SELECT key FROM checkpoints)")

    def prune_candidates(self, now: float, swipe_ttl: float | None, idle_ttl: float | None) -> list[str]:
        """Sessions safe to delete.

        - idle: not used for idle_ttl seconds;
        - abandoned swipe branch: not used for swipe_ttl seconds, its latest reply has a
          sibling (another reply to the same message) used more recently, and nothing was
          forked from that reply.
        """
        out: list[str] = []
        with self.lock:
            db = self.db
            for sid, tip, used in db.execute("SELECT session_id, tip, used FROM sessions").fetchall():
                if idle_ttl and used < now - idle_ttl:
                    out.append(sid)
                    continue
                if not swipe_ttl or used >= now - swipe_ttl or not tip:
                    continue
                t = db.execute("SELECT parent, depth, used FROM checkpoints WHERE key=?", (tip,)).fetchone()
                if not t:
                    continue
                newer_sibling = db.execute(
                    "SELECT 1 FROM checkpoints WHERE parent=? AND key<>? AND used>? LIMIT 1",
                    (t[0], tip, t[2]),
                ).fetchone()
                forked_below = db.execute(
                    "SELECT 1 FROM sessions WHERE parent=? AND fork_depth>=? LIMIT 1", (sid, t[1])
                ).fetchone()
                if newer_sibling and not forked_below:
                    out.append(sid)
        return out

    def stats(self) -> dict:
        with self.lock:
            return {
                "checkpoints": self.db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0],
                "sessions": self.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
            }
