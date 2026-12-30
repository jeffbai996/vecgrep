"""Contextual retrieval: a sentence or two situating each chunk in its document.

An LLM writes the context once per chunk; indexing then embeds and BM25-indexes
`context + chunk` through the chunk's `search_text`, while the stored and
displayed `text` stays the chunk itself. Contexts are produced off the index
path by `context_worker` and cached here by (corpus, source, chunk text,
prompt version), so a reindex reuses them and an LLM never runs inside a
search or an index call. A chunk without a context yet is indexed plain and
queued; the worker reindexes its source once every queued chunk of it is done.

Opt-in per corpus with VECGREP_CONTEXT_CORPORA (comma-separated names).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .redact import redact_context

PROMPT_VERSION = "ctx-v1"
# How much of the document the prompt shows around a chunk. Day-long chat
# transcripts run to hundreds of thousands of characters, so the whole
# document cannot ride along; the window before carries the thread the chunk
# belongs to, the window after the immediate follow-up.
WINDOW_BEFORE = int(os.environ.get("VECGREP_CONTEXT_WINDOW_BEFORE", "4000"))
WINDOW_AFTER = int(os.environ.get("VECGREP_CONTEXT_WINDOW_AFTER", "1000"))
MAX_CONTEXT_CHARS = 600


def enabled_corpora() -> set[str]:
    return {name.strip() for name in os.environ.get("VECGREP_CONTEXT_CORPORA", "").split(",")
            if name.strip()}


def context_key(corpus: str, source_id: str, chunk_text: str) -> str:
    digest = hashlib.sha256()
    for part in (PROMPT_VERSION, corpus, source_id, chunk_text):
        digest.update(part.encode("utf-8", "replace"))
        digest.update(b"\x00")
    return digest.hexdigest()


def job_payload(doc, chunk) -> dict:
    """What the worker needs to write one chunk's context, with no store access."""
    text = doc.text or ""
    start, end = max(0, int(chunk.start)), max(0, int(chunk.end))
    title = str((doc.metadata or {}).get("title") or Path(str(doc.source_id)).name)
    return {
        "title": redact_context(title),
        "before": text[max(0, start - WINDOW_BEFORE):start],
        "chunk": chunk.text,
        "after": text[end:end + WINDOW_AFTER],
        "start": start,
        "end": end,
    }


def with_context(context: str, chunk) -> str:
    return f"{context}\n\n{chunk.search_text or chunk.text}"


class ContextStore:
    """Generated contexts, and the queue of chunks still waiting for one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS contexts (
                    key TEXT PRIMARY KEY, context TEXT NOT NULL, model TEXT NOT NULL,
                    created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    key TEXT PRIMARY KEY, corpus TEXT NOT NULL, source TEXT NOT NULL,
                    chunker TEXT NOT NULL, payload TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'pending', lease REAL NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '',
                    created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, created);
                CREATE INDEX IF NOT EXISTS jobs_source ON jobs(corpus, source);
            """)
        # WAL lets the API, the worker's slots and readers share the queue without
        # one long write locking the rest out. It persists in the file, so a busy
        # database that refuses the switch now simply gets it on a later start.
        try:
            with self.connect() as db:
                db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass

    @classmethod
    def default(cls) -> ContextStore:
        from ..config import get_settings
        return cls(get_settings().home / "context" / "contexts.db")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA wal_autocheckpoint=4000")
        db.execute("PRAGMA journal_size_limit=67108864")
        try:
            with db:
                yield db
        finally:
            db.close()

    def get_many(self, keys: Sequence[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        with self.connect() as db:
            for i in range(0, len(keys), 500):
                batch = list(keys[i:i + 500])
                marks = ",".join("?" * len(batch))
                for row in db.execute(f"SELECT key, context FROM contexts WHERE key IN ({marks})", batch):
                    found[row["key"]] = redact_context(row["context"])
        return found

    def enqueue(self, rows: Sequence[tuple[str, str, str, str, dict]]) -> int:
        """Queue (key, corpus, source, chunker, payload) rows; known keys are kept."""
        now = time.time()
        with self.connect() as db:
            before = db.total_changes
            db.executemany(
                "INSERT OR IGNORE INTO jobs(key, corpus, source, chunker, payload, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(k, c, s, ch, json.dumps(p), now) for k, c, s, ch, p in rows])
            return db.total_changes - before

    def claim(self, limit: int, lease_s: float = 900.0, max_attempts: int = 3) -> list[sqlite3.Row]:
        """Pending jobs, oldest source first, leased so a crashed worker's return."""
        now = time.time()
        # Retire poison-pill jobs whose previous leases exhausted max_attempts
        # before claiming fresh work.
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state = 'failed', lease = 0, "
                "error = CASE WHEN error = '' THEN 'lease attempts exhausted' ELSE error END "
                "WHERE state = 'pending' AND lease < ? AND attempts >= ?",
                (now, max_attempts),
            )
            return db.execute(
                "UPDATE jobs SET lease = ?, attempts = attempts + 1 WHERE key IN ("
                "SELECT key FROM jobs WHERE state = 'pending' AND lease < ? "
                "ORDER BY created, source LIMIT ?) "
                "RETURNING key, corpus, source, chunker, payload",
                (now + lease_s, now, limit)).fetchall()

    def claim_group(
        self, limit: int, lease_s: float = 900.0, max_attempts: int = 3
    ) -> list[sqlite3.Row]:
        """Up to `limit` pending jobs of the oldest waiting source, in chunk order,
        so one request can write contexts for neighbouring chunks together."""
        now = time.time()
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state = 'failed', lease = 0, "
                "error = CASE WHEN error = '' THEN 'lease attempts exhausted' ELSE error END "
                "WHERE state = 'pending' AND lease < ? AND attempts >= ?",
                (now, max_attempts),
            )
            rows = db.execute(
                "UPDATE jobs SET lease = ?, attempts = attempts + 1 WHERE key IN ("
                "SELECT key FROM jobs WHERE state = 'pending' AND lease < ? "
                "AND (corpus, source) = ("
                "SELECT corpus, source FROM jobs WHERE state = 'pending' AND lease < ? "
                "ORDER BY created, source LIMIT 1) "
                "ORDER BY rowid LIMIT ?) "
                "RETURNING rowid AS seq, key, corpus, source, chunker, payload",
                (now + lease_s, now, now, limit)).fetchall()
        return sorted(rows, key=lambda r: r["seq"])

    def release(self, key: str) -> None:
        """Hand a job back unharmed, for a busy or unreachable endpoint."""
        with self.connect() as db:
            db.execute("UPDATE jobs SET lease = 0, attempts = MAX(attempts - 1, 0) WHERE key = ?", (key,))

    def release_many(self, keys: Sequence[str]) -> None:
        """Hand a group of jobs back in one transaction."""
        if not keys:
            return
        with self.connect() as db:
            db.executemany(
                "UPDATE jobs SET lease = 0, attempts = MAX(attempts - 1, 0) WHERE key = ?",
                [(k,) for k in keys],
            )

    def finish(self, key: str, context: str, model: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO contexts(key, context, model, created) VALUES (?, ?, ?, ?)",
                       (key, redact_context(context)[:MAX_CONTEXT_CHARS], model, time.time()))
            db.execute("UPDATE jobs SET state = 'done', error = '' WHERE key = ?", (key,))

    def finish_many(self, items: Sequence[tuple[str, str, str]]) -> None:
        """Write a batch of contexts and mark their jobs done in one transaction."""
        if not items:
            return
        now = time.time()
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO contexts(key, context, model, created) VALUES (?, ?, ?, ?)",
                [(k, redact_context(ctx)[:MAX_CONTEXT_CHARS], model, now) for k, ctx, model in items],
            )
            db.executemany(
                "UPDATE jobs SET state = 'done', error = '' WHERE key = ?",
                [(k,) for k, _, _ in items],
            )

    def fail(self, key: str, error: str, max_attempts: int = 3) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET lease = 0, error = ?, "
                "state = CASE WHEN attempts >= ? THEN 'failed' ELSE 'pending' END WHERE key = ?",
                (error[:500], max_attempts, key))

    def ready_sources(self) -> list[sqlite3.Row]:
        """Sources whose queued chunks all have a context, ready for one reindex."""
        with self.connect() as db:
            return db.execute(
                "SELECT corpus, source, MIN(chunker) AS chunker FROM jobs GROUP BY corpus, source "
                "HAVING SUM(state = 'pending') = 0 AND SUM(state = 'done') > 0").fetchall()

    def ready_done_keys(self) -> list[tuple[str, str, str, list[str]]]:
        """Snapshot (corpus, source, chunker, done_keys) for every ready source."""
        with self.connect() as db:
            ready = db.execute(
                "SELECT corpus, source, MIN(chunker) AS chunker FROM jobs GROUP BY corpus, source "
                "HAVING SUM(state = 'pending') = 0 AND SUM(state = 'done') > 0").fetchall()
            out: list[tuple[str, str, str, list[str]]] = []
            for row in ready:
                keys = [
                    r["key"]
                    for r in db.execute(
                        "SELECT key FROM jobs WHERE corpus = ? AND source = ? AND state = 'done'",
                        (row["corpus"], row["source"]),
                    ).fetchall()
                ]
                if keys:
                    out.append((row["corpus"], row["source"], row["chunker"], keys))
            return out

    def forget_keys(self, keys: Sequence[str]) -> None:
        """Drop only the exact snapshotted finished job keys."""
        if not keys:
            return
        with self.connect() as db:
            db.executemany(
                "DELETE FROM jobs WHERE key = ? AND state = 'done'",
                [(k,) for k in keys],
            )

    def forget_source(self, corpus: str, source: str) -> None:
        """Drop a reindexed source's finished jobs; failures stay for inspection."""
        with self.connect() as db:
            db.execute("DELETE FROM jobs WHERE corpus = ? AND source = ? AND state = 'done'",
                       (corpus, source))

    def forget_sources(self, corpus: str, sources: Sequence[str]) -> None:
        """Drop finished jobs for a batch of reindexed sources in one transaction."""
        if not sources:
            return
        with self.connect() as db:
            db.executemany(
                "DELETE FROM jobs WHERE corpus = ? AND source = ? AND state = 'done'",
                [(corpus, s) for s in sources],
            )

    def drop_source(self, corpus: str, source: str) -> None:
        """Drop every job of a source that no longer exists."""
        with self.connect() as db:
            db.execute("DELETE FROM jobs WHERE corpus = ? AND source = ?", (corpus, source))

    def drop_sources(self, corpus: str, sources: Sequence[str]) -> None:
        """Drop every job for a batch of missing/refused sources in one transaction."""
        if not sources:
            return
        with self.connect() as db:
            db.executemany(
                "DELETE FROM jobs WHERE corpus = ? AND source = ?",
                [(corpus, s) for s in sources],
            )

    def counts(self) -> dict[str, int]:
        with self.connect() as db:
            out = {r["state"]: r["n"] for r in db.execute(
                "SELECT state, COUNT(*) AS n FROM jobs GROUP BY state")}
            out["contexts"] = db.execute("SELECT COUNT(*) FROM contexts").fetchone()[0]
        return out


def apply(store: ContextStore, corpus: str, chunker: str, doc, chunks: list,
          *, enqueue: bool = True) -> int:
    """Put stored contexts into `chunks[i].search_text`; queue the chunks without one.

    Returns how many chunks got a context. Never calls a model. The embed-cache
    prewarm passes enqueue=False: only the index itself queues work.
    """
    keys = [context_key(corpus, doc.source_id, c.text) for c in chunks]
    found = store.get_many(keys)
    missing = []
    for key, chunk in zip(keys, chunks):
        context = found.get(key)
        if context:
            chunk.search_text = with_context(context, chunk)
        else:
            missing.append((key, corpus, doc.source_id, chunker, job_payload(doc, chunk)))
    if missing and enqueue:
        store.enqueue(missing)
    return len(chunks) - len(missing)
