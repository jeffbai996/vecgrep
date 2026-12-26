"""BM25 keyword index, per corpus.

Persisted as a pickle next to the Qdrant store. Lives in lockstep with the
vector index — same chunk IDs, same lifecycle (create/upsert/delete-by-source).
Lowercased word-token split, no stemming. Predictable across languages
without dragging in nltk.
"""
from __future__ import annotations

import contextlib
import math
import os
import pickle
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from rank_bm25 import BM25Okapi

# Match runs of letters/digits, treating underscore and CamelCase as
# token boundaries so identifiers like `sharpe_ratio` and `getUserName`
# are searchable as their constituent words. Pure prose is unaffected.
# Latin words, digit runs, and CJK runs. CJK (Han, kana, hangul) has no word
# spaces; each run is broken into character bigrams below (unigram for a lone
# character) so an exact phrase can match lexically. Before 2026-08-17 the
# pattern was `[A-Za-z]+|\d+` and every CJK character was silently dropped.
_CJK = "\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af"
_TOKEN = re.compile(rf"[A-Za-z]+|\d+|[{_CJK}]+", re.UNICODE)
_CJK_RUN = re.compile(rf"^[{_CJK}]+$")
_CAMEL_SPLIT = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Minimum query-term coverage required for a doc to be a BM25 candidate.
# Without this, a 2-token query like "glucose monitoring" against a repo
# corpus where only "monitoring" appears (e.g. an architecture diagram in
# some unrelated README) returns that README at top rank — its single-term
# IDF score survives the BM25 sort, gets fused via RRF with the BM25
# weight, and outranks genuine vector hits. We require that short queries
# match every token, longer queries match at least half. Override per-call
# via env var; the safety hatch fully disables the filter.
BM25_SHORT_QUERY_THRESHOLD = 3
BM25_SHORT_QUERY_COVERAGE = 1.0
BM25_LONG_QUERY_COVERAGE = 0.5

# Coverage mode controls how partial-coverage docs are handled.
#  - "penalty" (default): keep partial-coverage docs but multiply their BM25
#    score by (K/N) ** PENALTY_EXPONENT, where K is the number of distinct
#    query tokens the doc matches and N is the total. Zero-overlap docs are
#    still excluded — no point keeping pure noise.
#  - "filter": hard rejection below the threshold. Higher precision, but loses
#    legitimate signal when a topic is split across chunks (e.g. "glucose"
#    appears in one chunk, "monitoring" in the neighbour, neither alone) — and
#    can drop *every* hit on a multi-token query when no single chunk clears
#    the coverage bar, silently zeroing the BM25 half of a hybrid search.
# Default is penalty: a dogfood A/B on real corpora showed filter returning
# zero hits on reasonable multi-token queries, while penalty recovered the
# relevant chunks and (via the exponent below) correctly demoted them beneath
# full-coverage hits. Override per-call via env var; the safety hatch fully
# disables coverage handling entirely.
#
# The exponent defaults to 2.0: linear (exp=1) is too gentle — a
# single-token match at 0.5 coverage only loses half its score, which often
# isn't enough to demote a high-IDF partial match below a genuine
# full-coverage hit. Quadratic gives 0.25 at 0.5 coverage, which empirically
# is firm enough to flip the order on the cases that motivated this fix.
BM25_COVERAGE_MODE_DEFAULT = "penalty"
BM25_COVERAGE_PENALTY_EXPONENT = 2.0


# ASCII fast path for tokenize(). Over ASCII the token rules reduce to four
# character classes: lowercase, uppercase, digit, separator. One translate()
# into that alphabet exposes every place the general loop cuts INSIDE an
# alphanumeric run as a two- or three-character pattern:
#   "aA"  lower->upper hump        getUser   -> get|User
#   "AAa" acronym before a word    HTTPServer -> HTTP|Server
#   "a0" "A0" "0a" "0A"  letter/digit edges   md5 -> md|5
# Cutting there, folding A-Z to a-z and every separator to a space, and
# splitting on whitespace yields the exact same tokens as the general loop.
# bytes.translate uses a direct table lookup for each byte, even on short
# inputs where constructing a Unicode translation table is relatively costly.
_ASCII_CLASSES = bytes(
    ord("a") if "a" <= chr(i) <= "z"
    else ord("A") if "A" <= chr(i) <= "Z"
    else ord("0") if "0" <= chr(i) <= "9"
    else ord(" ")
    for i in range(256)
)
_ASCII_FOLD = bytes(
    ord(chr(i).lower()) if chr(i).isascii() and chr(i).isalnum() else ord(" ")
    for i in range(256)
)
# Every pattern cuts after its first character. Keyed by whether the text has
# capitals and digits, so prose lacking either skips finds that cannot match.
_ASCII_CUT_PATTERNS = {
    (True, True): ("aA", "AAa", "a0", "A0", "0a", "0A"),
    (True, False): ("aA", "AAa"),
    (False, True): ("a0", "0a"),
    (False, False): (),
}
# The only non-ASCII characters `_TOKEN` can put in a token are CJK and
# Unicode decimal digits; `[^\D0-9]` is `\d` minus ASCII 0-9. Any other
# non-ASCII character (accents, curly quotes, dashes, emoji) is a separator,
# matching the "?" that encode("ascii", "replace") swaps in.
_CJK_CHAR = re.compile(rf"[{_CJK}]")
_NON_ASCII_DIGIT = re.compile(r"[^\D0-9]")
_CJK_RUNS = re.compile(rf"([{_CJK}]+)")
# Stand-in for a CJK run during the ASCII pass; the fold keeps it as a token.
_CJK_MARK = "\x01"
_CJK_MARK_FOLD = bytes(
    i if i == ord(_CJK_MARK) else value for i, value in enumerate(_ASCII_FOLD)
)
# Below this length the general loop is cheaper than the fast path's setup.
_CJK_FAST_MIN_CHARS = 96


def tokenize(text: str) -> list[str]:
    if not text.isascii():
        if _CJK_CHAR.search(text):
            return _tokenize_cjk(text)
        if _NON_ASCII_DIGIT.search(text):
            return _tokenize_general(text)
    return _tokenize_ascii(text)


def _ascii_cuts(layout: bytes) -> tuple[int, ...]:
    classes = layout.decode("ascii")
    cuts: list[int] = []
    for pattern in _ASCII_CUT_PATTERNS["A" in classes, "0" in classes]:
        at = classes.find(pattern)
        while at != -1:
            cuts.append(at + 1)
            at = classes.find(pattern, at + 1)
    if cuts:
        cuts.sort()
        return (0, *cuts, len(classes))
    return ()


# Repeated identifier layouts (including changing numbers) have identical
# boundaries. Retain only character classes and offsets, never input or tokens.
_cached_ascii_cuts = lru_cache(maxsize=256)(_ascii_cuts)


def _tokenize_ascii(text: str, fold: bytes = _ASCII_FOLD) -> list[str]:
    raw = text.encode("ascii", "replace")
    classes = raw.translate(_ASCII_CLASSES)
    cuts = _cached_ascii_cuts(classes) if len(classes) <= 1024 else _ascii_cuts(classes)
    folded = raw.translate(fold).decode("ascii")
    if cuts:
        folded = " ".join([folded[i:j] for i, j in pairwise(cuts)])
    return folded.split()


def _tokenize_cjk(text: str) -> list[str]:
    """Text holding CJK: one ASCII pass over everything between the CJK runs.

    A CJK run never shares a token with its neighbours, so each one is swapped
    for a stand-in separator that survives the ASCII pass as a token, then
    replaced by the run's bigrams.
    """
    if len(text) < _CJK_FAST_MIN_CHARS:
        return _tokenize_general(text)
    # split() with one capture group alternates plain text and CJK runs. A
    # literal stand-in in the text is an ordinary separator, so blank it first.
    parts = _CJK_RUNS.split(text.replace(_CJK_MARK, " "))
    plain = f" {_CJK_MARK} ".join(parts[::2])
    if not plain.isascii() and _NON_ASCII_DIGIT.search(plain):
        return _tokenize_general(text)
    tokens = _tokenize_ascii(plain, _CJK_MARK_FOLD)
    out: list[str] = []
    start = 0
    for run in parts[1::2]:
        at = tokens.index(_CJK_MARK, start)
        out += tokens[start:at]
        start = at + 1
        if len(run) == 1:
            out.append(run)
        else:
            out += [run[i:i + 2] for i in range(len(run) - 1)]
    out += tokens[start:]
    return out


def _tokenize_general(text: str) -> list[str]:
    """Reference tokenizer; handles CJK bigrams and Unicode digit runs."""
    out: list[str] = []
    append = out.append
    extend = out.extend
    camel_split = _CAMEL_SPLIT.split
    for chunk in _TOKEN.findall(text):
        # The commonest run goes first. CJK and digit runs are uncased, so
        # islower() is False for them and they still reach their branches.
        if chunk.islower():
            append(chunk)
            continue
        if chunk[0] >= "\u3040" and not chunk[0].isdigit():
            if len(chunk) == 1:
                append(chunk)
            else:
                extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
            continue
        if chunk.isdigit():
            append(chunk)
            continue
        if chunk.isupper() or (len(chunk) > 1 and chunk[1:].islower()):
            append(chunk.lower())
            continue
        for piece in camel_split(chunk):
            if piece:
                append(piece.lower())
    return out


# English function words, dropped from the QUERY (never from the index).
# Each query token becomes an OR clause, so one of these matched tens of
# thousands of chunks and made FTS5 score them all: "ferry to bowen island"
# hit 64-79k rows on "to" and took 13.6 s on a cold sidecar (2026-10-10).
# Their IDF is near zero, so they decided cost, not ranking.
QUERY_STOPWORDS = frozenset(["a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "let", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"])


def query_tokens(query: str) -> list[str]:
    """Tokens a BM25 query searches for: tokenize() minus stopwords.

    A query of nothing but stopwords keeps them all, since an empty query
    would match nothing at all.
    """
    tokens = tokenize(query)
    content = [t for t in tokens if t not in QUERY_STOPWORDS]
    return content or tokens


def _required_coverage(n_query_tokens: int) -> int:
    """Number of distinct query tokens a doc must contain to be a candidate.

    Env vars are read at call time so tests can monkeypatch them.
    """
    if n_query_tokens <= 0:
        return 0
    short_frac = float(
        os.environ.get("VECGREP_BM25_SHORT_QUERY_COVERAGE", BM25_SHORT_QUERY_COVERAGE)
    )
    long_frac = float(
        os.environ.get("VECGREP_BM25_LONG_QUERY_COVERAGE", BM25_LONG_QUERY_COVERAGE)
    )
    frac = short_frac if n_query_tokens <= BM25_SHORT_QUERY_THRESHOLD else long_frac
    # ceil so 50% of 5 -> 3, not 2; one-token queries always require 1.
    needed = math.ceil(n_query_tokens * frac)
    return max(1, min(needed, n_query_tokens))


def coverage_config() -> tuple[str, float, bool]:
    """Return (mode, penalty_exponent, disabled) for BM25 coverage handling.

    Env vars are read at call time so tests can monkeypatch and the safety
    hatch can flip mid-process. The penalty exponent is parsed lazily only
    when penalty mode is active, matching `_coverage_factor()`.
    """
    disabled = os.environ.get("VECGREP_BM25_DISABLE_COVERAGE_FILTER") == "1"
    if disabled:
        return BM25_COVERAGE_MODE_DEFAULT, BM25_COVERAGE_PENALTY_EXPONENT, True
    mode = os.environ.get("VECGREP_BM25_COVERAGE_MODE", BM25_COVERAGE_MODE_DEFAULT).lower()
    if mode != "penalty":
        return mode, BM25_COVERAGE_PENALTY_EXPONENT, False
    exp = float(
        os.environ.get(
            "VECGREP_BM25_COVERAGE_PENALTY_EXPONENT",
            BM25_COVERAGE_PENALTY_EXPONENT,
        )
    )
    return mode, exp, False


def _coverage_factor(q_tokens: list[str], doc_tokens: list[str]) -> float | None:
    """Return the score multiplier this doc's coverage earns, or None to drop.

    Returns:
      None  -> doc is excluded entirely (zero overlap, or filter mode below
              threshold).
      1.0   -> no penalty (filter mode passing, or penalty mode at full
              coverage).
      0..1  -> penalty mode at partial coverage; multiply BM25 score by this.

    Env vars are read at call time so tests can monkeypatch and the safety
    hatch can flip mid-process.
    """
    # Safety hatch overrides everything — no coverage logic at all.
    if os.environ.get("VECGREP_BM25_DISABLE_COVERAGE_FILTER") == "1":
        return 1.0
    q_set = set(q_tokens)
    if not q_set:
        return 1.0
    doc_set = set(doc_tokens)
    matched = sum(1 for t in q_set if t in doc_set)
    # Zero overlap is dropped in every mode — keeping pure-noise docs adds
    # nothing and pollutes RRF fusion downstream.
    if matched == 0:
        return None
    n = len(q_set)
    mode = os.environ.get("VECGREP_BM25_COVERAGE_MODE", BM25_COVERAGE_MODE_DEFAULT).lower()
    if mode == "penalty":
        if matched == n:
            return 1.0
        exp = float(
            os.environ.get(
                "VECGREP_BM25_COVERAGE_PENALTY_EXPONENT",
                BM25_COVERAGE_PENALTY_EXPONENT,
            )
        )
        return (matched / n) ** exp
    # Default: filter mode. Below threshold -> drop; otherwise no penalty.
    needed = _required_coverage(n)
    if matched < needed:
        return None
    return 1.0


@dataclass
class _CorpusIndex:
    ids: list[str] = field(default_factory=list)
    docs: list[list[str]] = field(default_factory=list)
    payloads: list[dict] = field(default_factory=list)
    # source_id -> list of array indices, so delete-by-source is O(n) once.
    by_source: dict[str, list[int]] = field(default_factory=dict)


# Default ceiling on resident BM25 indexes, in bytes of on-disk sidecar.
#
# Counting CORPORA was the wrong unit. Sidecars in real use range from 27 kB
# (a small corpus) to 270 MB (a large chat archive), so a cap of "1 corpus" means anything from
# nothing to a quarter-gigabyte, and it forced a re-unpickle of the 270 MB
# index every time a caller touched a different corpus. A memory hook
# searches THREE corpora on every prompt submission, so that
# happened on every turn, all day.
#
# Measured 2026-08-26 on a live deployment: twelve searches against ONE corpus cost
# -3 MB; twelve searches ROTATING three corpora cost +957 MB, and the memory
# did not come back. A 270 MB object graph shreds the allocator's arenas, so
# repeatedly building and discarding one ratchets RSS even though the eviction
# logic itself is correct. The process grew 859 MB -> 2782 MB in 8.5 hours.
#
# Budgeting by bytes keeps every small corpus resident for free and lets one
# large one stay put, which is what removes the churn.
#
# NOTE ON UNITS: this budget counts ON-DISK sidecar bytes, and a loaded index
# costs roughly FOUR TIMES its pickle on the heap (measured: a 148 MB sidecar
# added ~588 MB resident). So 256 MB here is on the order of a gigabyte of
# process memory. Size it against the sidecars you actually have —
# `ls -l ~/.vecgrep/bm25` — and remember the multiplier.
#
# The budget must be at least as large as the biggest corpus in the rotation,
# or that corpus is evicted on every visit and the churn comes straight back.
# Override with VECGREP_BM25_CACHE_BYTES.
DEFAULT_CACHE_BYTES = 256 * 1024 * 1024


class BM25Store:
    def __init__(
        self,
        root: Path | None,
        max_cached_corpora: int | None = None,
        max_cached_bytes: int | None = None,
    ) -> None:
        # root=None -> ephemeral (in-memory only).
        self.root = root
        if max_cached_corpora is not None and max_cached_corpora < 1:
            raise ValueError("max_cached_corpora must be at least 1")
        # Persistent indexes can always be reloaded from disk, so retain only
        # what fits the budget. Ephemeral stores have no reload path and
        # therefore remain intentionally unbounded.
        self.max_cached_corpora = None if root is None else max_cached_corpora
        self.max_cached_bytes = None if root is None else (
            DEFAULT_CACHE_BYTES if max_cached_bytes is None else max_cached_bytes
        )
        # On-disk size of each resident sidecar, the proxy for what it costs in
        # memory. Measured 1:1 in practice: a 270 MB pickle loads to ~274 MB.
        self._cached_bytes: dict[str, int] = {}
        self._cache: OrderedDict[str, _CorpusIndex] = OrderedDict()
        self._bm25_instances: OrderedDict[str, BM25Okapi] = OrderedDict()
        # A separate repair process can atomically replace a pickle while the
        # API worker is alive.  Remember the on-disk version so a worker that
        # previously cached an empty index notices the replacement without a
        # service restart.
        self._disk_versions: dict[str, tuple[int, int] | None] = {}
        # Corpora inside a bulk() block: _persist is deferred until the block
        # exits, and a `.dirty` marker sits beside the pickle for the duration
        # (see bulk()).
        self._bulk: set[str] = set()
        self._lock = threading.RLock()
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)

    def _path(self, corpus: str) -> Path | None:
        if self.root is None:
            return None
        return self.root / f"{corpus}.pkl"

    def _disk_version(self, corpus: str) -> tuple[int, int] | None:
        p = self._path(corpus)
        if p is None:
            return None
        try:
            stat = p.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _load(self, corpus: str) -> _CorpusIndex:
        with self._lock:
            if corpus in self._cache:
                if self._disk_versions.get(corpus) == self._disk_version(corpus):
                    self._cache.move_to_end(corpus)
                    if corpus in self._bm25_instances:
                        self._bm25_instances.move_to_end(corpus)
                    return self._cache[corpus]
                self.evict(corpus)
            self._make_room(corpus)
            p = self._path(corpus)
            if p and p.exists():
                try:
                    idx = pickle.loads(p.read_bytes())
                except Exception:  # noqa: BLE001 -- A corrupt derived index is rebuilt from canonical source data.
                    idx = _CorpusIndex()
            else:
                idx = _CorpusIndex()
            self._cache[corpus] = idx
            self._disk_versions[corpus] = self._disk_version(corpus)
            self._cached_bytes[corpus] = self._sidecar_bytes(corpus)
            return idx

    def _sidecar_bytes(self, corpus: str) -> int:
        p = self._path(corpus)
        if p is None:
            return 0
        try:
            return p.stat().st_size
        except OSError:
            return 0

    def _over_budget(self, incoming_bytes: int) -> bool:
        if self.max_cached_bytes is None:
            return False
        return sum(self._cached_bytes.values()) + incoming_bytes > self.max_cached_bytes

    def _too_many(self) -> bool:
        if self.max_cached_corpora is None:
            return False
        return len(self._cache) >= self.max_cached_corpora

    def _make_room(self, incoming: str) -> None:
        if incoming in self._cache:
            return
        if self.max_cached_corpora is None and self.max_cached_bytes is None:
            return
        incoming_bytes = self._sidecar_bytes(incoming)
        while self._too_many() or self._over_budget(incoming_bytes):
            # A bulk index is newer than its on-disk pickle until the context
            # exits. Evicting it loses every unpersisted update; the next write
            # reloads the stale pickle and the final persist silently saves a
            # truncated corpus. Temporarily exceed the cap when every resident
            # corpus is pinned by bulk().
            evicted = next(
                (name for name in self._cache if name not in self._bulk),
                None,
            )
            if evicted is None:
                return
            self._cache.pop(evicted)
            self._bm25_instances.pop(evicted, None)
            self._disk_versions.pop(evicted, None)
            self._cached_bytes.pop(evicted, None)
            # One corpus larger than the whole budget must still be servable:
            # having emptied the cache, stop rather than spin.
            if not self._cache:
                return

    def evict(self, corpus: str) -> None:
        """Release one corpus's expanded index and BM25 scoring structure."""
        with self._lock:
            self._cache.pop(corpus, None)
            self._bm25_instances.pop(corpus, None)
            self._disk_versions.pop(corpus, None)
            self._cached_bytes.pop(corpus, None)

    def _marker(self, corpus: str) -> Path | None:
        p = self._path(corpus)
        return None if p is None else p.with_name(p.name + ".dirty")

    def dirty_corpora(self) -> list[str]:
        """Corpora whose sidecar may be behind qdrant: a bulk() block that never
        exited (crashed writer). The next service start rebuilds them."""
        if self.root is None:
            return []
        return sorted(p.name[: -len(".pkl.dirty")] for p in self.root.glob("*.pkl.dirty"))

    def clear_dirty(self, corpus: str) -> None:
        m = self._marker(corpus)
        if m is not None and m.exists():
            m.unlink()

    @contextlib.contextmanager
    def bulk(self, corpus: str):
        """Defer persistence for a batch of upserts on one corpus.

        Every upsert() used to re-pickle the entire corpus index, so indexing
        a directory of N sources wrote the growing sidecar N times (O(N^2)
        bytes; ~125 GB for one 1,000-source rebuild at 250 MB). Inside this
        block the in-memory index is written once, on exit. A `.dirty` marker
        is held for the duration so a crash mid-block is visible: the marker
        outlives the process and VecgrepService rebuilds that corpus's sidecar
        from qdrant on next start rather than serving a silently stale one.
        """
        if corpus in self._bulk or self.root is None:
            yield
            return
        m = self._marker(corpus)
        if m is not None:
            m.parent.mkdir(parents=True, exist_ok=True)
            m.write_text("bulk in progress", encoding="utf-8")
        self._bulk.add(corpus)
        try:
            yield
            if corpus in self._cache:
                self._persist_now(corpus)
            if m is not None and m.exists():
                m.unlink()
        finally:
            self._bulk.discard(corpus)
            # Cross-corpus access may have temporarily exceeded the cache cap
            # while this corpus was pinned. Prefer retaining the just-finished
            # corpus and shed older unpinned entries now that persistence is
            # complete.
            for cached in list(self._cache):
                if not (self._too_many() or self._over_budget(0)):
                    break
                if cached == corpus or cached in self._bulk:
                    continue
                self.evict(cached)

    def count(self, corpus: str) -> int:
        return len(self._load(corpus).ids)

    def _persist(self, corpus: str) -> None:
        if corpus in self._bulk:
            return
        self._persist_now(corpus)

    def _persist_now(self, corpus: str) -> None:
        p = self._path(corpus)
        if p is None:
            return
        idx = self._cache[corpus]
        # pickle.dumps() materializes a second corpus-sized bytes object before
        # writing. Stream to a sibling temp file instead, then atomically swap
        # it into place so reindexing neither doubles the heap nor exposes a
        # partially written index to another process.
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=p.parent,
                prefix=f".{p.name}.",
                delete=False,
            ) as fh:
                temp_path = Path(fh.name)
                pickle.dump(idx, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temp_path, p)
            self._disk_versions[corpus] = self._disk_version(corpus)
            # Refresh the budget's view. A corpus created in this process is
            # first loaded before any sidecar exists, so it would otherwise be
            # recorded as costing nothing and stay resident for free forever.
            self._cached_bytes[corpus] = self._sidecar_bytes(corpus)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def upsert(self, corpus: str, ids: list[str], texts: list[str], payloads: list[dict]) -> None:
        if not ids:
            return
        with self._lock:
            idx = self._load(corpus)
            positions = {cid: i for i, cid in enumerate(idx.ids)}
            for cid, text, payload in zip(ids, texts, payloads):
                clean = {k: v for k, v in payload.items() if k != "source_text"} if "source_text" in payload else payload
                if cid in positions:
                    pos = positions[cid]
                    idx.docs[pos] = tokenize(text)
                    idx.payloads[pos] = clean
                else:
                    positions[cid] = len(idx.ids)
                    idx.ids.append(cid)
                    idx.docs.append(tokenize(text))
                    idx.payloads.append(clean)
            idx.by_source.clear()
            for pos, payload in enumerate(idx.payloads):
                idx.by_source.setdefault(payload.get("source_id", ""), []).append(pos)
            self._bm25_instances.pop(corpus, None)
            self._persist(corpus)

    def replace(self, corpus: str, records: Iterable[tuple[str, str, dict]]) -> int:
        """Atomically replace one corpus from already-materialized chunks.

        Recovery can rebuild the lexical index from Qdrant payloads without
        re-reading sources or calling an embedding backend.  Build the complete
        replacement in memory, then persist it once so readers see either the
        old index or the whole new one, never an incrementally-written pickle.
        """
        with self._lock:
            self.evict(corpus)
            self._make_room(corpus)
            idx = _CorpusIndex()
            for cid, text, payload in records:
                clean = {k: v for k, v in payload.items() if k != "source_text"} if "source_text" in payload else payload
                pos = len(idx.ids)
                idx.ids.append(cid)
                idx.docs.append(tokenize(text))
                idx.payloads.append(clean)
                source_id = clean.get("source_id", "")
                idx.by_source.setdefault(source_id, []).append(pos)
            self._cache[corpus] = idx
            self._bm25_instances.pop(corpus, None)
            self._persist(corpus)
            return len(idx.ids)

    def exists(self, corpus: str) -> bool:
        """Whether a persisted index exists for a non-empty corpus."""
        p = self._path(corpus)
        return bool(p and p.exists())

    def delete_by_source(self, corpus: str, source_id: str) -> None:
        with self._lock:
            idx = self._load(corpus)
            positions = set(idx.by_source.pop(source_id, []))
            if not positions:
                return
            # Rebuild parallel arrays without those positions, then re-derive
            # the by_source map. Simpler than splice math; BM25 needs full
            # rebuild on every change anyway.
            new = _CorpusIndex()
            for i, cid in enumerate(idx.ids):
                if i in positions:
                    continue
                new_pos = len(new.ids)
                new.ids.append(cid)
                new.docs.append(idx.docs[i])
                new.payloads.append(idx.payloads[i])
                sid = idx.payloads[i].get("source_id", "")
                new.by_source.setdefault(sid, []).append(new_pos)
            self._cache[corpus] = new
            self._bm25_instances.pop(corpus, None)
            self._persist(corpus)

    def delete_ids(self, corpus: str, cids: list[str]) -> None:
        if not cids:
            return
        with self._lock:
            idx = self._load(corpus)
            drop_set = set(cids)
            if not any(cid in drop_set for cid in idx.ids):
                return
            new = _CorpusIndex()
            for i, cid in enumerate(idx.ids):
                if cid in drop_set:
                    continue
                new_pos = len(new.ids)
                new.ids.append(cid)
                new.docs.append(idx.docs[i])
                new.payloads.append(idx.payloads[i])
                sid = idx.payloads[i].get("source_id", "")
                new.by_source.setdefault(sid, []).append(new_pos)
            self._cache[corpus] = new
            self._bm25_instances.pop(corpus, None)
            self._persist(corpus)

    # ── corpus queries ────────────────────────────────────────────────────
    # These exist so callers stop reaching into `_load(corpus)` and holding a
    # whole corpus to read a few fields off it. Against this backend they are
    # thin wrappers, because the corpus is resident anyway; against a store
    # that keeps its rows on disk they are the difference between a query and
    # a full load. Same signatures on both, so a caller cannot tell which it
    # is talking to.

    def iter_payloads(self, corpus: str) -> Iterator[dict]:
        """Every chunk payload, in insertion order."""
        yield from self._load(corpus).payloads

    def iter_sources(self, corpus: str) -> Iterator[tuple[str, dict, int]]:
        """(source_id, payload of its first chunk, chunk count) per source."""
        idx = self._load(corpus)
        for source_id, positions in idx.by_source.items():
            if not positions:
                continue
            yield source_id, idx.payloads[positions[0]], len(positions)

    def first_chunk_for_source(self, corpus: str, source_id: str) -> tuple[str, dict] | None:
        """(chunk id, payload) of a source's first chunk, or None."""
        idx = self._load(corpus)
        positions = idx.by_source.get(source_id)
        if not positions:
            return None
        return idx.ids[positions[0]], idx.payloads[positions[0]]

    def update_payloads(self, corpus: str, mutate) -> int:
        """Apply `mutate(payload)` to every payload and persist if any changed.

        `mutate` edits in place and returns True when it changed something.
        Returns the number of payloads changed."""
        idx = self._load(corpus)
        changed = sum(1 for payload in idx.payloads if mutate(payload))
        if changed:
            self._persist(corpus)
        return changed

    def get_by_id(self, corpus: str, cid: str) -> dict | None:
        """Look up a single chunk payload by cid. Returns None if missing."""
        idx = self._load(corpus)
        for i, stored in enumerate(idx.ids):
            if stored == cid:
                return idx.payloads[i]
        return None

    def drop(self, corpus: str) -> None:
        self.evict(corpus)
        p = self._path(corpus)
        if p and p.exists():
            p.unlink()

    def search(
        self,
        corpus: str,
        query: str,
        top_k: int,
        *,
        source_ids: set[str] | None = None,
        payload_filter: Callable[[dict], bool] | None = None,
        apply_coverage: bool = True,
    ) -> list[tuple[str, float, dict]]:
        if source_ids is not None and not source_ids:
            return []
        with self._lock:
            idx = self._load(corpus)
            if not idx.docs:
                return []
            q_tokens = query_tokens(query)
            if not q_tokens:
                return []

            bm25 = self._bm25_instances.get(corpus)
            if bm25 is None:
                bm25 = BM25Okapi(idx.docs)
                self._bm25_instances[corpus] = bm25

            scores = bm25.get_scores(q_tokens)
            allowed_positions: set[int] | None = None
            if source_ids is not None:
                allowed_positions = {
                    pos
                    for sid in source_ids
                    for pos in idx.by_source.get(sid, ())
                }
                if not allowed_positions:
                    return []
            candidates: list[tuple[float, int]] = []
            for i, s in enumerate(scores):
                if allowed_positions is not None and i not in allowed_positions:
                    continue
                if payload_filter is not None and not payload_filter(idx.payloads[i]):
                    continue
                if s <= 0:
                    continue
                factor = _coverage_factor(q_tokens, idx.docs[i]) if apply_coverage else 1.0
                if factor is None:
                    continue
                candidates.append((float(s) * factor, i))
            ranked = sorted(candidates, reverse=True)[:top_k]
            if not ranked:
                q_set = set(q_tokens)
                fallback: list[tuple[float, int]] = []
                for i in range(len(idx.docs)):
                    if allowed_positions is not None and i not in allowed_positions:
                        continue
                    if payload_filter is not None and not payload_filter(idx.payloads[i]):
                        continue
                    factor = _coverage_factor(q_tokens, idx.docs[i]) if apply_coverage else 1.0
                    if factor is None:
                        continue
                    o = sum(1 for t in idx.docs[i] if t in q_set)
                    if o <= 0:
                        continue
                    fallback.append((float(o) * factor, i))
                ranked = sorted(fallback, reverse=True)[:top_k]
            return [(idx.ids[i], float(s), idx.payloads[i]) for s, i in ranked]
