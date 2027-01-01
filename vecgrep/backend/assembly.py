"""Result assembly: near-duplicate collapse + diversity-aware selection.

The retrieval core (hybrid vector+BM25, fusion, rerank) stays untouched — this
module improves what happens AFTER scoring: which of the scored candidates
actually make it into the returned set.

Two stages, run by service.search():

1. `dedup_near_duplicates` — the hard collapse. Extends the old span-overlap
   dedup with a text-clone check, so the transcript-native duplicate class
   (the same message body re-surfacing at a different char span: bot alert
   spam, quoted replies, re-posted lines) collapses too. Same-source only —
   the same text in two different files is evidence of propagation, not a dup.

2. `mmr_select` — greedy maximal-marginal-relevance selection of top_k:
   `lambda * relevance - (1 - lambda) * max_similarity_to_selected`, with a
   near-clone exclusion: a candidate >= EXCLUDE_SIM similar to something
   already selected is pure redundancy and is skipped while distinct
   candidates remain (it can still backfill if the pool runs dry). On corpora
   with no near-duplicates every pairwise similarity is ~0 and selection
   degrades to plain score order — non-transcript corpora are unaffected.
"""
from __future__ import annotations

import hashlib
import threading
from bisect import bisect_left
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

try:
    from _collections import _count_elements
except ImportError:  # pragma: no cover - non-CPython fallback
    _count_elements = None

if TYPE_CHECKING:  # pragma: no cover - import cycle guard (service imports us)
    from .service import SearchResult

# Diversity/relevance trade-off for MMR. 0.7 keeps relevance dominant; the
# diversity term mostly breaks ties between near-equal-scored siblings.
MMR_LAMBDA = 0.7
# Similarity at/above which a candidate is treated as a clone of an already
# selected result and skipped during MMR (still eligible as backfill).
EXCLUDE_SIM = 0.92
# Text similarity at/above which the HARD dedup collapses same-source chunks
# even when their spans don't overlap.
CLONE_THRESHOLD = 0.92
# Chunks shorter than this (normalized) carry no usable clone signal — a tiny
# text matching another tiny text is coincidence, not duplication.
MIN_CLONE_CHARS = 40
# Two same-source chunks sharing a verbatim run of this many tokens (and at
# least MIN_CLONE_CHARS chars) contain the same message — treat as near-clone.
SHINGLE_TOKENS = 8
SHINGLE_SIM = 0.95

# ── result budget (full tier + stub tail) ────────────────────────────────────
# The assistant gets breadth without a blown context: the head of the ranking
# keeps context windows ("full"), the tail degrades to one-line stubs emitted
# until a token ceiling. 10 + 90 = 100 (up from 8+72=80).
# max_total is a CAP, not a target — token_ceiling stays the real limit, so a
# dense result set legitimately returns fewer stubs.
DEFAULT_FULL_K = 10
DEFAULT_MAX_TOTAL = 100
DEFAULT_STUB_TOKEN_CEILING = 4000
_SNIPPET_CHARS = 160
# Cheap deterministic token estimate (~4 chars/token for EN/code, safely
# conservative for CJK) — a real tokenizer is a heavy dep for a budget knob.
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class ResultStub:
    """A one-line result reference: enough to spot a pattern and decide to
    expand, cheap enough to return by the dozen. NO context windows — the
    assistant re-queries the full window via chunk_id (`/api/chunk`, MCP
    `get_chunk`) when a stub looks interesting."""

    chunk_id: str
    corpus: str
    source_id: str
    doc_timestamp: float | None
    snippet: str
    score: float
    similarity_pct: float
    relevance_pct: float
    relevance_label: str
    matched_by: tuple[str, ...]
    scores: dict


def estimate_tokens(text: str) -> int:
    """Deterministic ~4-chars/token estimate for budget accounting."""
    return len(text) // _CHARS_PER_TOKEN


def _stub_of(r: SearchResult) -> ResultStub:
    snippet = " ".join(r.chunk.split())[:_SNIPPET_CHARS]
    return ResultStub(
        chunk_id=r.chunk_id,
        corpus=r.corpus,
        source_id=r.source_id,
        doc_timestamp=r.doc_timestamp,
        snippet=snippet,
        score=r.score,
        similarity_pct=r.similarity_pct,
        relevance_pct=r.relevance_pct,
        relevance_label=r.relevance_label,
        matched_by=tuple(r.matched_by),
        scores=dict(r.explain or {}),
    )


def split_full_and_stubs(
    results: list[SearchResult],
    full_k: int = DEFAULT_FULL_K,
    max_total: int = DEFAULT_MAX_TOTAL,
    token_ceiling: int = DEFAULT_STUB_TOKEN_CEILING,
) -> tuple[list[SearchResult], list[ResultStub]]:
    """Split a ranked result list into (full head, stub tail).

    The head keeps full context; the tail is stubbed and emitted in rank
    order until either max_total results or the stub token ceiling is
    reached — whichever bites first. The ceiling is checked after appending,
    so it can be crossed by at most one stub (never under-fills on a
    generous budget).
    """
    full_k = max(0, full_k)
    max_total = max(full_k, max_total)
    full = results[:full_k]
    stubs: list[ResultStub] = []
    spent = 0
    for r in results[full_k:max_total]:
        s = _stub_of(r)
        stubs.append(s)
        spent += estimate_tokens(s.snippet + s.source_id)
        if spent >= token_ceiling:
            break
    return full, stubs


def _normalized(r: SearchResult, norms: dict[str, str] | None = None) -> str:
    """Whitespace-collapsed lowercase chunk text, cached on the result."""
    cached = r._asm_norm
    if cached is None:
        chunk = r.chunk
        if norms is not None:
            cached = norms.get(chunk)
        if cached is None:
            cached = " ".join(chunk.lower().split())
            if norms is not None:
                norms[chunk] = cached
        r._asm_norm = cached
    return cached


def _words(r: SearchResult) -> list[str]:
    """Whitespace-split lowercase words, cached on the result."""
    cached = r._asm_words
    if cached is None:
        if r._asm_norm is None:
            cached = r.chunk.lower().split()
            r._asm_norm = " ".join(cached)
        else:
            cached = r._asm_norm.split()
        r._asm_words = cached
    return cached


def _digest(
    r: SearchResult, norm: str, digests: dict[str, bytes] | None = None
) -> bytes:
    """SHA-256 digest of normalized chunk text, cached on the result."""
    cached = r._asm_digest
    if cached is None:
        if digests is not None:
            cached = digests.get(norm)
        if cached is None:
            cached = hashlib.sha256(norm.encode("utf-8", "surrogatepass")).digest()
            if digests is not None:
                digests[norm] = cached
        r._asm_digest = cached
    return cached


def _shingles(
    r: SearchResult, shared: dict[str, frozenset] | None = None
) -> frozenset:
    """Token 8-gram shingles of the normalized text (cached). Only shingles
    long enough to be distinctive (>= MIN_CLONE_CHARS chars) are kept."""
    cached = r._asm_shingles
    if cached is None:
        toks = _words(r)
        # Repeated chunks can share the immutable set within one selection.
        if shared is not None and r._asm_norm is not None:
            cached = shared.get(r._asm_norm)
            if cached is not None:
                r._asm_shingles = cached
                return cached
        n = len(toks)
        k = SHINGLE_TOKENS
        if n < k:
            cached = frozenset()
        else:
            # Since `toks` is whitespace-split, joining k tokens adds exactly
            # k - 1 spaces, and two k-tuples are equal iff their joined strings are.
            min_tok_chars = MIN_CLONE_CHARS - (k - 1)
            lens = [len(t) for t in toks]
            win = sum(lens[:k])
            grams = set()
            if win >= min_tok_chars:
                grams.add(tuple(toks[:k]))
            for i in range(1, n - k + 1):
                win += lens[i + k - 1] - lens[i - 1]
                if win >= min_tok_chars:
                    grams.add(tuple(toks[i : i + k]))
            cached = frozenset(grams)
        if shared is not None and r._asm_norm is not None:
            shared[r._asm_norm] = cached
        r._asm_shingles = cached
    return cached


def _word_counts(r: SearchResult) -> dict[str, int]:
    cached = r._asm_word_counts
    if cached is None:
        cached = Counter(_words(r))
        r._asm_word_counts = cached
    return cached


def _count_chars(text: str) -> dict[str, int]:
    if _count_elements is not None:
        counts: dict[str, int] = {}
        _count_elements(counts, text)
        return counts
    return Counter(text)


def _char_counts(
    r: SearchResult, counts: dict[str, dict[str, int]] | None = None
) -> dict[str, int]:
    cached = r._asm_char_counts
    if cached is None:
        text = _normalized(r)
        if counts is None:
            cached = _count_chars(text)
        elif text in counts:
            # Each result owns its mutable count map even for identical text.
            cached = counts[text].copy()
        else:
            cached = counts[text] = _count_chars(text)
        r._asm_char_counts = cached
    return cached


def _multiset_quick_ratio(
    ca: dict[str, int], la: int, cb: dict[str, int], lb: int, threshold: float = 0.0
) -> float:
    """Exact multiset ratio, or an upper bound strictly below threshold."""
    total = la + lb
    if total == 0:
        return 1.0
    if la > lb:
        ca, cb = cb, ca
        la = lb
    # Every excess copy in the shorter sequence reduces the maximum
    # possible intersection, even if all remaining elements match.
    possible = la
    target = threshold * total * 0.5
    cb_get = cb.get
    for k, va in ca.items():
        vb = cb_get(k, 0)
        if va > vb:
            possible -= va - vb
            # Recheck with the original division to preserve rounded ties.
            if possible < target:
                bound = 2.0 * possible / total
                if bound < threshold:
                    return bound
    return 2.0 * possible / total


def span_overlap_ratio(a: SearchResult, b: SearchResult) -> float:
    """Char-span overlap as a fraction of the shorter span (same source only)."""
    if a.chunk_end <= b.chunk_start or b.chunk_end <= a.chunk_start:
        return 0.0
    lo = max(a.chunk_start, b.chunk_start)
    hi = min(a.chunk_end, b.chunk_end)
    shorter = min(a.chunk_end - a.chunk_start, b.chunk_end - b.chunk_start)
    if shorter <= 0:
        return 0.0
    return (hi - lo) / shorter


_Score = TypeVar("_Score", float, tuple[int, int, float], tuple[float | None, float], bool, str)


class TextScoreCache(Generic[_Score]):
    """Bounded memo for pure text scores and IDs. Never store the input text."""

    def __init__(self) -> None:
        self._scores: OrderedDict[bytes, _Score] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: bytes) -> _Score | None:
        with self._lock:
            score = self._scores.get(key)
            if score is not None:
                self._scores.move_to_end(key)
            return score

    def put(self, key: bytes, score: _Score) -> None:
        with self._lock:
            self._scores[key] = score
            self._scores.move_to_end(key)
            if len(self._scores) > 8192:
                self._scores.popitem(last=False)


_similarity_scores = TextScoreCache[float]()
# (exact_ratio_or_None, quick_ratio_upper_bound) keyed by sha256(a) + sha256(b).
# When exact_ratio is not None, quick_ratio_upper_bound is the exact multiset
# quick_ratio. When exact_ratio is None, quick_ratio_upper_bound is a valid
# upper bound strictly below the min_ratio that triggered the bail-out.
_pair_text_scores = TextScoreCache[tuple[float | None, float]]()
# Symmetric boolean shingle-overlap keyed by min(da, db) + max(da, db).
_shingle_overlaps = TextScoreCache[bool]()


def _cached_matching_ratio(a: str, b: str, counts: dict[str, int]) -> float:
    # The exact ratio depends only on the two normalized texts. Order matters
    # for tie breaking and autojunk. Keep no text across searches.
    key = (
        hashlib.sha256(a.encode("utf-8", "surrogatepass")).digest()
        + hashlib.sha256(b.encode("utf-8", "surrogatepass")).digest()
    )
    ratio = _similarity_scores.get(key)
    if ratio is None:
        ratio = _matching_ratio(a, b, counts)
        _similarity_scores.put(key, ratio)
    return ratio


def _matching_ratio(a: str, b: str, counts: dict[str, int]) -> float:
    """SequenceMatcher(None, a, b).ratio() for nonempty strings."""
    la, lb = len(a), len(b)
    # SequenceMatcher's autojunk rule excludes popular characters in b
    # from the initial match, but allows them during extension.
    runs = []
    if lb >= 200:
        cutoff = lb // 100 + 1
        allowed = {ch for ch, n in counts.items() if n <= cutoff}
        start = 0
        for i, ch in enumerate(a):
            if ch not in allowed:
                if start < i:
                    runs.append((start, i))
                start = i + 1
        if start < la:
            runs.append((start, la))
    else:
        runs.append((0, la))

    matches = 0
    pending = [(0, la, 0, lb)]
    while pending:
        alo, ahi, blo, bhi = pending.pop()
        ai, bj, size = alo, blo, 0
        # Only search for improvements. Ascending starts and str.find's
        # first occurrence break ties by earliest a, then earliest b.
        window = b[blo:bhi]
        width = bhi - blo
        # The run immediately before alo may straddle it.
        first = bisect_left(runs, (alo,)) - 1 if alo and lb >= 200 else 0
        first = max(first, 0)
        for index in range(first, len(runs)):
            start, end = runs[index]
            if start >= ahi - size or size == width:
                break
            if end <= alo + size:
                continue
            i = max(alo, start)
            end = min(end, ahi)
            while i + size < end:
                # A missing suffix also rules out every subsequent start
                # up to and including the first character of that suffix.
                if size >= 4:
                    mid = i + size // 2
                    if a[mid:i + size + 1] not in window:
                        i = mid + 1
                        continue
                needle = a[i:i + size + 1] if size else a[i]
                if needle not in window:
                    i += 1
                else:
                    j = blo + window.find(needle)
                    ai, bj = i, j
                    size += 1
                    while i + size < end and j + size < bhi and a[i + size] == b[j + size]:
                        size += 1
                    if size == width:
                        break
        if lb >= 200:
            while ai > alo and bj > blo and a[ai - 1] == b[bj - 1]:
                ai -= 1
                bj -= 1
                size += 1
            while ai + size < ahi and bj + size < bhi and a[ai + size] == b[bj + size]:
                size += 1
        if size:
            matches += size
            if alo < ai and blo < bj:
                pending.append((alo, ai, blo, bj))
            if ai + size < ahi and bj + size < bhi:
                pending.append((ai + size, ahi, bj + size, bhi))
    return 2.0 * matches / (la + lb)


def _text_similarity(
    a: SearchResult,
    b: SearchResult,
    min_ratio: float = 0.5,
    norms: dict[str, str] | None = None,
    ratios: dict[bytes, tuple[float | None, float]] | None = None,
    counts: dict[str, dict[str, int]] | None = None,
    digests: dict[str, bytes] | None = None,
) -> float:
    """difflib ratio on normalized text; 0.0 when either side is too short to
    judge. quick_ratio bounds the real ratio from above, so use it as a cheap
    bail-out before the quadratic comparison."""
    na = a._asm_norm if a._asm_norm is not None else _normalized(a, norms)
    nb = b._asm_norm if b._asm_norm is not None else _normalized(b, norms)
    la, lb = len(na), len(nb)
    if la < MIN_CLONE_CHARS or lb < MIN_CLONE_CHARS:
        return 0.0
    if na == nb:
        return 1.0
    length_ratio = 2.0 * (min(lb, la)) / (la + lb)
    if length_ratio < min_ratio:
        return 0.0
    # A complete prefix attains the length bound. The earliest longest
    # match aligns on both sides, even with autojunk.
    if la != lb:
        if la < lb:
            short, long, prefix, text = a, b, na, nb
        else:
            short, long, prefix, text = b, a, nb, na
        if text.startswith(prefix):
            return length_ratio
    da = a._asm_digest if a._asm_digest is not None else _digest(a, na, digests)
    db = b._asm_digest if b._asm_digest is not None else _digest(b, nb, digests)
    pair_key = da + db
    entry = ratios.get(pair_key) if ratios is not None else None
    if entry is None:
        entry = _pair_text_scores.get(pair_key)
        if entry is not None and ratios is not None and len(ratios) < 4096:
            ratios[pair_key] = entry
    if entry is not None:
        cached_ratio, cached_quick = entry
        if cached_quick < min_ratio:
            return 0.0
        if cached_ratio is not None:
            return cached_ratio
    ca, cb = _char_counts(a, counts), _char_counts(b, counts)
    qr = _multiset_quick_ratio(ca, la, cb, lb, min_ratio)
    if qr < min_ratio:
        if entry is None or qr < entry[1]:
            new_entry = (None, qr)
            _pair_text_scores.put(pair_key, new_entry)
            if ratios is not None and len(ratios) < 4096:
                ratios[pair_key] = new_entry
        return 0.0
    ratio = _matching_ratio(na, nb, cb)
    new_entry = (ratio, qr)
    _pair_text_scores.put(pair_key, new_entry)
    if ratios is not None and len(ratios) < 4096:
        ratios[pair_key] = new_entry
    return ratio


def _pair_similarity_above(
    a: SearchResult,
    b: SearchResult,
    floor: float,
    ratios: dict[bytes, tuple[float | None, float]] | None = None,
    shingles: dict[str, frozenset] | None = None,
    digests: dict[str, bytes] | None = None,
    shingle_pairs: dict[bytes, bool] | None = None,
) -> float:
    """Same-source similarity, skipping _text_similarity work that cannot exceed `floor`."""
    sim = span_overlap_ratio(a, b)
    if max(floor, sim) < SHINGLE_SIM:
        na = a._asm_norm if a._asm_norm is not None else _normalized(a)
        nb = b._asm_norm if b._asm_norm is not None else _normalized(b)
        if na == nb:
            if len(na) >= MIN_CLONE_CHARS:
                return 1.0
        elif len(na) >= MIN_CLONE_CHARS and len(nb) >= MIN_CLONE_CHARS:
            da = a._asm_digest if a._asm_digest is not None else _digest(a, na, digests)
            db = b._asm_digest if b._asm_digest is not None else _digest(b, nb, digests)
            skey = (da + db) if da <= db else (db + da)
            overlap = shingle_pairs.get(skey) if shingle_pairs is not None else None
            if overlap is None:
                overlap = _shingle_overlaps.get(skey)
                if overlap is None:
                    overlap = not _shingles(a, shingles).isdisjoint(_shingles(b, shingles))
                    _shingle_overlaps.put(skey, overlap)
                if shingle_pairs is not None and len(shingle_pairs) < 4096:
                    shingle_pairs[skey] = overlap
            if overlap:
                sim = max(sim, SHINGLE_SIM)
    best = max(floor, sim)
    if best < 1.0:
        text_sim = _text_similarity(a, b, min_ratio=max(0.5, best), ratios=ratios, digests=digests)
        sim = max(sim, text_sim)
    return sim


def pair_similarity(a: SearchResult, b: SearchResult) -> float:
    """How redundant is b given a (symmetric)? 0.0 across sources — different
    files are never duplicates of each other. Within a source: the max of
    span overlap, text-clone similarity, and the shared-verbatim-message
    signal (a shared long shingle ~= the same message body re-surfacing)."""
    if a.corpus != b.corpus or a.source_id != b.source_id:
        return 0.0
    return _pair_similarity_above(a, b, 0.0)


def dedup_near_duplicates(
    results: list[SearchResult],
    min_overlap: float = 0.5,
    clone_threshold: float = CLONE_THRESHOLD,
) -> list[SearchResult]:
    """Hard collapse of same-source near-duplicates, keeping the higher score.

    Collides on char-span overlap >= min_overlap of the shorter span (the
    v0.7.0 behavior) OR normalized text similarity >= clone_threshold (the
    repeated-message class the span check can't see). Preserves input order
    otherwise — callers sort afterwards.
    """
    kept: list[SearchResult] = []
    norms: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}
    ratios: dict[bytes, tuple[float | None, float]] = {}
    digests: dict[str, bytes] = {}
    by_source: dict[tuple[str, str], list[int]] = {}
    for r in results:
        src_key = (r.corpus, r.source_id)
        same_source = by_source.get(src_key)
        dup_idx = None
        if same_source:
            for i in same_source:
                k = kept[i]
                if span_overlap_ratio(k, r) >= min_overlap:
                    dup_idx = i
                    break
                sim = _text_similarity(
                    k, r, clone_threshold, norms, ratios=ratios, counts=counts, digests=digests
                )
                if sim >= clone_threshold:
                    dup_idx = i
                    break
        if dup_idx is None:
            idx = len(kept)
            kept.append(r)
            if same_source is None:
                by_source[src_key] = [idx]
            else:
                same_source.append(idx)
        elif r.score > kept[dup_idx].score:
            kept[dup_idx] = r
    return kept


def mmr_select(
    results: list[SearchResult],
    k: int,
    lambda_: float = MMR_LAMBDA,
    exclude_sim: float = EXCLUDE_SIM,
    key: Callable[[SearchResult], float] | None = None,
) -> list[SearchResult]:
    """Greedy MMR selection of up to k results.

    Relevance is `key(r)` (default: fused score) min-max normalized within the
    candidate pool. Each round picks argmax(lambda * rel - (1-lambda) *
    max_sim_to_selected), skipping candidates whose max similarity to the
    selected set is >= exclude_sim (near-clones add nothing) while distinct
    candidates remain; if only near-clones are left and slots remain, the
    best-scoring near-clones backfill so k is still honored.
    """
    if not results or k <= 0:
        return []
    n = len(results)
    scores = [r.score for r in results] if key is None else [key(r) for r in results]
    lo, hi = min(scores), max(scores)
    spread = (hi - lo) or 1.0
    rel = [(s - lo) / spread for s in scores]

    selected: list[SearchResult] = []
    remaining = list(range(n))
    max_sim = [0.0] * n
    checked = [0] * n
    ratios: dict[bytes, tuple[float | None, float]] = {}
    shingles: dict[str, frozenset] = {}
    digests: dict[str, bytes] = {}
    shingle_pairs: dict[bytes, bool] = {}
    sel_by_source: dict[tuple[str, str], list[SearchResult]] = {}
    src_keys = [(r.corpus, r.source_id) for r in results]

    one_minus_lambda = 1.0 - lambda_
    can_bound = 0.0 <= lambda_ <= 1.0
    if can_bound:
        # Descending by relevance (stable on ties) lets each round stop once
        # lambda * rel[idx] drops below the current best non-clone MMR score.
        remaining.sort(key=lambda idx: rel[idx], reverse=True)

    while remaining and len(selected) < k:
        best_pos = -1
        best_idx = n
        best_mmr: float | None = None
        best_clone_pos = -1
        best_clone_idx = n
        best_clone_mmr: float | None = None
        for pos, idx in enumerate(remaining):
            r = results[idx]
            cur = max_sim[idx]
            rel_term = lambda_ * rel[idx]
            if can_bound:
                if best_pos != -1 and rel_term < best_mmr:  # type: ignore[operator]
                    break
                ub = rel_term - one_minus_lambda * cur
                if best_pos != -1 and (
                    ub < best_mmr or (ub == best_mmr and idx > best_idx)  # type: ignore[operator]
                ):
                    continue
                if cur >= exclude_sim:
                    if best_pos != -1:
                        continue
                    if best_clone_pos != -1 and (
                        ub < best_clone_mmr or (ub == best_clone_mmr and idx > best_clone_idx)  # type: ignore[operator]
                    ):
                        continue

            # Lazily evaluate similarity against newly selected same-source items.
            src_sel = sel_by_source.get(src_keys[idx])
            if src_sel:
                c = checked[idx]
                n_sel = len(src_sel)
                while c < n_sel:
                    if cur < 1.0:
                        sim = _pair_similarity_above(
                            src_sel[c], r, cur, ratios, shingles, digests, shingle_pairs
                        )
                        cur = max(cur, sim)
                    c += 1
                    if can_bound:
                        ub = rel_term - one_minus_lambda * cur
                        if best_pos != -1 and (
                            ub < best_mmr or (ub == best_mmr and idx > best_idx)  # type: ignore[operator]
                        ):
                            break
                        if cur >= exclude_sim and (
                            best_pos != -1
                            or (
                                best_clone_pos != -1
                                and (ub < best_clone_mmr or (ub == best_clone_mmr and idx > best_clone_idx))  # type: ignore[operator]
                            )
                        ):
                            break
                max_sim[idx] = cur
                checked[idx] = c
                if c < n_sel:
                    continue

            mmr = rel_term - one_minus_lambda * cur
            if cur >= exclude_sim:
                if best_clone_mmr is None or mmr > best_clone_mmr or (mmr == best_clone_mmr and idx < best_clone_idx):
                    best_clone_pos, best_clone_idx, best_clone_mmr = pos, idx, mmr
            elif best_mmr is None or mmr > best_mmr or (mmr == best_mmr and idx < best_idx):
                best_pos, best_idx, best_mmr = pos, idx, mmr

        pick_pos = best_pos if best_pos != -1 else best_clone_pos
        if pick_pos == -1:
            break
        pick_idx = remaining.pop(pick_pos)
        pick = results[pick_idx]
        selected.append(pick)
        if len(selected) < k:
            src_key = src_keys[pick_idx]
            bucket = sel_by_source.get(src_key)
            if bucket is None:
                sel_by_source[src_key] = [pick]
            else:
                bucket.append(pick)
    return selected
