"""Lightweight lexical matching utilities: morphology, coverage, and proximity.

Pure, stateless helpers used at query time by VecgrepService so the underlying
BM25 stores keep their exact tokenization, index schema, and coverage-penalty
contracts intact while hybrid and BM25 queries gain:
  - General English inflection/stemming fallback (plurals, past/progressive,
    common nominalizations) when exact tokens do not achieve full coverage.
  - Phrase proximity and exact structured-code signals (ordered adjacent
    bigrams, minimal covering window tightness, literal hyphenated codes).
"""
from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable

from .store.bm25_store import QUERY_STOPWORDS

_VOWELS = frozenset("aeiouy")
_DOUBLE_CONSONANTS = frozenset("bdfglmnprstz")
_STRUCTURED_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{2,}-\d+(?:-[A-Za-z0-9]+)*)(?![A-Za-z0-9])"
)

# Discount applied to stem/inflection matches relative to exact token matches
# (1.0) so exact lexical matches strictly outrank morphological variants.
MORPH_MATCH_WEIGHT = 0.85

# Proximity multiplier bounds: kept moderate (<= 1.45x) so contiguous phrases
# and exact hyphenated codes outrank scattered-term distractors without
# overriding strong recency decay (DECAY_FLOOR=0.5) or definition boosts (2-4x).
EXACT_CODE_BOOST = 0.15       # literal structured code (e.g. ERR-1234) in text
BIGRAM_PROXIMITY_BOOST = 0.25 # ordered adjacent (1.0) / 1-gap (0.6) query bigrams
SPAN_TIGHTNESS_BOOST = 0.15   # compact window covering all query terms (tightness > 0.5)
MAX_PROXIMITY_BOOST = 1.45


def _has_vowel(s: str) -> bool:
    return any(ch in _VOWELS for ch in s)


def _undouble(stem: str) -> str:
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in _DOUBLE_CONSONANTS:
        return stem[:-1]
    return stem


@functools.lru_cache(maxsize=4096)
def light_stem(token: str) -> str:
    """Conservative English morphological normalizer for ASCII words (len >= 4).

    Maps common inflectional and derivational variants (e.g. `caching`/`cached`,
    `connecting`/`connection`, `entries`/`entry`) to a shared root while leaving
    short words, digits, codes, and CJK tokens untouched.
    """
    if len(token) < 4 or not token.isascii() or not token.isalpha():
        return token

    w = token.lower()

    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ves") and len(w) > 4:
        w = w[:-3] + "f"
    elif w.endswith(("sses", "ches", "shes", "xes", "zes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]

    if w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ying") and len(w) > 5:
        w = w[:-4] + "y"
    elif w.endswith("ing") and len(w) > 5 and _has_vowel(w[:-3]):
        w = _undouble(w[:-3])
    elif w.endswith("ed") and len(w) > 4 and _has_vowel(w[:-2]):
        w = _undouble(w[:-2])

    if w.endswith("ation") and len(w) > 6 and _has_vowel(w[:-5]):
        w = w[:-5]
    elif w.endswith(("ition", "ution")) and len(w) > 6 and _has_vowel(w[:-4]):
        w = w[:-3]
    elif w.endswith(("tion", "sion")) and len(w) > 6 and _has_vowel(w[:-3]):
        w = w[:-3]
    elif w.endswith("ment") and len(w) > 6 and _has_vowel(w[:-4]):
        w = w[:-4]
    elif w.endswith("ness") and len(w) > 6 and _has_vowel(w[:-4]):
        w = w[:-4]
    elif w.endswith("ity") and len(w) > 6 and _has_vowel(w[:-3]):
        w = w[:-3]
    elif w.endswith("ly") and len(w) > 6 and _has_vowel(w[:-2]):
        w = w[:-2]

    if len(w) > 4 and w.endswith("e") and w[-2] not in _VOWELS:
        w = w[:-1]
    elif len(w) > 4 and w.endswith("y") and w[-2] not in _VOWELS:
        w = w[:-1] + "i"

    return w


@functools.lru_cache(maxsize=4096)
def surface_variants(token: str) -> tuple[str, ...]:
    """Generate a compact tuple of plausible English surface variants for FTS lookup."""
    if len(token) < 4 or not token.isascii() or not token.isalpha():
        return ()

    w = token.lower()
    out: list[str] = []

    def _add(cand: str) -> None:
        if len(cand) >= 3 and cand != w and cand not in out:
            out.append(cand)

    if w.endswith("ies") and len(w) > 4:
        base = w[:-3] + "y"
        _add(base)
        _add(w[:-3] + "ied")
        _add(base + "ing")
    elif w.endswith("ied") and len(w) > 4:
        base = w[:-3] + "y"
        _add(base)
        _add(w[:-3] + "ies")
        _add(base + "ing")
    elif w.endswith("ying") and len(w) > 5:
        base = w[:-4] + "y"
        _add(base)
        _add(w[:-4] + "ied")
        _add(w[:-4] + "ies")
    elif w.endswith("ing") and len(w) > 5 and _has_vowel(w[:-3]):
        stem = w[:-3]
        und = _undouble(stem)
        _add(und)
        _add(und + "e")
        _add(und + "ation")
        _add(und + "ed")
    elif w.endswith("ed") and len(w) > 4 and _has_vowel(w[:-2]):
        stem = w[:-2]
        und = _undouble(stem)
        _add(und)
        _add(w[:-1])
        _add(und + "ation")
        _add(und + "ion")
    elif w.endswith(("sses", "ches", "shes", "xes", "zes")) and len(w) > 4:
        _add(w[:-2])
    elif w.endswith("es") and len(w) > 4:
        _add(w[:-1])
        _add(w[:-2])
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        _add(w[:-1])
    elif w.endswith("ation") and len(w) > 6 and _has_vowel(w[:-5]):
        root = w[:-5]
        _add(root + "e")
        _add(root + "ed")
        _add(root + "ing")
    elif w.endswith("tion") and len(w) > 6 and _has_vowel(w[:-3]):
        root = w[:-3]
        _add(root)
        _add(root + "ed")
        _add(root + "ing")
    elif w.endswith("ly") and len(w) > 5 and _has_vowel(w[:-2]):
        _add(w[:-2])
    else:
        if w.endswith("y") and w[-2] not in _VOWELS:
            _add(w[:-1] + "ies")
            _add(w[:-1] + "ied")
            _add(w + "ing")
        elif w.endswith("e"):
            _add(w + "s")
            _add(w + "d")
            _add(w[:-1] + "ation")
            _add(w[:-1] + "ing")
        else:
            _add(w + "s")
            _add(w + "ed")
            _add(w + "ing")

    return tuple(out[:4])


# Lucene-style minimum_should_match for lexical hits the dense channel did not
# corroborate: on a long query, sharing one incidental term is not a match.
# Queries of up to MIN_SHOULD_MATCH_FREE_TERMS content terms are exempt.
MIN_SHOULD_MATCH_FRACTION = 0.25
MIN_SHOULD_MATCH_FREE_TERMS = 4


def min_should_match(n_terms: int) -> int:
    """Distinct query terms an uncorroborated lexical hit must match (0 = no minimum)."""
    if n_terms <= MIN_SHOULD_MATCH_FREE_TERMS:
        return 0
    return math.ceil(MIN_SHOULD_MATCH_FRACTION * n_terms)


def build_morph_variants(unique_q: list[str]) -> list[str]:
    """Collect deduplicated non-stopword morphological surface variants for `unique_q`."""
    q_set = set(unique_q)
    out: list[str] = []
    seen: set[str] = set()
    for qt in unique_q:
        for v in surface_variants(qt):
            if v not in q_set and v not in seen and v not in QUERY_STOPWORDS:
                seen.add(v)
                out.append(v)
    return out


def lexical_coverage(
    q_tokens: list[str],
    doc_tokens: list[str],
    *,
    allow_morph: bool = True,
    morph_weight: float = MORPH_MATCH_WEIGHT,
) -> tuple[int, int, float]:
    """Compute (exact_matched, morph_matched, effective_coverage) in [0, 1]."""
    unique_q = list(dict.fromkeys(q_tokens))
    if not unique_q or not doc_tokens:
        return 0, 0, 0.0
    doc_set = set(doc_tokens)
    exact = 0
    unmatched: list[str] = []
    for qt in unique_q:
        if qt in doc_set:
            exact += 1
        else:
            unmatched.append(qt)

    morph = 0
    if allow_morph and unmatched:
        doc_stems = {light_stem(dt) for dt in doc_set if len(dt) >= 4}
        for qt in unmatched:
            if len(qt) >= 4 and light_stem(qt) in doc_stems:
                morph += 1

    eff = (exact + morph_weight * morph) / len(unique_q)
    return exact, morph, min(1.0, eff)


def merge_morph_hits(
    exact_hits: list[tuple[str, float, dict]],
    morph_hits: list[tuple[str, float, dict]],
    unique_q: list[str],
    doc_words_fn: Callable[[str, dict], list[str]],
    *,
    penalty_exp: float,
) -> list[tuple[str, float, dict]]:
    """Combine exact BM25 hits with raw morphological rescue hits.

    `morph_hits` are retrieved from the store with `apply_coverage=False` so
    their scores are already raw BM25 scores without reverse-engineering private
    store helpers. Exact hits with zero morphological matches keep their
    original scores unchanged; exact matches always outweigh variants.
    """
    if not exact_hits and not morph_hits:
        return exact_hits

    exact_by_id = {cid: (score, payload) for cid, score, payload in exact_hits}
    morph_by_id = {cid: (score, payload) for cid, score, payload in morph_hits}

    merged: list[tuple[str, float, dict]] = []
    any_changed = bool(morph_by_id)
    for cid in dict.fromkeys((*exact_by_id, *morph_by_id)):
        if cid in exact_by_id:
            exact_score, payload = exact_by_id[cid]
        else:
            exact_score, payload = 0.0, morph_by_id[cid][1]

        dt = doc_words_fn(cid, payload)
        k_ex, k_mo, eff_cov = lexical_coverage(unique_q, dt, allow_morph=True)
        if k_mo == 0:
            if cid in exact_by_id:
                merged.append((cid, exact_score, payload))
            continue

        any_changed = True
        eff_factor = eff_cov ** penalty_exp
        m_score = morph_by_id[cid][0] if cid in morph_by_id else 0.0
        if cid in exact_by_id:
            if k_ex > 0:
                scale = (eff_cov / (k_ex / len(unique_q))) ** penalty_exp
                base_exact = exact_score * scale
            else:
                base_exact = exact_score * eff_factor
            new_score = base_exact + (MORPH_MATCH_WEIGHT * m_score) * eff_factor
        else:
            new_score = (MORPH_MATCH_WEIGHT * m_score) * eff_factor
        merged.append((cid, float(new_score), payload))

    if not any_changed:
        return exact_hits
    # Stable sort preserves the store's native ordering on exact score ties.
    merged.sort(key=lambda item: item[1], reverse=True)
    return merged


def extract_structured_codes(raw_query: str) -> tuple[str, ...]:
    """Extract literal hyphenated alphanumeric codes like ERR-1234 or CFG-5678."""
    return tuple(
        dict.fromkeys(m.group(1).lower() for m in _STRUCTURED_CODE_RE.finditer(raw_query))
    )


def _min_covering_span(doc_tokens: list[str], target: set[str]) -> int | None:
    """Length of the shortest contiguous token window containing every term in `target`."""
    need = len(target)
    if need == 0:
        return 0
    counts: dict[str, int] = {}
    have = 0
    best: int | None = None
    left = 0
    for right, tok in enumerate(doc_tokens):
        if tok in target:
            prev = counts.get(tok, 0)
            counts[tok] = prev + 1
            if prev == 0:
                have += 1
        while have == need:
            span = right - left + 1
            if best is None or span < best:
                best = span
                if best == need:
                    return best
            ltok = doc_tokens[left]
            if ltok in target:
                counts[ltok] -= 1
                if counts[ltok] == 0:
                    have -= 1
            left += 1
    return best


@functools.lru_cache(maxsize=4096)
def _bounded_code_pattern(code: str) -> re.Pattern[str]:
    """Compiled matcher for a lowercased code bounded by non-alphanumerics."""
    return re.compile(rf"(?<![a-z0-9]){re.escape(code.lower())}(?![a-z0-9])")


def proximity_boost(
    codes: tuple[str, ...],
    q_tokens: list[str],
    q_set: set[str],
    doc_tokens: list[str],
    raw_text_lower: str,
) -> float:
    """Score multiplier in [1.0, 1.45] rewarding phrase proximity and exact codes.

    Strictly independent of BM25 coverage mode (depends only on query and chunk
    text), so partial-coverage penalty ratios remain mathematically invariant.
    """
    if not doc_tokens:
        return 1.0

    boost = 1.0

    if codes:
        code_hits = sum(
            1 for code in codes if _bounded_code_pattern(code).search(raw_text_lower)
        )
        if code_hits:
            boost += EXACT_CODE_BOOST * (code_hits / len(codes))

    if len(q_tokens) >= 2:
        positions: dict[str, list[int]] = {}
        for idx, tok in enumerate(doc_tokens):
            if tok in q_set:
                positions.setdefault(tok, []).append(idx)

        if len(positions) >= 2:
            pair_count = len(q_tokens) - 1
            pair_score = 0.0
            for i in range(pair_count):
                a_pos = positions.get(q_tokens[i])
                b_pos = positions.get(q_tokens[i + 1])
                if not a_pos or not b_pos:
                    continue
                best_gap = 999
                ia = ib = 0
                while ia < len(a_pos) and ib < len(b_pos):
                    diff = b_pos[ib] - a_pos[ia]
                    if diff <= 0:
                        ib += 1
                    else:
                        if diff < best_gap:
                            best_gap = diff
                            if best_gap == 1:
                                break
                        ia += 1
                if best_gap == 1:
                    pair_score += 1.0
                elif best_gap == 2:
                    pair_score += 0.6

            bigram_ratio = pair_score / pair_count
            if bigram_ratio > 0.0:
                boost += BIGRAM_PROXIMITY_BOOST * bigram_ratio

            if len(positions) == len(q_set):
                span = _min_covering_span(doc_tokens, q_set)
                if span and span > 0:
                    tightness = len(q_set) / span
                    if tightness > 0.5:
                        boost += SPAN_TIGHTNESS_BOOST * ((tightness - 0.5) / 0.5)

    return min(boost, MAX_PROXIMITY_BOOST)
