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
from collections.abc import Callable, Sequence

from .store.bm25_store import QUERY_STOPWORDS

_VOWELS = frozenset("aeiouy")
_DOUBLE_CONSONANTS = frozenset("bdfglmnprstz")
_STRUCTURED_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([A-Za-z]{2,}(?:[-_][A-Za-z0-9]+)*[-_][A-Za-z0-9]*\d[A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*)"
    r"(?![A-Za-z0-9_])"
)
_QUOTED_PHRASE_RE = re.compile(r'"([^"\n]*)"|`([^`\n]*)`')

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

# Multiplier headroom for exact literal structured codes or quoted phrases so
# near-miss variants (one character or flag different) with higher dense
# similarity cannot outrank an exact literal match.
EXACT_LITERAL_BOOST = 0.85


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


def _is_cjk_bigram(tok: str) -> bool:
    return len(tok) == 2 and _is_cjk_char(tok[0]) and _is_cjk_char(tok[1])


def effective_query_term_count(tokens: Sequence[str]) -> int:
    """Count query terms after collapsing overlapping CJK character bigrams.

    A contiguous CJK run of L chars emits L-1 overlapping bigrams; treating
    each bigram as an independent English word turns an 8-char query into a
    7-term long-prose filter. Collapse consecutive overlapping bigrams back to
    ceil(L / 2) approximate 2-char semantic units while leaving disjoint terms
    and non-CJK tokens counted 1:1.
    """
    effective = 0
    run_chars = 0
    prev_bigram: str | None = None

    def _flush_run() -> None:
        nonlocal effective, run_chars, prev_bigram
        if run_chars:
            effective += math.ceil(run_chars / 2)
            run_chars = 0
            prev_bigram = None

    for tok in tokens:
        if _is_cjk_bigram(tok):
            if prev_bigram is not None and prev_bigram[1] == tok[0]:
                run_chars += 1
            else:
                _flush_run()
                run_chars = 2
            prev_bigram = tok
        else:
            _flush_run()
            effective += 1
    _flush_run()
    return effective


def min_should_match(n_terms: int, tokens: Sequence[str] | None = None) -> int:
    """Distinct query terms an uncorroborated lexical hit must match (0 = no minimum)."""
    count = effective_query_term_count(tokens) if tokens is not None else n_terms
    if count <= MIN_SHOULD_MATCH_FREE_TERMS:
        return 0
    return math.ceil(MIN_SHOULD_MATCH_FRACTION * count)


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
        stem_unmatched = [
            qt for qt in unmatched if len(qt) >= 4 and qt.isascii() and qt.isalpha()
        ]
        if stem_unmatched:
            doc_stems = {
                light_stem(dt)
                for dt in doc_set
                if len(dt) >= 4 and dt.isascii() and dt.isalpha()
            }
            for qt in stem_unmatched:
                if light_stem(qt) in doc_stems:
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
    coverage_fn: Callable[[str, dict], tuple[int, int, float]] | None = None,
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

        # The service can reuse the same counts for rescue and hybrid fusion.
        if coverage_fn is None:
            k_ex, k_mo, eff_cov = lexical_coverage(
                unique_q, doc_words_fn(cid, payload), allow_morph=True
            )
        else:
            k_ex, k_mo, eff_cov = coverage_fn(cid, payload)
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
    """Extract literal hyphenated/underscore alphanumeric codes like ERR-1234 or ERR_SG_4419."""
    return tuple(
        dict.fromkeys(m.group(1).lower() for m in _STRUCTURED_CODE_RE.finditer(raw_query))
    )


def extract_quoted_phrases(raw_query: str) -> tuple[str, ...]:
    """Extract literal double-quoted or backtick-quoted phrases (lowercased,
    whitespace-collapsed). Empty or 1-character quoted spans are consumed
    without mispairing subsequent quotes."""
    if not raw_query or ('"' not in raw_query and "`" not in raw_query):
        return ()
    out: list[str] = []
    for m in _QUOTED_PHRASE_RE.finditer(raw_query):
        raw_span = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        phrase = " ".join(raw_span.lower().split())
        if len(phrase) >= 2 and any(ch.isalnum() for ch in phrase) and phrase not in out:
            out.append(phrase)
    return tuple(out)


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


def _is_cjk_char(ch: str) -> bool:
    codepoint = ord(ch)
    return (
        0x4E00 <= codepoint <= 0x9FFF
        or 0x3400 <= codepoint <= 0x4DBF
        or 0x3040 <= codepoint <= 0x30FF
        or 0xAC00 <= codepoint <= 0xD7AF
    )


def _bounded_code_pattern(code: str) -> re.Pattern[str]:
    """Compiled Unicode-boundary-aware matcher for a lowercased code.

    Intentionally uncached so query literals are never retained across requests.
    """
    return re.compile(rf"(?<!\w){re.escape(code.lower())}(?!\w)")


def _bounded_phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Compiled Unicode-boundary-aware matcher for a lowercased literal phrase.

    Intentionally uncached so query literals are never retained across requests.
    """
    prefix = (
        r"(?<!\w)"
        if (phrase[0] == "_" or (phrase[0].isalnum() and not _is_cjk_char(phrase[0])))
        else ""
    )
    suffix = (
        r"(?!\w)"
        if (phrase[-1] == "_" or (phrase[-1].isalnum() and not _is_cjk_char(phrase[-1])))
        else ""
    )
    return re.compile(prefix + re.escape(phrase) + suffix)


def has_structured_code(codes: tuple[str, ...], raw_text_lower: str) -> bool:
    """Return True if any bounded structured code appears in `raw_text_lower`."""
    if not codes or not raw_text_lower:
        return False
    return any(_bounded_code_pattern(code).search(raw_text_lower) for code in codes)


def has_quoted_phrase(quoted_phrases: tuple[str, ...], raw_text_lower: str) -> bool:
    """Return True if any bounded quoted phrase appears in `raw_text_lower`."""
    if not quoted_phrases or not raw_text_lower:
        return False
    norm_text: str | None = None
    for phrase in quoted_phrases:
        pat = _bounded_phrase_pattern(phrase)
        if pat.search(raw_text_lower):
            return True
        if norm_text is None:
            norm_text = " ".join(raw_text_lower.split())
        if pat.search(norm_text):
            return True
    return False


def exact_literal_match_boost(
    codes: tuple[str, ...],
    quoted_phrases: tuple[str, ...],
    raw_text_lower: str,
) -> float:
    """Multiplier in [1.0, 1.0 + EXACT_LITERAL_BOOST] for exact code/phrase hits."""
    if not raw_text_lower or (not codes and not quoted_phrases):
        return 1.0
    total = len(codes) + len(quoted_phrases)
    hits = 0
    for code in codes:
        if _bounded_code_pattern(code).search(raw_text_lower):
            hits += 1
    if quoted_phrases:
        norm_text: str | None = None
        for phrase in quoted_phrases:
            pat = _bounded_phrase_pattern(phrase)
            if pat.search(raw_text_lower):
                hits += 1
            else:
                if norm_text is None:
                    norm_text = " ".join(raw_text_lower.split())
                if pat.search(norm_text):
                    hits += 1
    if hits == 0:
        return 1.0
    return 1.0 + EXACT_LITERAL_BOOST * (hits / total)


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
