"""MCP search intent defaults and tokenizer-specific response accounting.

Presets are starting policies, not claims of measured retrieval optimality.
Explicit caller scope and overrides always survive resolution.
"""
from __future__ import annotations

import json
from copy import deepcopy

import tiktoken

PRESETS = {
    'lookup': {'budget': False, 'top_k': 5, 'rerank': True, 'response_token_ceiling': 4000},
    'explore': {'budget': True, 'full_k': 6, 'token_ceiling': 4000,
                    'rerank': True, 'response_token_ceiling': 8000},
    'deep': {'budget': True, 'full_k': 10, 'token_ceiling': 6000,
                 'rerank': True, 'response_token_ceiling': 16000},
}
DEFAULT_RESPONSE_TOKEN_CEILING = 12000
FULL_BUDGET_FRACTION = 0.7


def lookup_evidence_status(hits: list[dict]) -> str:
    """Label weak-only lookup results without hiding expansion candidates.

    Forty is the existing related-result display boundary, not a probability
    or proof of absence. Exploration retains the complete ranked result set.
    """
    return ('candidates_found' if any(hit.get('relevance_pct', 0) >= 40 for hit in hits)
            else 'insufficient_evidence')


def resolve_search(args: dict) -> dict:
    """Fill only omitted knobs; never infer or broaden scope."""
    profile = args.get('profile')
    if profile is not None and profile not in PRESETS:
        raise ValueError('profile must be lookup, explore, or deep')
    preset = PRESETS[profile] if profile is not None else {}
    resolved = {**preset,
                **{k: v for k, v in args.items() if v is not None}}
    for key in ('top_k', 'full_k', 'token_ceiling', 'response_token_ceiling'):
        value = resolved.get(key)
        minimum = 512 if key == 'response_token_ceiling' else 1
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f'{key} must be an integer >= {minimum}')
    if resolved.get('full_k', 1) > 100:
        raise ValueError('full_k cannot exceed the 100-result breadth cap')
    return resolved


def bounded_payload(payload: dict, ceiling: int, info: dict) -> str:
    """Bound the complete JSON text in cl100k_base tokens, not transport wrappers.

    When trimming is necessary, protect a full-passage head before allocating
    preview space. The strongest passage may borrow the preview share if it
    fits the total. Warnings and expansion pointers survive normal trimming.
    """
    data = deepcopy(payload)
    full_key = 'full' if 'full' in data else 'hits'
    full = data.setdefault(full_key, [])
    stubs = data.setdefault('stubs', [])
    count = len(full) + len(stubs)
    metadata = data['search_info'] = {
        **info, 'tokenizer': 'cl100k_base', 'response_token_ceiling': ceiling,
        'available_results': count, 'returned_results': count, 'truncated': False,
    }
    encoding = tiktoken.get_encoding('cl100k_base')

    def render(include_stubs: bool = True) -> tuple[str, int]:
        metadata['returned_results'] = len(full) + len(stubs)
        view = data if include_stubs else {**data, 'stubs': []}
        text = json.dumps(view, ensure_ascii=False, separators=(',', ':'))
        return text, len(encoding.encode(text, disallowed_special=()))

    text, tokens = render()
    if tokens <= ceiling:
        return text
    metadata['truncated'] = True
    original_tail = list(stubs)
    rank = {id(result): i for i, result in enumerate(full)}
    demoted: dict[int, dict] = {}

    def demote(result: dict) -> None:
        stub = {k: result[k] for k in (
            'chunk_id', 'corpus', 'source_id', 'doc_timestamp', 'matched_by',
            'relevance_pct', 'relevance_label') if k in result}
        stub['snippet'] = ' '.join(result.get('chunk', '').split())[:160]
        demoted[rank[id(result)]] = stub
        stubs[:] = [demoted[i] for i in sorted(demoted)] + original_tail

    # An unfit first hit must not cause every smaller later passage to be
    # demoted as well. Keep its pointer, and consider the next fitting hit.
    for result in list(full):
        bare = {**result, 'context_before': '', 'context_after': ''}
        one = {**data, full_key: [bare], 'stubs': []}
        text = json.dumps(one, ensure_ascii=False, separators=(',', ':'))
        if len(encoding.encode(text, disallowed_special=())) > ceiling:
            full.remove(result)
            demote(result)

    text, tokens = render()
    if tokens <= ceiling:
        return text

    # A preview-heavy response must not consume the passage allowance. When
    # there was no preview tail, use the whole allowance for the full head.
    head_ceiling = int(ceiling * FULL_BUDGET_FRACTION) if original_tail else ceiling
    if full and render(include_stubs=False)[1] > head_ceiling:
        # Probe the same trim order as the linear policy: strip context from
        # the tail first, then demote whole passages. Demotion preserves the
        # result count, so probe the actual JSON envelope without rebuilding
        # the stub list or tokenizing every intermediate response.
        contextual = [i for i, r in enumerate(full)
                      if r.get('context_before') or r.get('context_after')]
        contextual.reverse()

        def candidate(steps: int) -> list[dict]:
            keep = len(full) - max(0, steps - len(contextual))
            head = full[:keep]
            for index in contextual[:steps]:
                if index < keep:
                    head[index] = {**head[index], 'context_before': '', 'context_after': ''}
            return head

        # A lone context-free passage can already fit the total allowance.
        lo, hi = 0, len(contextual) + len(full)
        while lo < hi:
            mid = (lo + hi) // 2
            head = candidate(mid)
            probe = {**data, full_key: head, 'stubs': []}
            text = json.dumps(probe, ensure_ascii=False, separators=(',', ':'))
            borrow = len(head) == 1 and mid >= len(contextual)
            if len(encoding.encode(text, disallowed_special=())) <= (ceiling if borrow else head_ceiling):
                hi = mid
            else:
                lo = mid + 1
        head = candidate(lo)
        for result in reversed(full[len(head):]):
            demote(result)
        full[:] = head
    text, tokens = render()
    if tokens <= ceiling:
        return text

    all_stubs = list(stubs)
    stubs.clear()
    empty_text, empty_tokens = render()
    if empty_tokens > ceiling:
        raise ValueError('response_token_ceiling cannot fit search diagnostics; increase it')

    best_text = empty_text
    best_count = 0
    lo, hi = 1, len(all_stubs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        stubs[:] = all_stubs[:mid]
        cand_text, cand_tokens = render()
        if cand_tokens <= ceiling:
            best_text = cand_text
            best_count = mid
            lo = mid + 1
        else:
            hi = mid - 1

    stubs[:] = all_stubs[:best_count]
    metadata['returned_results'] = len(full) + len(stubs)
    return best_text
