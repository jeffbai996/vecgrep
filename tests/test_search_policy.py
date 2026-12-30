"""Agent search contracts: explicit scope, bounded evidence, honest metadata."""
import json

import pytest
import tiktoken

from vecgrep.mcp.search_policy import bounded_payload, resolve_search


def test_presets_and_explicit_overrides_preserve_scope():
    args = resolve_search({'profile': 'explore', 'corpus': 'notes',
                           'filters': ['channel:example'], 'full_k': 3,
                           'rerank': False})
    assert args['full_k'] == 3
    assert args['budget'] is True
    assert args['rerank'] is False
    assert args['corpus'] == 'notes'
    assert args['filters'] == ['channel:example']
    assert resolve_search({'profile': 'lookup'})['budget'] is False
    assert resolve_search({'profile': 'deep'})['response_token_ceiling'] > args['response_token_ceiling']


def test_legacy_parameters_unchanged():
    assert resolve_search({'query': 'hello', 'top_k': 10}) == {'query': 'hello', 'top_k': 10}


@pytest.mark.parametrize('args', [{'profile': 'typo'}, {'full_k': 0},
                                {'response_token_ceiling': 10}])
def test_invalid_policy_fails_before_search(args):
    with pytest.raises(ValueError):
        resolve_search(args)


def test_whole_response_including_metadata_fits_and_retains_expansion_pointer():
    result = {'chunk_id': 'example-1', 'source_id': 'example.txt', 'corpus': 'notes',
              'chunk': '示例内容🙂' * 5000, 'context_before': 'before ' * 5000,
              'context_after': 'after ' * 5000, 'matched_by': ['rerank']}
    payload = {'full': [result], 'stubs': [], 'warnings': []}
    text = bounded_payload(payload, 1000, {'ignored_parameters': ['top_k']})
    assert len(tiktoken.get_encoding('cl100k_base').encode(text)) <= 1000
    data = json.loads(text)
    assert data['search_info']['truncated'] is True
    assert data['stubs'][0]['chunk_id'] == 'example-1'
    assert data['search_info']['tokenizer'] == 'cl100k_base'
    assert data['search_info']['ignored_parameters'] == ['top_k']
    assert payload['full'][0]['context_before']  # no caller mutation


def test_small_response_preserves_evidence_and_failure_warning():
    payload = {'full': [], 'stubs': [{'chunk_id': 'x', 'snippet': 'small'}],
               'warnings': [{'message': 'one corpus failed'}]}
    data = json.loads(bounded_payload(payload, 1000, {}))
    assert data['warnings'] == payload['warnings']
    assert data['search_info']['truncated'] is False
    assert data['search_info']['returned_results'] == 1


def test_mcp_budget_reports_ignored_knob_and_scope(monkeypatch):
    from vecgrep.mcp import server
    calls = []
    class Service:
        def search_budgeted_with_diagnostics(self, query, **kwargs):
            calls.append((query, kwargs))
            return [], [], []
    monkeypatch.setattr(server, '_svc', lambda: Service())
    data = json.loads(server._run_search({'query': 'example', 'profile': 'explore',
                                         'corpus': 'notes', 'top_k': 10}))
    assert calls[0][1]['corpus_name'] == 'notes'
    assert calls[0][1]['full_k'] == 6
    assert 'top_k' not in calls[0][1]
    assert data['search_info']['ignored_parameters'] == ['top_k']
    assert data['search_info']['reranked_results'] == 0


def test_stdio_schema_exposes_policy():
    import asyncio

    from vecgrep.mcp.server import build_mcp_server
    server = build_mcp_server()
    entry = server.get_request_handler('tools/list')
    assert entry is not None
    result = asyncio.run(entry.handler(None, None))
    search = next(t for t in result.tools if t.name == 'search')
    assert search.input_schema['properties']['profile']['enum'] == ['lookup', 'explore', 'deep']
    assert 'ignored' in search.input_schema['properties']['top_k']['description']


def test_special_token_text_is_evidence_not_a_tokenizer_error():
    data = json.loads(bounded_payload({'hits': [{'chunk': '<|endoftext|>',
                                                'chunk_id': 'literal'}],
                                       'warnings': []}, 512, {}))
    assert data['hits'][0]['chunk'] == '<|endoftext|>'


def test_diagnostics_are_not_silently_dropped_to_fit():
    with pytest.raises(ValueError, match='diagnostics'):
        bounded_payload({'hits': [], 'warnings': ['failure ' * 2000]}, 512, {})


def _evidence(full_count=6, stub_count=90, words=250):
    return {
        'full': [{'chunk_id': f'full-{i}', 'corpus': 'notes',
                  'source_id': f'example-{i}.txt',
                  'chunk': ('important evidence ' * words),
                  'context_before': '', 'context_after': ''}
                 for i in range(full_count)],
        'stubs': [{'chunk_id': f'stub-{i}', 'snippet': 'preview ' * 40}
                  for i in range(stub_count)],
        'warnings': [],
    }


def test_heavy_trimming_preserves_the_ranked_prefix_in_bounded_passes(monkeypatch):
    original = _evidence(full_count=60, stub_count=40, words=80)
    for result in original['full']:
        result.update(context_before='above ' * 120, context_after='below ' * 120)
    encoder = tiktoken.get_encoding('cl100k_base')
    encode = encoder.encode
    sizes = []

    def counted(text, **kwargs):
        sizes.append(len(text))
        return encode(text, **kwargs)

    monkeypatch.setattr(encoder, 'encode', counted)
    text = bounded_payload(original, 1200, {})
    data = json.loads(text)
    assert len(encode(text)) <= 1200
    assert [r['chunk_id'] for r in data['full']] == [f'full-{i}' for i in range(4)]
    assert data['stubs'][0]['chunk_id'] == 'full-4'
    assert data['search_info']['returned_results'] == len(data['full']) + len(data['stubs'])
    assert all(not r['context_before'] and not r['context_after'] for r in data['full'])
    assert original['full'][-1]['context_after']
    # One eligibility check per hit plus logarithmic prefix probes.
    assert len(sizes) <= len(original['full']) + 26


def test_context_is_removed_from_the_end_before_demoting_any_passages():
    original = _evidence(full_count=8, stub_count=0, words=25)
    for row in original['full']:
        row.update(context_before='prefix ' * 80, context_after='suffix ' * 80)
    text = bounded_payload(original, 1450, {})
    rows = json.loads(text)['full']
    assert len(rows) == 8
    kept = [i for i, row in enumerate(rows) if row['context_before']]
    assert 0 < len(kept) < len(rows) and kept == list(range(len(kept)))
    assert len(tiktoken.get_encoding('cl100k_base').encode(text)) <= 1450


def test_preview_tail_cannot_crowd_out_top_passages():
    original = _evidence()
    text = bounded_payload(original, 4000, {})
    data = json.loads(text)
    assert [r['chunk_id'] for r in data['full']][:3] == ['full-0', 'full-1', 'full-2']
    assert data['stubs']
    assert data['full'][0]['chunk'] == original['full'][0]['chunk']
    assert len(tiktoken.get_encoding('cl100k_base').encode(text)) <= 4000


def test_top_passage_can_borrow_preview_share_when_it_fits_total():
    original = _evidence(full_count=1, words=1250)
    data = json.loads(bounded_payload(original, 3000, {}))
    assert data['full'][0]['chunk_id'] == 'full-0'
    assert data['full'][0]['chunk'] == original['full'][0]['chunk']


def test_roomy_response_is_not_trimmed_to_enforce_artificial_split():
    original = _evidence(full_count=1, stub_count=0, words=1250)
    data = json.loads(bounded_payload(original, 3000, {}))
    assert data['full'] == original['full']
    assert not data['search_info']['truncated']


def test_larger_budget_preserves_at_least_as_many_full_passages():
    original = _evidence()
    counts = [len(json.loads(bounded_payload(original, size, {}))['full'])
              for size in (2000, 4000, 8000)]
    assert counts == sorted(counts)
    assert counts[0] > 0


def test_oversized_top_hit_does_not_displace_next_fitting_passage():
    original = _evidence(full_count=2, words=200)
    original['full'][0]['chunk'] = 'oversized ' * 5000
    data = json.loads(bounded_payload(original, 2000, {}))
    assert [r['chunk_id'] for r in data['full']] == ['full-1']
    assert data['stubs'][0]['chunk_id'] == 'full-0'


def test_lookup_labels_weak_candidates_without_hiding_them(monkeypatch):
    from types import SimpleNamespace

    from vecgrep.mcp import server
    class Service:
        def search_with_diagnostics(self, *args, **kwargs):
            return SimpleNamespace(results=[SimpleNamespace(matched_by=['vector'])], warnings=[])
    monkeypatch.setattr(server, '_svc', lambda: Service())
    monkeypatch.setattr(server, '_result_payload', lambda _: {
        'chunk_id': 'weak', 'chunk': 'Unrelated example.', 'relevance_pct': 22.0})
    result = json.loads(server._run_search({'query': 'unmatched question', 'profile': 'lookup'}))
    assert result['evidence_status'] == 'insufficient_evidence'
    assert result['hits'][0]['chunk_id'] == 'weak'
    monkeypatch.setattr(server, '_result_payload', lambda _: {
        'chunk_id': 'relevant', 'chunk': 'Relevant example.', 'relevance_pct': 85.0})
    result = json.loads(server._run_search({'query': 'example', 'profile': 'lookup'}))
    assert result['evidence_status'] == 'candidates_found'


def test_http_and_stdio_advertise_same_search_controls_and_operation_hints(monkeypatch):
    import asyncio

    from mcp.server.mcpserver import MCPServer

    from vecgrep.mcp.server import build_http_app, build_mcp_server
    captured = []
    original = MCPServer.streamable_http_app
    def capture(self, *args, **kwargs):
        captured.append(self)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(MCPServer, 'streamable_http_app', capture)
    build_http_app()
    entry = build_mcp_server().get_request_handler('tools/list')
    assert entry is not None
    result = asyncio.run(entry.handler(None, None))
    stdio = {tool.name: tool for tool in result.tools}
    http = {tool.name: tool for tool in asyncio.run(captured[0].list_tools())}
    assert set(stdio) == set(http)
    for name in stdio:
        assert set(stdio[name].input_schema['properties']) == set(http[name].input_schema['properties']), name
    for tools in (stdio, http):
        for name, tool in tools.items():
            assert tool.annotations is not None, name
            assert tool.annotations.read_only_hint == (name not in {
                'write', 'edit', 'write_temp', 'renew_temp', 'retire', 'unretire',
                'propose_write', 'propose_edit',
                    'propose_delete', 'propose_merge'})
        assert tools['write'].annotations.idempotent_hint is False
        assert tools['propose_delete'].annotations.destructive_hint is False


def test_stub_trimming_finds_exact_fit_in_logarithmic_encode_calls(monkeypatch):
    """Trimming large preview tails must binary-search the stub count rather
    than popping stubs one by one and serializing the whole payload each time.
    """
    from copy import deepcopy

    payload = {
        'full': [],
        'stubs': [{'chunk_id': f'stub-{i}', 'snippet': 'preview ' * 40} for i in range(90)],
        'warnings': [],
    }
    encoding = tiktoken.get_encoding('cl100k_base')
    call_count = 0
    real_encode = encoding.encode

    def counted_encode(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(encoding, 'encode', counted_encode)
    monkeypatch.setattr(tiktoken, 'get_encoding', lambda _: encoding)

    ceiling = 1000
    text = bounded_payload(payload, ceiling, {})
    # Binary search over 90 stubs completes in ceil(log2(90)) + 2 render calls
    # (<= 15 calls), whereas linear popping takes over 70 calls.
    assert call_count <= 15
    data = json.loads(text)
    fitted_stubs = len(data['stubs'])
    assert fitted_stubs == 18
    assert data['search_info']['returned_results'] == 18
    assert len(real_encode(text)) <= ceiling

    # Confirm 18 was the exact boundary: 19 stubs exceed the ceiling.
    over = deepcopy(data)
    over['stubs'].append(payload['stubs'][18])
    over['search_info']['returned_results'] = 19
    over_text = json.dumps(over, ensure_ascii=False, separators=(',', ':'))
    assert len(real_encode(over_text)) > ceiling


def test_demoting_oversized_first_hit_does_not_shrink_remaining_full_budget() -> None:
    original = _evidence(full_count=2, stub_count=0, words=500)
    original['full'][0]['chunk'] = 'oversized ' * 5000
    original['full'][1]['chunk'] = 'keeper ' * 900
    text = bounded_payload(original, 2200, {})
    data = json.loads(text)
    assert [r['chunk_id'] for r in data['full']] == ['full-1']
    assert data['full'][0]['chunk'] == original['full'][1]['chunk']
    assert [s['chunk_id'] for s in data['stubs']] == ['full-0']
