from __future__ import annotations

import json
from datetime import datetime, timezone

from vecgrep.backend.api import routes
from vecgrep.backend.api.schemas import IndexRequest
from vecgrep.backend.ingestion.adapters import detect_adapter
from vecgrep.backend.ingestion.adapters.chatgpt_export import ChatGPTExportAdapter
from vecgrep.backend.ingestion.adapters.claude_export import ClaudeExportAdapter
from vecgrep.backend.ingestion.adapters.discord_jsonl import DiscordJSONLAdapter
from vecgrep.backend.ingestion.adapters.markdown import MarkdownAdapter
from vecgrep.backend.ingestion.adapters.plaintext import PlaintextAdapter
from vecgrep.backend.ingestion.dates import extract_timestamp
from vecgrep.backend.ingestion.enrich import chunk_enrichment


def test_detects_markdown(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("# hi")
    assert detect_adapter(str(p)) is MarkdownAdapter


def test_detects_plaintext(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hi")
    assert detect_adapter(str(p)) is PlaintextAdapter


def test_discord_jsonl_detected_by_content(tmp_path):
    p = tmp_path / "ch.jsonl"
    p.write_text(json.dumps({"author": "alice", "content": "hi"}) + "\n")
    assert detect_adapter(str(p)) is DiscordJSONLAdapter


def test_discord_jsonl_rejects_non_discord_jsonl(tmp_path):
    p = tmp_path / "metrics.jsonl"
    p.write_text(json.dumps({"metric": "cpu", "value": 0.5}) + "\n")
    # No author/content → not discord. Either falls back to plaintext (yes,
    # .jsonl isn't in plaintext exts) or raises AdapterError. Either is fine
    # — the key invariant is we don't misclassify it as discord.
    assert not DiscordJSONLAdapter.matches(str(p))


def test_claude_export_detected(tmp_path):
    p = tmp_path / "claude.json"
    p.write_text(
        json.dumps(
            [
                {
                    "uuid": "x",
                    "name": "test",
                    "created_at": "2026",
                    "chat_messages": [
                        {"sender": "human", "content": "hi"},
                        {"sender": "assistant", "content": "yes"},
                    ],
                }
            ]
        )
    )
    assert detect_adapter(str(p)) is ClaudeExportAdapter


def test_chatgpt_export_detected(tmp_path):
    p = tmp_path / "chatgpt.json"
    p.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "title": "test",
                    "create_time": 0,
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": ["n1"], "message": None},
                        "n1": {
                            "id": "n1",
                            "parent": "n0",
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["hi"]},
                            },
                        },
                    },
                }
            ]
        )
    )
    assert detect_adapter(str(p)) is ChatGPTExportAdapter


def test_claude_and_chatgpt_dont_collide(tmp_path):
    """Both use .json — make sure schemas keep them separate."""
    claude = tmp_path / "claude.json"
    claude.write_text(
        json.dumps(
            [{"uuid": "x", "chat_messages": [{"sender": "u", "content": "hi"}]}]
        )
    )
    chatgpt = tmp_path / "chatgpt.json"
    chatgpt.write_text(
        json.dumps(
            [
                {
                    "title": "x",
                    "create_time": 0,
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": [], "message": None}
                    },
                }
            ]
        )
    )
    assert ClaudeExportAdapter.matches(str(claude))
    assert not ClaudeExportAdapter.matches(str(chatgpt))
    assert ChatGPTExportAdapter.matches(str(chatgpt))
    assert not ChatGPTExportAdapter.matches(str(claude))


def test_chatgpt_linearizes_main_thread(tmp_path):
    """When the message graph branches (edits / regenerations), we follow
    the first child. Branch siblings are intentionally dropped — they
    represent alternate threads the user didn't pick.
    """
    p = tmp_path / "chatgpt.json"
    p.write_text(
        json.dumps(
            [
                {
                    "id": "c",
                    "title": "branchy",
                    "create_time": 0,
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": ["n1"], "message": None},
                        "n1": {
                            "id": "n1",
                            "parent": "n0",
                            # Two children = a branch. We take the first.
                            "children": ["n2", "n3"],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["q?"]},
                            },
                        },
                        "n2": {
                            "id": "n2",
                            "parent": "n1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {"content_type": "text", "parts": ["main answer"]},
                            },
                        },
                        "n3": {
                            "id": "n3",
                            "parent": "n1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {"content_type": "text", "parts": ["alt regen"]},
                            },
                        },
                    },
                }
            ]
        )
    )
    docs = list(ChatGPTExportAdapter().load(str(p)))
    assert len(docs) == 1
    assert "main answer" in docs[0].text
    assert "alt regen" not in docs[0].text


def test_discord_load_preserves_message_order(tmp_path):
    p = tmp_path / "ch.jsonl"
    p.write_text(
        "\n".join(
            json.dumps({"author": "alice", "content": f"msg{i}"})
            for i in range(3)
        )
    )
    docs = list(DiscordJSONLAdapter().load(str(p)))
    assert len(docs) == 1
    text = docs[0].text
    assert text.index("msg0") < text.index("msg1") < text.index("msg2")


def test_json_file_cache_avoids_repeated_loads(tmp_path, monkeypatch):
    from unittest.mock import patch

    from vecgrep.backend.ingestion.adapters.base import (
        load_json_file,
        try_load_json_file,
    )
    p = tmp_path / "sample.json"
    p.write_text(json.dumps({"key": "val"}))

    # First read parses and caches
    obj1 = try_load_json_file(p)
    assert obj1 == {"key": "val"}

    # Subsequent reads with unmodified file should not call json.loads
    with patch("json.loads") as loads_mock:
        obj2 = try_load_json_file(p)
        assert obj2 == {"key": "val"}
        obj3 = load_json_file(p, str(p))
        assert obj3 == {"key": "val"}
        loads_mock.assert_not_called()


def test_chatgpt_and_claude_export_adapters_reject_non_list_json_root(tmp_path):
    import pytest

    from vecgrep.backend.ingestion.adapters.base import AdapterError

    null_json = tmp_path / "null.json"
    null_json.write_text("null", encoding="utf-8")
    dict_json = tmp_path / "dict.json"
    dict_json.write_text('{"mapping": {}}', encoding="utf-8")

    for adapter in (ChatGPTExportAdapter(), ClaudeExportAdapter()):
        with pytest.raises(AdapterError):
            list(adapter.load(str(null_json)))
        with pytest.raises(AdapterError):
            list(adapter.load(str(dict_json)))

# ── test_index_include_glob ──

def test_include_glob_restricts_directory_walk(svc, tmp_path):
    d = tmp_path / "transcripts"
    d.mkdir()
    # Same conversation, two formats side by side.
    (d / "2026-05-01.md").write_text("The committee held rates steady through Q2.")
    (d / "2026-05-01.jsonl").write_text(
        '{"author": "fed", "content": "The committee held rates steady through Q2."}'
    )
    (d / "2026-05-02.md").write_text("Labor data softened in the spring.")
    (d / "2026-05-02.jsonl").write_text(
        '{"author": "fed", "content": "Labor data softened in the spring."}'
    )

    docs, _unused_chunks, _ = svc.index(str(d), "md_only", include="*.md")
    assert docs == 2, f"expected only the 2 .md files, indexed {docs}"

    # Every indexed source must be a .md — no .jsonl leaked in.
    sources = svc.registry.get("md_only").sources
    assert all(s.endswith(".md") for s in sources), sources
    assert not any(s.endswith(".jsonl") for s in sources)


def test_no_include_indexes_everything(svc, tmp_path):
    d = tmp_path / "mixed"
    d.mkdir()
    (d / "a.md").write_text("markdown content here.")
    (d / "b.jsonl").write_text('{"author": "x", "content": "jsonl content here."}')

    docs, _, _ = svc.index(str(d), "all", include=None)
    assert docs == 2  # both formats indexed when no filter

# ── test_index_chunker_failure ──

class _RaisesOn:
    def __init__(self, inner, suffix: str) -> None:
        self.inner, self.suffix = inner, suffix

    def chunk_doc(self, doc):
        if doc.source_id.endswith(self.suffix):
            raise RecursionError("maximum recursion depth exceeded")
        return self.inner.chunk_doc(doc)


def _repo(tmp_path):
    d = tmp_path / "repo"
    d.mkdir()
    (d / "a.py").write_text("def alpha():\n    return 1\n")
    (d / "b.py").write_text("def beta():\n    return 2\n")
    (d / "c.py").write_text("def gamma():\n    return 3\n")
    return d


def test_a_chunker_failure_skips_that_source_and_reports_it(svc, tmp_path, monkeypatch):
    d = _repo(tmp_path)
    real = svc.chunker("code_symbol")
    monkeypatch.setattr(svc, "chunker", lambda name: _RaisesOn(real, "b.py"))
    monkeypatch.setattr(routes, "_service", lambda: svc)

    from starlette.requests import Request
    request = Request({"type": "http", "client": ("127.0.0.1", 12345), "headers": []})
    out = routes.index(IndexRequest(source=str(d), corpus="code", chunker="code_symbol"), request)

    assert out.docs == 2
    assert len(out.failed) == 1
    assert out.failed[0].startswith(str((d / "b.py").resolve())) and "RecursionError" in out.failed[0]
    corpus = svc.registry.get("code")
    assert sorted(s.rsplit("/", 1)[-1] for s in corpus.sources) == ["a.py", "c.py"]


def test_a_skipped_source_is_tried_again_on_the_next_run(svc, tmp_path, monkeypatch):
    d = _repo(tmp_path)
    real = svc.chunker("code_symbol")
    monkeypatch.setattr(svc, "chunker", lambda name: _RaisesOn(real, "b.py"))
    svc.index(str(d), "code", "code_symbol")

    monkeypatch.setattr(svc, "chunker", lambda name: real)
    failed: list[str] = []
    docs, _, skipped = svc.index(str(d), "code", "code_symbol", failed=failed)

    assert (docs, skipped, failed) == (1, 2, [])

# ── test_enrich ──

ARCHIVER_CHUNK = """**alice** · 21:27
> ok can you queue that
**helper_bot [bot]** · 21:28
> Queued. Also here is a table:
> | col | val |
> |-----|-----|
> | a   | 1   |
**carol** · 21:30
> see https://example.com/thing
"""

CODE_CHUNK = """**bot_a [bot]** · 10:00
> here's the fix:
> ```python
> print("hi")
> ```
"""

PLAIN_CHUNK = "just some prose with no structure at all"


def test_speakers_extracted_in_order_no_dupes():
    meta = chunk_enrichment(ARCHIVER_CHUNK)
    assert meta["speakers"] == ["alice", "helper_bot [bot]",
                                "carol"]


def test_bot_flag_from_bot_marker_not_name_list():
    assert chunk_enrichment(ARCHIVER_CHUNK)["has_bot_speaker"] is True
    assert chunk_enrichment(CODE_CHUNK)["has_bot_speaker"] is True
    solo = chunk_enrichment("**alice** · 09:00\n> hi\n")
    assert solo["has_bot_speaker"] is False


def test_content_shapes():
    meta = chunk_enrichment(ARCHIVER_CHUNK)
    assert meta["has_table"] is True
    assert meta["has_link"] is True
    assert meta["has_code"] is False

    code = chunk_enrichment(CODE_CHUNK)
    assert code["has_code"] is True
    assert code["has_table"] is False
    assert code["has_link"] is False


def test_plain_text_all_negative_no_speakers():
    meta = chunk_enrichment(PLAIN_CHUNK)
    assert meta["speakers"] == []
    assert meta["has_bot_speaker"] is False
    assert meta["has_code"] is False and meta["has_table"] is False
    assert meta["has_link"] is False


def test_pipe_in_prose_is_not_a_table():
    """A stray | in prose (or a single pipe row with no separator) must not
    count — a table needs the |---| separator row."""
    meta = chunk_enrichment("a | b in prose\n| lone row |\n")
    assert meta["has_table"] is False

# ── test_dates ──

def _epoch(iso: str) -> float:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def test_saved_line_iso_with_microseconds_and_tz() -> None:
    """Shared-memory format: 'Saved: 2026-05-18T06:45:21.178768+00:00'."""
    text = "# Memory\n\nName: foo\nSaved: 2026-05-18T06:45:21.178768+00:00\n\nbody"
    ts = extract_timestamp(text)
    assert ts == _epoch("2026-05-18T06:45:21.178768+00:00")


def test_frontmatter_date_only() -> None:
    """transcript frontmatter: 'date: 2026-05-27'."""
    text = "---\nchannel: cl-2\ndate: 2026-05-27\n---\n\nalice: hi"
    ts = extract_timestamp(text)
    assert ts == _epoch("2026-05-27")


def test_labeled_line_wins_over_filename() -> None:
    text = "Saved: 2026-01-02T00:00:00+00:00\nblah"
    ts = extract_timestamp(text, path="/x/2099-12-31.md")
    assert ts == _epoch("2026-01-02T00:00:00+00:00")


def test_filename_date_fallback_when_no_labeled_line() -> None:
    ts = extract_timestamp("just prose, no dates here", path="/logs/2026-05-27.md")
    assert ts == _epoch("2026-05-27")


def test_mtime_fallback(tmp_path) -> None:
    p = tmp_path / "undated.md"
    p.write_text("no date anywhere")
    ts = extract_timestamp("no date anywhere", path=str(p))
    assert ts == p.stat().st_mtime


def test_none_when_no_text_date_and_no_path() -> None:
    assert extract_timestamp("no date, no path") is None


def test_date_deep_in_body_does_not_win() -> None:
    """A date mentioned far down in prose must not be treated as the doc date."""
    body = "\n".join([f"line {i}" for i in range(40)] + ["Saved: 2020-01-01"])
    assert extract_timestamp(body) is None  # past the 15-line head window


def test_never_raises_on_garbage() -> None:
    assert extract_timestamp("Saved: not-a-date\ndate: also-bad") is None


def test_markdown_adapter_populates_timestamp(tmp_path) -> None:
    p = tmp_path / "memory-1.md"
    p.write_text("Name: x\nSaved: 2026-05-18T06:45:21+00:00\n\nbody text here")
    docs = list(MarkdownAdapter().load(str(p)))
    assert len(docs) == 1
    assert docs[0].timestamp == _epoch("2026-05-18T06:45:21+00:00")


def test_redact_secrets_masks_credential_fields_and_preserves_normal_logs() -> None:
    from vecgrep.backend.ingestion.redact import REDACTION_MASK, redact_secrets

    totp_val = "JBSWY3DP" + "EHPK3PXP2345"
    pwd_val = "Tr4d1ng" + "P@ss99!"
    token_val = "sk-" + "proj-" + ("AbCdEf123456" * 3)
    env_name = "SERVICE_" + "API_KEY"
    raw = (
        "$ grep -n AutoRestartTime config.ini\n"
        "AutoRestartTime=11:45 PM\n"
        f"TwsTotpSecret={totp_val}\n"
        f"IbPassword={pwd_val}\n"
        f"{env_name}={token_val}\n"
        f"otpauth://totp/Example:user?secret={totp_val}&issuer=Example\n"
        "TradingMode=live\n"
        "2026-06-01 10:00:00 INFO server ready on port 8080\n"
    )
    masked = redact_secrets(raw)
    assert totp_val not in masked
    assert pwd_val not in masked
    assert token_val not in masked
    assert f"TwsTotpSecret={REDACTION_MASK}" in masked
    assert f"IbPassword={REDACTION_MASK}" in masked
    assert f"{env_name}={REDACTION_MASK}" in masked
    assert f"secret={REDACTION_MASK}&issuer=Example" in masked
    assert "AutoRestartTime=11:45 PM" in masked
    assert "TradingMode=live" in masked
    assert "2026-06-01 10:00:00 INFO server ready on port 8080" in masked


def test_redact_secrets_leaves_placeholders_and_code_expressions_alone() -> None:
    from vecgrep.backend.ingestion.redact import redact_secrets

    env_key = "SERVICE_" + "API_KEY"
    env_pwd = "SERVICE_" + "PASSWORD"
    text = (
        "IbLoginId=edemo\n"
        "IbPassword=demouser\n"
        "TwsTotpSecret=<your_totp_secret>\n"
        "IbPassword=$IB_PASSWORD\n"
        f"{env_key}=${{API_KEY}}\n"
        "TwsTotpSecret=[REDACTED]\n"
        f"{env_pwd}=settings.password\n"
        "Run sk-learn on task-123; status=ok\n"
    )
    assert redact_secrets(text) == text


def test_service_ingestion_redacts_secrets_before_indexing(svc, tmp_path) -> None:
    from vecgrep.backend.ingestion.redact import REDACTION_MASK

    totp_seed = "MZXW6YTBOI" + "23456789ABCD"
    doc_path = tmp_path / "terminal-session.md"
    doc_path.write_text(
        "# Terminal Session\n\n"
        "AutoRestartTime=11:45 PM\n"
        f"TwsTotpSecret={totp_seed}\n"
        "TradingMode=live\n",
        encoding="utf-8",
    )
    svc.index(str(doc_path), "cli-redaction-test")

    secret_hits = svc.search(totp_seed, corpus_name="cli-redaction-test", mode="bm25")
    assert all(totp_seed not in h.chunk for h in secret_hits)

    normal_hits = svc.search("AutoRestartTime", corpus_name="cli-redaction-test", mode="bm25")
    assert normal_hits
    assert any(f"TwsTotpSecret={REDACTION_MASK}" in h.chunk for h in normal_hits)
    assert all(totp_seed not in h.chunk for h in normal_hits)

    source_doc = svc.get_source("cli-redaction-test", str(doc_path))
    assert source_doc is not None
    assert totp_seed not in source_doc["text"]
    assert f"TwsTotpSecret={REDACTION_MASK}" in source_doc["text"]


def test_metadata_masking_preserves_structure_identity_and_opt_out(monkeypatch):
    from vecgrep.backend.ingestion.adapters.base import Document
    from vecgrep.backend.ingestion.redact import REDACTION_MASK, redact_document

    token = "sk-" + "synthetic" * 4
    doc = Document("file/" + token, "", metadata={
        "adapter": "plain", "path": "file/" + token,
        "details": [{"title": token, "TOTP_SEED": "SyntheticSeedValue", "line": 7}],
        "tags": ["quarantine", "misc"],
    })
    safe = redact_document(doc)
    assert safe.source_id == doc.source_id and safe.metadata["path"] == doc.metadata["path"]
    assert safe.metadata["details"] == [{"title": REDACTION_MASK, "TOTP_SEED": REDACTION_MASK, "line": 7}]
    assert safe.metadata["tags"] == ["quarantine", "misc"]
    monkeypatch.setenv("VECGREP_REDACT_SECRETS", "0")
    assert redact_document(doc).metadata["details"][0]["title"] == token


def test_markdown_metadata_is_masked_in_search_discovery_and_context(svc, tmp_path, monkeypatch):
    from vecgrep.backend.ingestion.contextualize import ContextStore
    from vecgrep.backend.ingestion.redact import REDACTION_MASK
    from vecgrep.backend.service import _collection_for

    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "notes")
    title = "sk-" + "synthetic" * 4
    seed = "SyntheticSeedValue"
    path = tmp_path / "notes.md"
    path.write_text(f'---\ntitle: {title}\ntags: ["garden", "{title}"]\n'
                    f'TOTP_SECRET: {seed}\nTOTP_SEED: [{seed}]\n---\norchid AZX12345')
    svc.index(str(path), "notes")
    hit = svc.search("AZX12345", "notes", mode="bm25")[0]
    assert hit.metadata["TOTP_SECRET"] == REDACTION_MASK
    assert hit.metadata["TOTP_SEED"] == [REDACTION_MASK]
    assert hit.metadata["tags"] == ["garden", REDACTION_MASK]
    jobs = ContextStore.default().claim(10)
    assert jobs and json.loads(jobs[0]["payload"])["title"] == REDACTION_MASK
    for data in (hit, svc.filterable_fields("notes"), svc.get_source("notes", str(path)),
                 svc.explorer_source("notes", str(path)), [j["payload"] for j in jobs],
                 list(svc.store.iter_payloads(_collection_for("notes")))):
        assert title not in repr(data)
        assert seed not in repr(data)


def test_secret_fields_cover_continuations_without_masking_routing_fields(tmp_path):
    from vecgrep.backend.ingestion.adapters.base import Document
    from vecgrep.backend.ingestion.redact import redact_document

    seed = "SyntheticSeedValue"
    path = tmp_path / "sample.md"
    label = "PRIVATE KEY"
    for field in (
        f'APP_PRIVATE_KEY: "-----BEGIN {label}-----\n{seed}\n-----END {label}-----"',
        f'TOTP_SEED:\n  - {seed}', f'TOTP_SEED: [\n  "{seed}"\n]',
        f'TOTP_SEED: |\n  {seed}', f'TOTP_SEED: {{value: {seed}}}',
        f'TOTP_SEED:\n  value: {seed}',
    ):
        path.write_text(f'---\n{field}\nstatus: confirmed\n---\nordinary prose')
        doc = redact_document(next(MarkdownAdapter().load(str(path))))
        assert seed not in repr(doc), field
        assert "status: confirmed" in doc.text and "ordinary prose" in doc.text
    channel = "sk-" + "discussion-" * 3 + "help"
    doc = Document("sample", "", metadata={"adapter": "discord_jsonl", "channel": channel})
    assert redact_document(doc).metadata["channel"] == channel
    doc = Document("sample", "", metadata={"adapter": "image", "visual_original": channel})
    assert redact_document(doc).metadata["visual_original"] == channel


def test_export_fallback_titles_do_not_reveal_tokens_or_merge_conversations(svc, tmp_path):
    path = tmp_path / "export.json"
    titles = ["sk-" + "synthetic" * 4 + str(i) for i in range(3)]
    records = [{"name": title, "chat_messages": [{"text": "orchid", "sender": "human"}]}
               for title in titles]
    records[-1]["uuid"] = "stable-id"
    path.write_text(json.dumps(records))
    svc.index(str(path), "export")
    ids = svc.registry.get("export").sources
    assert len(set(ids)) == 3 and f"{path.resolve()}#stable-id" in ids
    for title in titles:
        assert title not in repr(ids)


def test_redact_secrets_prechecks_preserve_all_credential_shapes():
    """Fast-path prechecks in redact_secrets must catch every token, URI, named, and env secret shape."""
    from vecgrep.backend.ingestion.redact import REDACTION_MASK, redact_secrets

    prose = "Ordinary sentence without any secrets or separators."
    assert redact_secrets(prose) == prose

    samples = [
        "token sk-" + "a1b2c3d4e5" * 3,
        "ghp_" + "A1b2C3d4E5" * 3,
        "AIza" + "0123456789abcdefghijABCDEFGHIJ01234",
        "AKIA" + "0123456789ABCDEF",
        "xox" + "b-1234567890-abcdef",
        "otpauth://totp/App:user?sec" + "ret=JBSWY3DPEHPK3PXP&issuer=App",
        "TotpSec" + "ret: RealSecretVal99",
        "MY_CUSTOM_API_" + "KEY=real_api_key_value_99",
        "-----BEGIN " + "PRIVATE KEY-----\nSECRET_BODY\n-----END " + "PRIVATE KEY-----",
    ]
    for s in samples:
        redacted = redact_secrets(s)
        assert REDACTION_MASK in redacted, f"Missed redaction for: {s}"
        assert "RealSecretVal99" not in redacted
        assert "real_api_key_value_99" not in redacted
        assert "JBSWY3DPEHPK3PXP" not in redacted
        assert "SECRET_BODY" not in redacted


def test_redact_secrets_masks_quoted_spaces_and_unquoted_delimiters_without_prose_false_positives():
    from vecgrep.backend.ingestion.redact import REDACTION_MASK, redact_secrets

    ib_pwd = "Ib" + "Password"
    totp_key = "Totp" + "Secret"
    env_pwd = "SERVICE_" + "PASSWORD"
    env_key = "SERVICE_" + "API_KEY"
    raw = (
        f'{ib_pwd}="my real password"\n'
        f"{totp_key}='my secret seed'\n"
        f'{env_pwd}="pass with; semi, and space"\n'
        f"{ib_pwd}=alpha,bravo\n"
        f"{ib_pwd}=charlie;delta\n"
        f"{ib_pwd}=epsilon\\foxtrot\n"
        f"{env_key}=golf,hotel;india\\juliet\n"
        f"export {env_pwd}=kilo1234; echo done\n"
    )
    masked = redact_secrets(raw)
    for leaked in (
        "my real password", "my secret seed", "pass with", "semi",
        "alpha", "bravo", "charlie", "delta", "epsilon", "foxtrot",
        "golf", "hotel", "india", "juliet", "kilo1234",
    ):
        assert leaked not in masked, f"Leaked {leaked!r} in:\n{masked}"
    assert f'{ib_pwd}="{REDACTION_MASK}"' in masked
    assert f"{totp_key}='{REDACTION_MASK}'" in masked
    assert f'{env_pwd}="{REDACTION_MASK}"' in masked
    assert f"export {env_pwd}={REDACTION_MASK}; echo done" in masked

    # Ordinary code expressions and placeholders with trailing delimiters stay untouched.
    safe_code = (
        f"login({ib_pwd}=settings.password, user=u)\n"
        f"{env_pwd}=settings.password;\n"
        f'{ib_pwd}="edemo"\n'
        f"{totp_key}='<your_totp_secret>'\n"
        "The password policy requires a phrase, not a single word; rotate quarterly.\n"
    )
    assert redact_secrets(safe_code) == safe_code


def test_redact_document_masks_unclosed_markdown_frontmatter_through_eof():
    from vecgrep.backend.ingestion.adapters.base import Document
    from vecgrep.backend.ingestion.redact import REDACTION_MASK, redact_document

    ib_pwd = "Ib" + "Password"
    seed = "SyntheticSeedUnclosed99"
    pwd = "my unclosed secret phrase"
    raw = (
        "---\n"
        f"TOTP_SEED:\n  - {seed}\n"
        f"{ib_pwd}: {pwd}\n"
        "status: active\n\n"
        "Ordinary paragraph after unclosed frontmatter.\n"
    )
    doc = Document("unclosed.md", raw, metadata={"adapter": "markdown", "path": "unclosed.md"})
    safe = redact_document(doc)
    assert seed not in safe.text
    assert pwd not in safe.text
    assert f"TOTP_SEED: {REDACTION_MASK}" in safe.text
    assert f"{ib_pwd}: {REDACTION_MASK}" in safe.text
    assert "status: active" in safe.text
    assert "Ordinary paragraph after unclosed frontmatter." in safe.text
