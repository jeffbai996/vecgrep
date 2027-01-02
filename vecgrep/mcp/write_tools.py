"""MCP proposal, direct-write, temp-corpus, and retire/unretire tool handlers."""
from __future__ import annotations

import json
import os as _os
import sys
from typing import Any

from ..backend.write.confirm import _index_corpus_file


def _server_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    return getattr(mod, name, default) if mod is not None else default


def _get_svc() -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    if mod is None:
        from . import server as mod
    return mod._svc()


def _call_require_remote_scope(required: str) -> str | None:
    mod = sys.modules.get("vecgrep.mcp.server")
    if mod is None:
        from . import server as mod
    return mod._require_remote_scope(required)


# Where an agent's proposals land when it doesn't name a corpus. A dedicated
# corpus for agent-contributed entries keeps them separate from human-authored
# and ingested corpora. Override with VECGREP_DEFAULT_PROPOSE_CORPUS.
DEFAULT_PROPOSE_CORPUS = _os.environ.get(
    "VECGREP_DEFAULT_PROPOSE_CORPUS", "claude-ai")


def _allowed_propose_corpora() -> set[str]:
    """The corpora an agent is permitted to propose into. DEFAULT-DENY: only the
    dedicated propose corpus is allowed unless the operator explicitly widens the
    set via VECGREP_PROPOSE_ALLOWED_CORPORA (comma-separated). This is the wall
    that keeps an agent -- or a prompt injection in the untrusted content it
    ingested -- from landing a proposal in a shared/human corpus that a confirm
    would then publish. The default corpus is always allowed."""
    raw = _os.environ.get("VECGREP_PROPOSE_ALLOWED_CORPORA", "").strip()
    allowed = {c.strip() for c in raw.split(",") if c.strip()}
    allowed.add(_server_attr("DEFAULT_PROPOSE_CORPUS", DEFAULT_PROPOSE_CORPUS))
    return allowed


# Cap on a single proposal's content. Without it an oversized blob is accepted,
# then OOMs/times-out the embed at confirm time AFTER the file is already on disk
# (a ghost entry). Reject it up front. Override with VECGREP_MAX_PROPOSAL_BYTES.
MAX_PROPOSAL_CONTENT_BYTES = int(
    _os.environ.get("VECGREP_MAX_PROPOSAL_BYTES", str(1_000_000)))

# How much of the rendered proposal to echo back for review. Long enough to see
# the whole of a normal entry (the old 500 cap hid the body of anything real).
PROPOSE_PREVIEW_CHARS = int(
    _os.environ.get("VECGREP_PROPOSE_PREVIEW_CHARS", str(4000)))


def _write_dir(corpus: str):
    from ..backend.config import get_settings
    return get_settings().home / "write" / corpus


def _corpus_doc_dir(corpus: str, doc_id: str | None = None):
    """Where THIS corpus's doc files physically live — for the propose
    existence/id checks. A native agent-write corpus (claude-ai, scratch) keeps
    its docs under the write dir. A MIRROR corpus's docs live wherever its
    sources were ingested from (e.g. a dump dir); resolve that from the registry
    so an edit/delete of an existing mirror doc validates against real files,
    not the empty write dir. Generic — derived from the corpus's own sources, no
    per-corpus hardcoding. Falls back to the write dir when there are no sources
    (a brand-new write-only corpus)."""
    from pathlib import Path
    wd = _server_attr("_write_dir", _write_dir)(corpus)
    if doc_id and (wd / f"{doc_id}.md").is_file():
        return wd
    try:
        for c in _get_svc().list_corpora():
            if c.name == corpus and getattr(c, "sources", None):
                if doc_id:
                    for src in c.sources:
                        d = Path(src).parent
                        if d.is_dir() and (d / f"{doc_id}.md").is_file():
                            return d
                d = Path(c.sources[0]).parent
                if d.is_dir():
                    return d
    except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
        pass
    return wd


def _pending_store():
    from ..backend.config import get_settings
    from ..backend.write import confirm as _C
    return _C.ProposalStore(get_settings().home / "write" / "_pending")


def _doc_body(corpus: str, doc_id: str) -> str | None:
    """The current BODY (content minus frontmatter) of an existing doc, or None
    if it isn't on disk. Used by propose_edit's patch mode to str-replace the
    body without the caller re-sending it. Reads from where the corpus's docs
    physically live (same resolver the edit existence-check uses)."""
    from ..backend.ingestion.adapters.markdown import parse_frontmatter
    from ..backend.write import proposal as _P

    # Patch and metadata-only modes read before Proposal construction, so they
    # must enforce the same ID and corpus boundary here. Reuse the direct-edit
    # target resolver to reject traversal, absolute paths, and symlink aliases;
    # the no-follow open closes the check-to-read race at the final component.
    _P.validate_edit_id(doc_id)
    try:
        path = _server_attr("_direct_edit_target", _direct_edit_target)(_server_attr("_corpus_doc_dir", _corpus_doc_dir)(corpus, doc_id), doc_id)
        text = _server_attr("_read_nofollow", _read_nofollow)(path)
    except FileNotFoundError:
        return None
    # Strip a leading frontmatter block the same way parse_frontmatter detects
    # one, so the patch operates on body only (propose() carries the existing
    # frontmatter forward on render). No frontmatter → the whole file is body.
    if text.startswith("---") and parse_frontmatter(text):
        end = text[3:].find("\n---")
        if end != -1:
            after = text[3 + end + 4:]        # past the closing '---'
            after = after.split("\n", 1)[1] if "\n" in after else ""
            return after.strip("\n")
    return text.strip("\n")


def _apply_patch(body: str, old_str: str, new_str: str) -> str:
    """Strict single-occurrence str-replace (mirrors the str_replace contract:
    a non-unique match is a hard error, never a silent wrong-edit). Raises
    ValueError on 0 or >1 matches."""
    n = body.count(old_str)
    if n == 0:
        raise ValueError("old_str not found in the doc body")
    if n > 1:
        raise ValueError(
            f"old_str not unique ({n} matches) — add surrounding context so it "
            f"identifies exactly one location")
    return body.replace(old_str, new_str, 1)


def _finalize_proposal(
    pr, corpus: str, status_action: str, prefix: dict[str, Any] | None = None, **extra: Any
) -> str:
    """Persist a pending proposal, fire the operator hook, and render its JSON reply."""
    _server_attr("_pending_store", _pending_store)().put(pr)
    preview_chars = _server_attr('PROPOSE_PREVIEW_CHARS', PROPOSE_PREVIEW_CHARS)
    preview = (
        pr.rendered
        if len(pr.rendered) <= preview_chars
        else pr.rendered[:preview_chars] + "\n... (truncated)"
    )
    result: dict[str, Any] = {
        **(prefix or {}),
        "proposal_id": pr.proposal_id,
        "doc_id": pr.doc_id,
        **extra,
        "corpus": corpus,
        "status": f"pending — a human must run `vecgrep confirm {pr.proposal_id}` to {status_action}",
        "preview": preview,
    }
    _server_attr("_fire_propose_hook", _fire_propose_hook)(pr)
    return json.dumps(result)


def _run_propose(corpus: str, content: str | None, edit_id: str | None = None,
                 source_kind: str | None = None, tags: list[str] | None = None,
                 origin: str = "bot-suggested",
                 old_str: str | None = None, new_str: str | None = None) -> str:
    """PROPOSE an entry (or edit) — WRITES NOTHING. Stores a pending proposal a
    human confirms later (`vecgrep confirm <id>`).

    This is the MCP-facing path: an agent (claude.ai) ingests untrusted content,
    so a direct write would be a prompt-injection → memory-poisoning vector. A
    proposal is inert until a human reviews + confirms it off-protocol. origin
    is 'bot-suggested' here (the wall: bots propose, humans authorize). Returns
    JSON {proposal_id, doc_id, is_edit, preview} or {error}.

    PATCH mode (edit only): pass old_str + new_str INSTEAD of content to fix one
    span without re-sending the whole body. The current body is loaded, the
    single unique occurrence of old_str is replaced, and the result flows
    through this exact same path (same corpus gate, size cap, proposal, confirm
    step). Body-only; frontmatter is preserved. A non-unique old_str is a hard
    error, never a silent mis-edit."""
    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.write import proposal as _P

    denied = _call_require_remote_scope("propose")
    if denied:
        return denied

    # Enforce the wall at the TOOL boundary, BEFORE creating any directory or
    # pending proposal: the corpus must be agent-writable, and the content must
    # be within the size cap. A rejected proposal leaves nothing on disk.
    allowed = _server_attr("_allowed_propose_corpora", _allowed_propose_corpora)()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}. An operator widens this with "
            f"VECGREP_PROPOSE_ALLOWED_CORPORA. This guard keeps an agent from "
            f"landing a proposal in a shared corpus.")})

    def _load_existing_body(verb: str) -> tuple[str | None, str | None]:
        assert edit_id is not None
        try:
            existing = _server_attr("_doc_body", _doc_body)(corpus, edit_id)
        except AdapterError as exc:
            return None, json.dumps({"error": f"invalid frontmatter: {exc}"})
        except (OSError, ValueError) as exc:
            return None, json.dumps({"error": str(exc)})
        if existing is None:
            return None, json.dumps({"error": (
                f"doc {edit_id!r} not found in corpus {corpus!r} — can't {verb} "
                f"a doc that doesn't exist.")})
        return existing, None

    # Patch mode: old_str/new_str (edit only, mutually exclusive with content).
    # Resolve `content` to the patched body here, then fall through to the exact
    # same proposal path a full edit takes — no forked approval logic.
    meta_only = False
    is_patch = old_str is not None or new_str is not None
    if is_patch:
        if content is not None:
            return json.dumps({"error": (
                "pass EITHER content (full overwrite) OR old_str+new_str "
                "(surgical patch), not both.")})
        if not edit_id:
            return json.dumps({"error": "patch mode (old_str/new_str) requires "
                                        "an edit target (doc_id)."})
        if old_str is None or new_str is None:
            return json.dumps({"error": "patch mode needs both old_str and "
                                        "new_str."})
        body, err = _load_existing_body("patch")
        if err:
            return err
        assert body is not None
        try:
            content = _server_attr("_apply_patch", _apply_patch)(body, old_str, new_str)
        except ValueError as e:
            return json.dumps({"error": str(e)})
    elif content is None:
        # META-ONLY mode: no content, no patch — but tags/source_kind present.
        # The doc's current body is reused untouched; only frontmatter changes.
        if not (tags or source_kind):
            return json.dumps({"error": "propose needs content (or old_str/"
                                        "new_str for a patch, or tags/"
                                        "source_kind for a meta-only edit)."})
        if not edit_id:
            return json.dumps({"error": "a meta-only edit (tags/source_kind "
                                        "without content) requires an edit "
                                        "target (doc_id)."})
        body, err = _load_existing_body("retag")
        if err:
            return err
        assert body is not None
        content = body
        meta_only = True

    n_bytes = len(content.encode("utf-8"))
    max_bytes = _server_attr('MAX_PROPOSAL_CONTENT_BYTES', MAX_PROPOSAL_CONTENT_BYTES)
    if n_bytes > max_bytes:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {max_bytes}"
            f"-byte proposal cap. Split it into smaller entries.")})

    # An EDIT validates its target against where the corpus's docs actually live
    # (a mirror corpus keeps them in its source dir, not the write dir); a NEW
    # write picks its next id from the write dir.
    corpus_dir = (
        _server_attr("_corpus_doc_dir", _corpus_doc_dir)(corpus, edit_id)
        if edit_id
        else _server_attr("_write_dir", _write_dir)(corpus)
    )
    corpus_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        corpus_dir.chmod(0o700)
    except OSError:
        pass
    meta: dict[str, Any] = {"origin": origin}
    if source_kind:
        meta["source_kind"] = source_kind
    if tags:
        meta["tags"] = list(tags)
    if meta_only:
        # Internal routing marker: render_doc's whitelist keeps it out of the
        # written file; the writethrough payload's meta carries it upstream.
        meta["meta_only"] = True
    try:
        pr = _P.propose(corpus, content, corpus_dir, meta=meta, edit_id=edit_id)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    from ..backend.write.change_diff import change_diff
    previous = (
        body
        if is_patch
        else (_server_attr("_doc_body", _doc_body)(corpus, edit_id) or "")
        if edit_id
        else ""
    )
    return _server_attr("_finalize_proposal", _finalize_proposal)(
        pr,
        corpus,
        "write it",
        prefix={**change_diff(previous, content), "line_number_scope": "body"},
        is_edit=pr.is_edit,
    )


def _run_propose_delete(corpus: str, delete_id: str,
                        origin: str = "bot-suggested") -> str:
    """PROPOSE a deletion — REMOVES NOTHING. Stores a pending delete-proposal a
    human confirms later (`vecgrep confirm <id>`). Same default-deny corpus wall
    as _run_propose: an agent can only propose deletes in an agent-writable
    corpus, and nothing is removed until a human authorizes it off-protocol."""
    from ..backend.write import proposal as _P

    denied = _call_require_remote_scope("propose")
    if denied:
        return denied

    allowed = _server_attr("_allowed_propose_corpora", _allowed_propose_corpora)()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}. An operator widens this with "
            f"VECGREP_PROPOSE_ALLOWED_CORPORA. This guard keeps an agent from "
            f"proposing a delete in a shared corpus.")})
    corpus_dir = _server_attr("_corpus_doc_dir", _corpus_doc_dir)(corpus, delete_id)  # validate against real doc location
    try:
        pr = _P.propose_delete(corpus, delete_id, corpus_dir,
                               meta={"origin": origin})
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    return _server_attr("_finalize_proposal", _finalize_proposal)(pr, corpus, "delete it", is_delete=True)


def _run_propose_merge(corpus: str, doc_ids: list, content: str,
                       tags: list | None = None) -> str:
    """PROPOSE merging N docs into doc_ids[0] — WRITES NOTHING. Same wall as
    the other propose tools: allowlisted corpus, size cap, human confirm."""
    from ..backend.write import proposal as _P

    denied = _call_require_remote_scope("propose")
    if denied:
        return denied

    allowed = _server_attr("_allowed_propose_corpora", _allowed_propose_corpora)()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}.")})
    if not content or not content.strip():
        return json.dumps({"error": "merge needs the canonical merged content "
                                    "— no auto-concat; a human reviews a real "
                                    "synthesis."})
    n_bytes = len(content.encode("utf-8"))
    max_bytes = _server_attr('MAX_PROPOSAL_CONTENT_BYTES', MAX_PROPOSAL_CONTENT_BYTES)
    if n_bytes > max_bytes:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {max_bytes}"
            f"-byte proposal cap.")})
    corpus_dir = _server_attr("_corpus_doc_dir", _corpus_doc_dir)(corpus)
    meta: dict[str, Any] = {"origin": "bot-suggested"}
    if tags:
        meta["tags"] = list(tags)
    try:
        pr = _P.propose_merge(corpus, list(doc_ids), content, corpus_dir,
                              meta=meta)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    return _server_attr("_finalize_proposal", _finalize_proposal)(pr, corpus, "merge", absorbs=pr.merge_absorbs)


# ── Direct write: the ONE unconfirmed write surface ──────────────────────────
# Everything above is propose-only for a reason (an agent ingesting untrusted
# content must not be able to write). This is the operator's deliberate exception
# for the opposite case: the operator themselves saying "save this", where a
# confirm tap per note is pure friction. It is narrow by construction --
# single corpus, append-only, capped -- so the worst case is junk docs in one
# searchable corpus, never a mutation of anything else.
# Read at CALL time, not import time: the MCP server is long-lived, so an
# operator changing a cap should take effect on service restart without a code
# change -- and import-time capture would also make these untestable.
def _direct_write_max_bytes() -> int:
    return int(_os.environ.get("VECGREP_DIRECT_WRITE_MAX_BYTES", str(256_000)))


def _direct_write_max_per_hour() -> int:
    return int(_os.environ.get("VECGREP_DIRECT_WRITE_MAX_PER_HOUR", str(60)))


def _direct_write_corpus() -> str | None:
    """The single corpus direct writes land in, or None (feature off).

    DEFAULT-OFF: vecgrep is public OSS, so a fresh clone must expose no
    unconfirmed write path at all. The operator opts in per-deployment."""
    return _os.environ.get("VECGREP_DIRECT_WRITE_CORPUS", "").strip() or None


def _direct_write_rate_ok(corpus_dir) -> bool:
    """True if fewer than the hourly cap of direct writes exist in the last hour.

    Counts mtimes in the corpus dir rather than keeping a counter file -- the docs
    ARE the ledger, so the cap survives a restart and can't drift out of sync.
    Runaway-loop protection only; a human note-taker never approaches it."""
    import time as _t
    if not corpus_dir.exists():
        return True
    cutoff = _t.time() - 3600
    recent = sum(1 for p in corpus_dir.glob("*.md")
                 if p.stat().st_mtime >= cutoff)
    return recent < _server_attr("_direct_write_max_per_hour", _direct_write_max_per_hour)()


def _run_direct_write(content: str, source_kind: str | None = None,
                      tags: list[str] | None = None,
                      title: str | None = None) -> str:
    """WRITE an entry immediately, no human confirm, into the ONE corpus the
    operator designated via VECGREP_DIRECT_WRITE_CORPUS.

    NOTE THE SIGNATURE: there is deliberately no `corpus` parameter, and no
    edit/delete/patch target. A blocked parameter can be argued around by a
    determined caller; an absent one cannot be expressed at all. So this tool
    can only ever append to one corpus, and can never modify or remove anything.

    Everything else stays propose-only (see _run_propose): for any other corpus,
    an agent proposes and a human confirms. This path exists because the operator
    is the one asking -- 'save this note' -- not because writes became safe.

    Stamped `origin: agent-direct` so an audit can always tell an unreviewed
    write from a human-confirmed one."""

    denied = _call_require_remote_scope("propose")
    if denied:
        return denied

    corpus = _server_attr("_direct_write_corpus", _direct_write_corpus)()
    if not corpus:
        return json.dumps({"error": (
            "direct write is not enabled. An operator enables it for exactly one "
            "corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. Use propose_write "
            "instead — it works for any agent-writable corpus and lands after a "
            "human confirm.")})

    conflict = _server_attr("_temp_corpus_conflict", _temp_corpus_conflict)(corpus)
    if conflict:
        return conflict

    # A write-through routes a CONFIRMED op into an upstream store of record.
    # Pairing that with an unconfirmed write would let an agent mutate that
    # upstream with no human in the loop -- exactly the wall this whole module
    # exists to hold. Refuse before touching anything.
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so an "
            f"unconfirmed write would mutate an upstream store with no human "
            f"review. Direct write refuses such a corpus. Point "
            f"VECGREP_DIRECT_WRITE_CORPUS at a plain local corpus, or use "
            f"propose_write for this one.")})

    if not content or not content.strip():
        return json.dumps({"error": "direct write needs non-empty content."})

    n_bytes = len(content.encode("utf-8"))
    max_bytes = _server_attr("_direct_write_max_bytes", _direct_write_max_bytes)()
    if n_bytes > max_bytes:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {max_bytes}-byte "
            f"direct-write cap. Split it, or use propose_write for a large entry.")})

    return _server_attr("_commit_direct_write", _commit_direct_write)(
        corpus, content, title, source_kind, tags
    )


def _commit_direct_write(corpus: str, content: str, title: str | None,
                         source_kind: str | None, tags: list[str] | None,
                         extra_meta: dict | None = None) -> str:
    """Commit file creation + indexing under the corpus admission lock."""
    from ..backend.write import proposal as _P
    svc = _get_svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)
        corpus_dir = _server_attr("_write_dir", _write_dir)(corpus)
        if not _server_attr("_direct_write_rate_ok", _direct_write_rate_ok)(corpus_dir):
            max_per_hour = _server_attr("_direct_write_max_per_hour", _direct_write_max_per_hour)()
            return json.dumps({"error": (
                f"rate cap reached ({max_per_hour} direct writes/hour "
                f"for {corpus!r}). This is runaway-loop protection; wait, or raise "
                f"VECGREP_DIRECT_WRITE_MAX_PER_HOUR.")})

        from datetime import datetime as _datetime
        from datetime import timezone as _timezone

        corpus_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            corpus_dir.chmod(0o700)
        except OSError:
            pass
        doc_id = _P.next_doc_id(corpus_dir, corpus)
        meta: dict[str, Any] = {
            "origin": "agent-direct",
            "status": "active",
            "tier": "normal",
            "corpus": corpus,
            "created_at": _datetime.now(_timezone.utc).isoformat(timespec="seconds"),
        }
        if title:
            meta["title"] = title
        if source_kind:
            meta["source_kind"] = source_kind
        if tags:
            meta["tags"] = list(tags)
        meta.update(extra_meta or {})
        try:
            _P._validate_meta(meta)
            rendered = _P.render_doc(doc_id, content, meta)
        except _P.ProposalError as e:
            return json.dumps({"error": str(e)})
        target = corpus_dir / f"{doc_id}.md"
        _server_attr("_atomic_write_private", _atomic_write_private)(target, rendered)

        # Embed immediately so the entry is searchable now -- the whole point is
        # "save this and be able to find it". Same incremental single-file index
        # the confirm path uses. The service lock is re-entrant here.
        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - never lose the write over an embed
            index_note = (f" (not yet searchable: {e}; "
                          f"`vecgrep index` will reconcile)")

        return json.dumps({
            "committed": True, "doc_id": doc_id, "corpus": corpus,
            "path": str(target),
            "status": f"written and indexed{index_note}",
        })


def _temp_corpus_conflict(corpus: str) -> str | None:
    """Refuse a direct write/edit into the temp corpus: those paths carry no
    expiry, and every temp doc must have one. Use write_temp there."""
    from ..backend.write.temp import temp_corpus
    if corpus == temp_corpus():
        return json.dumps({"error": (
            f"corpus {corpus!r} is the temp corpus, where every doc needs an "
            f"expiry. Use write_temp, or point VECGREP_DIRECT_WRITE_CORPUS at "
            f"a different corpus.")})
    return None


# ── Temp corpus: direct writes that expire ───────────────────────────────────
# Same unconfirmed, single-corpus, capped shape as `write`, aimed at the
# operator-designated temp corpus (VECGREP_TEMP_CORPUS). The one difference is
# the required expiry; see backend/write/temp.py for the contract.
def _temp_preflight(corpus: str | None) -> str | None:
    denied = _call_require_remote_scope("propose")
    if denied:
        return denied
    if not corpus:
        return json.dumps({"error": (
            "temp writes are not enabled. An operator enables them for one "
            "corpus with VECGREP_TEMP_CORPUS=<corpus>.")})
    if corpus == _server_attr("_direct_write_corpus", _direct_write_corpus)():
        return json.dumps({"error": (
            f"corpus {corpus!r} is set as both the temp corpus and the direct "
            f"write corpus. Give VECGREP_TEMP_CORPUS its own corpus.")})
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured; the temp "
            f"corpus must be a plain local corpus.")})
    return None


def _run_temp_write(content: str, expires: str | None,
                    until: str | None = None, title: str | None = None,
                    tags: list[str] | None = None) -> str:
    """WRITE a doc into the temp corpus with a required expiry, no confirm.

    Sweeps the corpus's expired docs first, so the corpus stays small without
    a separate timer."""
    from ..backend.write import temp as _T
    from ..backend.write.proposal import ProposalError

    corpus = _T.temp_corpus()
    refused = _server_attr("_temp_preflight", _temp_preflight)(corpus)
    if refused:
        return refused
    assert corpus is not None
    if not content or not content.strip():
        return json.dumps({"error": "write_temp needs non-empty content."})
    n_bytes = len(content.encode("utf-8"))
    max_bytes = _server_attr("_direct_write_max_bytes", _direct_write_max_bytes)()
    if n_bytes > max_bytes:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {max_bytes}-byte "
            f"cap. Split it.")})
    try:
        at = _T.parse_expiry(expires)
    except ProposalError as e:
        return json.dumps({"error": str(e)})

    extra = {"expires_at": at.isoformat()}
    if until and until.strip():
        extra["until"] = until.strip()
    swept = _T.sweep_expired(_get_svc(), _server_attr("_write_dir", _write_dir)(corpus))
    result = json.loads(_server_attr("_commit_direct_write", _commit_direct_write)(
        corpus, content, title, None, tags, extra_meta=extra))
    if "error" in result:
        return json.dumps(result)
    result.update({"expires_at": extra["expires_at"],
                   "expires_in": _T.time_left(extra), "swept": len(swept)})
    return json.dumps(result)


def _run_temp_renew(doc_id: str, expires: str | None) -> str:
    """Move a temp doc's expiry to a new time (from now, under the same cap)."""
    import errno

    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.ingestion.adapters.markdown import parse_frontmatter
    from ..backend.write import proposal as _P
    from ..backend.write import temp as _T

    corpus = _T.temp_corpus()
    refused = _server_attr("_temp_preflight", _temp_preflight)(corpus)
    if refused:
        return refused
    assert corpus is not None
    # The id regex admits only one path-safe token, so no traversal out of
    # the temp corpus's own directory.
    if not _P._ID_RE.fullmatch(doc_id or ""):
        return json.dumps({"error": f"{doc_id!r} is not a doc id."})
    try:
        at = _T.parse_expiry(expires)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})

    svc = _get_svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)
        try:
            target = _server_attr("_direct_edit_target", _direct_edit_target)(_server_attr("_write_dir", _write_dir)(corpus), doc_id)
            text = _server_attr("_read_nofollow", _read_nofollow)(target)
        except (OSError, ValueError) as exc:
            if getattr(exc, "errno", None) == errno.ENOENT:
                return json.dumps({"error": f"{doc_id!r} not found in the temp corpus."})
            return json.dumps({
                "error": f"{doc_id!r} is not an editable file in the temp corpus: {exc}"
            })
        try:
            meta = dict(parse_frontmatter(text) or {})
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        meta["expires_at"] = at.isoformat()
        try:
            rendered = _P.render_doc(doc_id, _P._body_of(text), meta)
        except _P.ProposalError as e:
            return json.dumps({"error": str(e)})
        _server_attr("_atomic_write_private", _atomic_write_private)(target, rendered)
        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - the file is the source of truth
            index_note = f" (index not refreshed: {e}; `vecgrep index` will reconcile)"
    return json.dumps({
        "renewed": True, "doc_id": doc_id, "corpus": corpus,
        "expires_at": meta["expires_at"],
        "expires_in": _T.time_left(meta), "status": f"renewed{index_note}",
    })


def _run_direct_edit(doc_id: str, content: str | None = None,
                     old_str: str | None = None,
                     new_str: str | None = None, change_summary: str | None = None) -> str:
    """EDIT an existing entry immediately, no human confirm, in the ONE corpus the
    operator designated. Counterpart to propose_edit.

    Two modes, same as propose_edit: `content` replaces the whole body, or
    old_str + new_str patches one unique span.

    An edit is more dangerous than an append -- an append is noise, an overwrite
    DESTROYS. So this path keeps two guards the write path doesn't need:
      1. a `.bak` of the previous file before every edit, so an unreviewed
         overwrite is always recoverable
      2. `tier: protected` docs are refused outright (human-only, even here)

    Deletes are deliberately absent: propose_delete stays the only route, for
    every corpus. Losing an entry should always cross a human."""

    if change_summary is not None and (not isinstance(change_summary,str) or not change_summary.strip() or len(change_summary)>300 or '\n' in change_summary):
        return json.dumps({"error":"change_summary must be one plain-language sentence up to 300 characters"})
    denied = _call_require_remote_scope("propose")
    if denied:
        return denied

    corpus = _server_attr("_direct_write_corpus", _direct_write_corpus)()
    if not corpus:
        return json.dumps({"error": (
            "direct edit is not enabled. An operator enables it for exactly one "
            "corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. Use propose_edit "
            "instead — it works for any agent-writable corpus and lands after a "
            "human confirm.")})

    conflict = _server_attr("_temp_corpus_conflict", _temp_corpus_conflict)(corpus)
    if conflict:
        return conflict

    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so an "
            f"unconfirmed edit would mutate an upstream store with no human "
            f"review. Direct edit refuses such a corpus; use propose_edit.")})

    is_patch = old_str is not None or new_str is not None
    if is_patch and content is not None:
        return json.dumps({"error": (
            "pass EITHER content (full overwrite) OR old_str+new_str "
            "(surgical patch), not both.")})
    if is_patch and (old_str is None or new_str is None):
        return json.dumps({"error": "patch mode needs both old_str and new_str."})
    if not is_patch and content is None:
        return json.dumps({"error": (
            "direct edit needs content (or old_str/new_str for a patch).")})

    result = json.loads(
        _server_attr("_commit_direct_edit", _commit_direct_edit)(
            corpus, doc_id, content, old_str, new_str, is_patch
        )
    )
    if result.get('committed') and change_summary:result['change_summary']=change_summary.strip()
    return json.dumps(result)


def _commit_direct_edit(corpus: str, doc_id: str, content: str | None,
                        old_str: str | None, new_str: str | None,
                        is_patch: bool) -> str:
    """Commit backup + local edit + re-index as one admitted mutation."""
    from ..backend.write import proposal as _P
    svc = _get_svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)

        # Validate the id before touching the filesystem, reject file symlinks,
        # and resolve containment against the canonical corpus directory. The
        # old lexical join accepted ../../ paths and followed symlinks.
        try:
            target = _server_attr("_direct_edit_target", _direct_edit_target)(_server_attr("_write_dir", _write_dir)(corpus), doc_id)
            on_disk = _server_attr("_read_nofollow", _read_nofollow)(target)
        except (OSError, ValueError) as exc:
            import errno
            reason = "not found" if getattr(exc, "errno", None) == errno.ENOENT else str(exc)
            return json.dumps({"error": (
                f"doc {doc_id!r} is not an editable file in corpus {corpus!r}: "
                f"{reason}. (Nothing was changed.)")})
        from ..backend.ingestion.adapters.base import AdapterError
        from ..backend.ingestion.adapters.markdown import parse_frontmatter
        try:
            meta = dict(parse_frontmatter(on_disk) or {})
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        if meta.get("tier") == "protected":
            return json.dumps({"error": (
                f"{doc_id} is tier: protected — human-only. Use propose_edit so a "
                f"human confirms it with the exact-id ack.")})

        body = on_disk
        if body.startswith("---") and meta:
            end = body[3:].find("\n---")
            if end != -1:
                body = body[3 + end + 4:]
                body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.strip("\n")

        if is_patch:
            if old_str is None or new_str is None:
                return json.dumps({"error": "patch mode needs both old_str and new_str."})
            try:
                new_body = _server_attr("_apply_patch", _apply_patch)(body, old_str, new_str)
            except ValueError as e:
                return json.dumps({"error": str(e)})
        else:
            if content is None:
                return json.dumps({"error": "direct edit needs content."})
            new_body = content

        n_bytes = len(new_body.encode("utf-8"))
        max_bytes = _server_attr("_direct_write_max_bytes", _direct_write_max_bytes)()
        if n_bytes > max_bytes:
            return json.dumps({"error": (
                f"result is {n_bytes} bytes, over the {max_bytes}-byte "
                f"direct-write cap.")})

        # Preserve the existing frontmatter, swap only the body, and record that
        # an unreviewed edit touched it (and when) for audit. Render before the
        # backup so invalid legacy metadata leaves no mutation or backup debris.
        meta.update({"corpus": corpus, "origin": "agent-direct"})
        from datetime import datetime as _datetime
        from datetime import timezone as _timezone
        meta["edited_at"] = _datetime.now(_timezone.utc).isoformat(timespec="seconds")
        try:
            rendered = _P.render_doc(doc_id, new_body, meta)
        except _P.ProposalError as exc:
            return json.dumps({"error": str(exc)})

        # Back up BEFORE mutating: this write had no human review, so the
        # previous body must stay recoverable. Timestamped so repeated edits
        # don't clobber each other's history.
        import time as _t
        bak = target.with_suffix(f".md.bak-{_t.time_ns()}")
        atomic_write_fn = _server_attr("_atomic_write_private", _atomic_write_private)
        atomic_write_fn(bak, on_disk)
        atomic_write_fn(target, rendered)

        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - the file on disk is the truth
            index_note = (f" (index stale: {e}; `vecgrep index` will reconcile)")

        from ..backend.write.change_diff import change_diff
        return json.dumps({
            **change_diff(body, _P._body_of(rendered),
                          before_offset=on_disk[:len(on_disk.rstrip("\n"))-len(body)].count("\n"),
                          after_offset=rendered[:len(rendered.rstrip("\n"))-len(_P._body_of(rendered))].count("\n")),
            "line_number_scope": "file",
            "title": str(meta.get("title") or ""),
            "committed": True, "doc_id": doc_id, "corpus": corpus,
            "path": str(target), "backup": str(bak),
            "mode": "patch" if is_patch else "overwrite",
            "status": f"edited and re-indexed{index_note}",
        })


def _direct_edit_target(corpus_dir, doc_id: str):
    """Return one canonical, regular, non-symlink Markdown doc in corpus_dir."""
    from pathlib import Path

    from ..backend.write.proposal import _ID_RE

    if not _ID_RE.fullmatch(doc_id):
        raise ValueError("invalid doc id")
    base = Path(corpus_dir).resolve()
    candidate = Path(corpus_dir) / f"{doc_id}.md"
    if candidate.is_symlink():
        raise ValueError("symbolic links are not editable")
    target = candidate.resolve(strict=True)
    if target.parent != base or not target.is_file():
        raise ValueError("target escapes the corpus directory")
    return target


def _read_nofollow(path) -> str:
    """Read a checked file descriptor without following a last-component link."""
    import os

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _atomic_write_private(path, text: str) -> None:
    """Write mode-0600 text beside its target, then atomically replace it."""
    import os
    import tempfile
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


# ── Retire: stale docs leave search, no confirm, reversible ─────────────────
# Same single corpus and guards as direct edit. Retiring changes frontmatter
# only, so search drops the doc while the body stays; see
# backend/write/retire.py for the retention sweep.
def _retire_preflight() -> tuple[str | None, str | None]:
    """(corpus, None) when retire may run, else (None, error JSON)."""
    denied = _call_require_remote_scope("propose")
    if denied:
        return None, denied
    corpus = _server_attr("_direct_write_corpus", _direct_write_corpus)()
    if not corpus:
        return None, json.dumps({"error": (
            "retire is not enabled. An operator enables it, with direct write "
            "and edit, for one corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. "
            "Use propose_delete instead.")})
    conflict = _server_attr("_temp_corpus_conflict", _temp_corpus_conflict)(corpus)
    if conflict:
        return None, conflict
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return None, json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so its docs are "
            f"retired in the upstream store. Use propose_delete.")})
    return corpus, None


def _load_direct_doc(svc, corpus: str, doc_id: str):
    """(target, text, meta) for a non-protected doc in the direct-write corpus,
    or an error JSON string. Call with the corpus write lock held."""
    import errno

    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.ingestion.adapters.markdown import parse_frontmatter

    svc._recover_corpus_locked(corpus)
    try:
        target = _server_attr("_direct_edit_target", _direct_edit_target)(_server_attr("_write_dir", _write_dir)(corpus), doc_id)
        text = _server_attr("_read_nofollow", _read_nofollow)(target)
    except (OSError, ValueError) as exc:
        reason = "not found" if getattr(exc, "errno", None) == errno.ENOENT else str(exc)
        return json.dumps({"error": (
            f"doc {doc_id!r} is not a file in corpus {corpus!r}: {reason}. "
            f"(Nothing was changed.)")})
    try:
        meta = dict(parse_frontmatter(text) or {})
    except AdapterError as exc:
        return json.dumps({"error": f"invalid frontmatter: {exc}"})
    if meta.get("tier") == "protected":
        return json.dumps({"error": (
            f"{doc_id} is tier: protected, which only a human may change.")})
    return target, text, meta


def _save_direct_doc(svc, corpus: str, target, doc_id: str, text: str,
                     meta: dict) -> str:
    """Rewrite the doc's frontmatter, keep its body, re-index. Returns a note
    for the response when the index could not be refreshed."""
    from ..backend.write import proposal as _P

    _server_attr("_atomic_write_private", _atomic_write_private)(
        target, _P.render_doc(doc_id, _P._body_of(text), meta)
    )
    try:
        _index_corpus_file(svc, str(target), corpus)
    except Exception as e:  # noqa: BLE001 - the file on disk is the truth
        return f" (index not refreshed: {e}; `vecgrep index` will reconcile)"
    return ""


def _run_retire(doc_id: str, reason: str | None,
                superseded_by: str | None = None) -> str:
    """RETIRE a doc in the direct-write corpus: search stops returning it, the
    file stays, and unretire undoes it until the retention sweep purges it."""
    from ..backend.write import retire as _R
    from ..backend.write.proposal import ProposalError

    corpus, refused = _server_attr("_retire_preflight", _retire_preflight)()
    if refused:
        return refused
    assert corpus is not None
    svc = _get_svc()
    swept = _R.sweep_retired(svc, _server_attr("_write_dir", _write_dir)(corpus))
    with svc.locks.write(corpus):
        loaded = _server_attr("_load_direct_doc", _load_direct_doc)(svc, corpus, doc_id)
        if isinstance(loaded, str):
            return loaded
        target, text, meta = loaded
        if meta.get("status") == _R.RETIRED:
            return json.dumps({
                "retired": True, "doc_id": doc_id, "corpus": corpus,
                "retired_at": meta.get("retired_at"), "swept": len(swept),
                "status": "already retired; nothing changed",
            })
        if not _server_attr("_direct_write_rate_ok", _direct_write_rate_ok)(target.parent):
            max_per_hour = _server_attr("_direct_write_max_per_hour", _direct_write_max_per_hour)()
            return json.dumps({"error": (
                f"rate cap reached ({max_per_hour} direct writes/hour "
                f"into {corpus!r}). Nothing was retired. Raise it with "
                f"VECGREP_DIRECT_WRITE_MAX_PER_HOUR.")})
        try:
            new_meta = _R.retire_meta(meta, reason, superseded_by)
        except ProposalError as e:
            return json.dumps({"error": str(e)})
        note = _server_attr("_save_direct_doc", _save_direct_doc)(
            svc, corpus, target, doc_id, text, new_meta
        )
    at = _R.retired_at_of(new_meta)
    assert at is not None
    return json.dumps({
        "retired": True, "doc_id": doc_id, "corpus": corpus,
        "retired_at": new_meta["retired_at"],
        "purge_after": (at + _R.retention()).isoformat(timespec="seconds"),
        "swept": len(swept),
        "status": f"retired; search no longer returns it{note}",
    })


def _run_unretire(doc_id: str) -> str:
    """Return a retired doc to search. Not rate-capped: an undo must always
    be available."""
    from ..backend.write import retire as _R

    corpus, refused = _server_attr("_retire_preflight", _retire_preflight)()
    if refused:
        return refused
    assert corpus is not None
    svc = _get_svc()
    with svc.locks.write(corpus):
        loaded = _server_attr("_load_direct_doc", _load_direct_doc)(svc, corpus, doc_id)
        if isinstance(loaded, str):
            return loaded
        target, text, meta = loaded
        if meta.get("status") != _R.RETIRED:
            return json.dumps({"error": f"{doc_id} is not retired. (Nothing was changed.)"})
        note = _server_attr("_save_direct_doc", _save_direct_doc)(
            svc, corpus, target, doc_id, text, _R.unretire_meta(meta)
        )
    return json.dumps({
        "unretired": True, "doc_id": doc_id, "corpus": corpus,
        "status": f"active; search returns it again{note}",
    })


def _fire_propose_hook(pr) -> None:
    """Optionally notify an external command that a proposal was created.

    If VECGREP_PROPOSE_HOOK is set, run it with the proposal JSON on stdin so a
    deployment can surface pending proposals out-of-band (a Discord card, a
    desktop notification, etc.) without vecgrep itself knowing anything about
    those channels — it stays generic. Strictly best-effort: the proposal is
    already safely stored, so a missing/failing hook must never break propose.
    """
    import os
    hook = os.environ.get("VECGREP_PROPOSE_HOOK", "").strip()
    if not hook:
        return
    import subprocess
    payload = json.dumps({
        "proposal_id": pr.proposal_id, "doc_id": pr.doc_id,
        "corpus": pr.corpus, "is_edit": pr.is_edit,
        "target_path": pr.target_path, "preview": pr.rendered[:1000],
        "meta": pr.meta,
    })
    try:
        subprocess.run(
            hook, shell=True, input=payload, text=True,
            timeout=10, capture_output=True,
         check=False)
    except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
        # Notification is a nicety; the write path's correctness does not
        # depend on it. Swallow everything.
        pass
