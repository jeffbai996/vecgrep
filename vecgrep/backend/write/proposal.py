"""Propose a write — a new entry or an edit. Writes NOTHING.

A Proposal is the rendered file the write tool WOULD create (new) or replace
(edit), plus the assigned/target id and path. Confirming it (confirm.py,
human-gated) is what writes. Pure + read-only here: reads the corpus dir to
pick the next id or to render an edit-preview, never writes.

Deliberately simple: write entries, edit entries (overwrite), behind a gate.
No versioning / supersede / archive — an edit overwrites in place.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# Schema field vocabularies (see spec). Validated at propose time so a bad
# value is caught before it ever reaches a write.
# 'agent-direct' = committed by an agent with no human confirm, via the
# operator-enabled single-corpus direct-write path. Distinct from 'bot-suggested'
# (proposed, then a human approved it) so an audit can always separate reviewed
# writes from unreviewed ones. It is NEVER accepted by propose()/confirm() — the
# human wall there still requires human/bot-suggested.
ORIGINS = ("human", "bot-suggested", "agent-direct")
TIERS = ("normal", "protected")
SOURCE_KINDS = ("insight", "fact", "correction", "journal", "decision",
                "memory", "todo")

# Suffix is digits (native corpora: epoch-nanos ids) or a short alnum hash
# (mirror corpora whose upstream store uses hash ids). Either way a single
# path-safe token — no dots or separators — so the corpus-boundary guard
# (no traversal via edit_id/delete_id) holds unchanged.
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*-([a-z0-9]+)\Z")

FRONTMATTER_FIELDS = (
    "id", "title", "status", "created_at", "origin", "confirmed_by",
    "confirmed_at", "edited_at", "tier", "corpus", "source_kind", "tags",
    "merged_from", "expires_at", "until",
    "retired_at", "retired_reason", "superseded_by",
)


class ProposalError(ValueError):
    """A proposal that can't be constructed (bad metadata, bad target)."""


@dataclass
class Proposal:
    """A pending, un-written proposal. The confirm step references proposal_id."""
    proposal_id: str          # stable handle a human confirm must cite
    doc_id: str               # e.g. note-001 (new) or note-007 (edit/delete target)
    corpus: str
    target_path: str          # where the file WOULD be written (or removed)
    rendered: str             # full file content (write/edit) OR a removal preview
    is_edit: bool             # True = overwrite an existing doc; False = new
    meta: dict = field(default_factory=dict)
    is_delete: bool = False   # True = REMOVE the target doc on confirm (no write).
    # Default False keeps existing on-disk pending proposals (no is_delete key)
    # deserializing cleanly via Proposal(**dict) — back-compat for the store.
    # Merge proposals: ids absorbed INTO doc_id (deleted at confirm,
    # after the canonical write lands). Default [] keeps pre-merge
    # pending proposals deserializing via Proposal(**dict) — same
    # back-compat as is_delete.
    merge_absorbs: list = field(default_factory=list)


def _slug_prefix(corpus: str) -> str:
    """Per-corpus file prefix: 'note', 'memory', etc. Sanitized, never empty."""
    s = re.sub(r"[^a-z0-9_]", "", corpus.lower()) or "doc"
    if not s[0].isalpha():
        s = "d" + s
    return s


_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def _base36(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n, 36)
        out = _BASE36[r] + out
    return out or "0"


def next_doc_id(corpus_dir: Path, corpus: str) -> str:
    """A fresh doc id for a corpus dir: `<prefix>-<epoch-nanos in base36>`.

    Timestamp-based, not a running serial: agent-proposed entries are throwaway
    (many route upstream on confirm and never persist locally), so a serial
    counter just adds noise and a scan. NANOSECOND precision (time.time_ns), not
    seconds — propose() writes NOTHING to disk, so a same-second disk-existence
    check can't catch a collision; back-to-back proposals would otherwise share a
    seconds-granularity id and overwrite each other on confirm. Nanos make
    distinct ids for rapid-fire calls. The suffix is base36 (12 characters until
    the year 2100, versus 19 digits): a 19-digit id next to the corpus prefix
    read as a corpus name in client tool cards. Lowercase alnum keeps it
    `_ID_RE`-valid, so edit/delete id-validation and the corpus-boundary check
    are unaffected, and equal-length suffixes still sort by time. The
    disk-existence bump stays as a paranoia backstop."""
    prefix = _slug_prefix(corpus)
    ts = time.time_ns()
    while (corpus_dir / f"{prefix}-{_base36(ts)}.md").exists():
        ts += 1
    return f"{prefix}-{_base36(ts)}"


def _is_single_line_scalar(value: str) -> bool:
    return not any(
        (
            unicodedata.category(char) == "Cc" and char != "\t"
        ) or unicodedata.category(char) in {"Zl", "Zp"}
        for char in value
    )


def _render_list(values: list | tuple) -> str:
    items = [str(value) for value in values]
    legacy_safe = all(
        item
        and item == item.strip()
        and not any(char in item for char in ",[]")
        and _is_single_line_scalar(item)
        for item in items
    )
    if legacy_safe:
        return "[" + ", ".join(items) + "]"
    # JSON is still valid inside the deliberately tiny YAML-ish format, and
    # ensure_ascii escapes every Unicode line separator as well as CR/LF.
    return json.dumps(items, ensure_ascii=True)


def render_doc(doc_id: str, content: str, meta: dict) -> str:
    """Render a doc as YAML-frontmatter + body, deterministic key order."""
    # WHITELIST, not a passthrough: a key absent here is silently dropped from
    # the rendered doc. Add new frontmatter keys to this list or they vanish.
    fm = {**meta, "id": doc_id}
    lines = ["---"]
    for k in FRONTMATTER_FIELDS:
        if k not in fm or fm[k] is None:
            continue
        v = fm[k]
        if isinstance(v, (list, tuple)):
            rendered = _render_list(v)
        else:
            rendered = str(v)
            if not _is_single_line_scalar(rendered):
                raise ProposalError(
                    f"frontmatter field {k!r} must be a single line without "
                    "line-breaking control characters"
                )
        lines.append(f"{k}: {rendered}")
    lines.append("---")
    lines.append("")
    lines.append(content.strip())
    lines.append("")
    return "\n".join(lines)


def _validate_meta(meta: dict) -> None:
    if meta.get("origin", "bot-suggested") not in ORIGINS:
        raise ProposalError(f"origin must be one of {ORIGINS}")
    if meta.get("tier", "normal") not in TIERS:
        raise ProposalError(f"tier must be one of {TIERS}")
    sk = meta.get("source_kind")
    if sk is not None and sk not in SOURCE_KINDS:
        raise ProposalError(f"source_kind must be one of {SOURCE_KINDS}")


def _body_of(rendered: str) -> str:
    """Extract the body below the YAML frontmatter of a rendered doc."""
    fences = list(re.finditer(r"^---\r?$", rendered, flags=re.MULTILINE))
    if len(fences) >= 2 and fences[0].start() == 0:
        return rendered[fences[1].end():].strip()
    return rendered.strip()


def _derive_title(content: str) -> str:
    """First non-empty line, leading markdown '#' stripped, capped at 80."""
    for line in content.splitlines():
        s = line.strip().lstrip("#").strip()
        if s:
            return s[:80]
    return ""


# Fields an edit stamps afresh rather than carrying forward: origin records who
# produced the new text (as the direct-edit path does), confirm stamps
# confirmed_by and edited_at, and a stale confirmed_at would misdate the
# new confirmation.
_EDIT_RESET_FIELDS = frozenset(
    {"id", "origin", "confirmed_by", "confirmed_at", "edited_at"})


def _existing_frontmatter(target: Path) -> dict:
    """The frontmatter an edit carries forward from the doc it replaces.

    Keeps created_at, status, tier, tags, source_kind and an explicitly chosen
    title. A title equal to the one derived from the current body was
    auto-derived, so it is dropped and re-derived from the edited body: a
    retraction that rewrites the heading also retitles the doc. Enum values
    this version would reject are dropped rather than making the doc
    uneditable.
    """
    from ..ingestion.adapters.base import AdapterError
    from ..ingestion.adapters.markdown import parse_frontmatter

    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ProposalError(f"could not read edit target {target.name}: {exc}") from exc
    try:
        existing = parse_frontmatter(text)
    except AdapterError as exc:
        raise ProposalError(f"invalid frontmatter on {target.name}: {exc}") from exc
    kept = {k: v for k, v in existing.items()
            if k in FRONTMATTER_FIELDS and k not in _EDIT_RESET_FIELDS}
    if kept.get("title") == _derive_title(_body_of(text)):
        kept.pop("title")
    for key, allowed in (("tier", TIERS), ("source_kind", SOURCE_KINDS)):
        if key in kept and kept[key] not in allowed:
            kept.pop(key)
    return kept


def validate_edit_id(edit_id: str) -> None:
    """Reject edit identifiers that cannot be one corpus-local filename."""
    if not _ID_RE.fullmatch(edit_id):
        raise ProposalError(
            f"edit_id {edit_id!r} is not a valid doc id (expected "
            f"prefix-NNN, e.g. note-007) — path separators and '..' are "
            f"rejected so an edit can't escape the corpus directory."
        )


def propose(
    corpus: str,
    content: str,
    corpus_dir: Path,
    meta: dict | None = None,
    edit_id: str | None = None,
    proposal_id: str | None = None,
) -> Proposal:
    """Build a Proposal. WRITES NOTHING.

    - New entry: assigns the next sequential id under corpus_dir.
    - Edit: targets edit_id and overwrites its body on confirm (no
      versioning). The doc's existing frontmatter carries forward under the
      caller's meta (see _existing_frontmatter).
    """
    if not content or not content.strip():
        raise ProposalError("content is empty")
    meta = dict(meta or {})

    is_edit = edit_id is not None
    if is_edit:
        # An edit_id becomes a filename and a path component, so it must be a
        # plain doc-id (prefix-NNN) and nothing else. Without this check an
        # edit_id like "../outside" would resolve target_path outside
        # corpus_dir, letting confirm() read+overwrite an arbitrary file —
        # the corpus boundary is the whole point of the gate.
        validate_edit_id(edit_id)
        doc_id = edit_id
    else:
        doc_id = next_doc_id(corpus_dir, corpus)

    # Belt-and-suspenders: the resolved target must stay under corpus_dir even
    # if doc_id ever slips past _ID_RE. A new entry's id is generated, but we
    # confine both paths the same way so the invariant holds regardless of how
    # doc_id was produced.
    base = corpus_dir.resolve()
    target = (corpus_dir / f"{doc_id}.md").resolve()
    if base not in target.parents:
        raise ProposalError(
            f"refusing target {target} outside corpus dir {base}"
        )

    if is_edit:
        meta = {**_existing_frontmatter(target), **meta}
    meta.setdefault("origin", "bot-suggested")
    meta.setdefault("tier", "normal")
    meta.setdefault("status", "active")
    meta.setdefault("corpus", corpus)
    # Auto-derive a short human-readable title from the first content line when
    # neither the caller nor the edited doc supplies one — a generated,
    # scannable handle for the entry (vs the opaque timestamp id). Callers can
    # still pass an explicit meta["title"].
    if not (meta.get("title") or "").strip():
        derived = _derive_title(content)
        if derived:
            meta["title"] = derived
    _validate_meta(meta)

    rendered = render_doc(doc_id, content, meta)
    # proposal_id MUST be unique per proposal. Deriving it only from doc_id
    # collided: two un-confirmed new entries on the same corpus both pick the
    # same next doc_id, so the second proposal's file overwrote the first in
    # the store — a human could then confirm id X and write content Y they
    # never reviewed. A uuid nonce makes every proposal its own handle.
    pid = proposal_id or f"prop-{doc_id}-{uuid.uuid4().hex[:8]}"
    return Proposal(
        proposal_id=pid,
        doc_id=doc_id,
        corpus=corpus,
        target_path=str(target),
        rendered=rendered,
        is_edit=is_edit,
        meta=meta,
    )


def propose_delete(
    corpus: str,
    delete_id: str,
    corpus_dir: Path,
    meta: dict | None = None,
    proposal_id: str | None = None,
) -> Proposal:
    """Build a DELETE proposal — WRITES/REMOVES NOTHING. Confirming it (human-
    gated) removes the doc file + its embeddings.

    Mirrors propose()'s corpus-boundary safety: delete_id must be a plain
    doc-id (prefix-NNN) so it can't escape corpus_dir via path separators/'..'.
    The target must exist (you can't delete what isn't there). `rendered` carries
    a human-readable preview of what WILL be removed, so the confirm card shows
    the doomed entry rather than a blank — a delete you can't see is a delete you
    can't review."""
    meta = dict(meta or {})
    meta.setdefault("origin", "bot-suggested")
    if meta.get("origin") not in ORIGINS:
        raise ProposalError(f"origin must be one of {ORIGINS}")
    if not _ID_RE.fullmatch(delete_id):
        raise ProposalError(
            f"delete_id {delete_id!r} is not a valid doc id (expected "
            f"prefix-NNN, e.g. note-007) — path separators and '..' are "
            f"rejected so a delete can't escape the corpus directory."
        )
    base = corpus_dir.resolve()
    target = (corpus_dir / f"{delete_id}.md").resolve()
    if base not in target.parents:
        raise ProposalError(
            f"refusing target {target} outside corpus dir {base}"
        )
    if not target.exists():
        raise ProposalError(
            f"delete target {delete_id} does not exist in corpus {corpus!r}."
        )
    # Preview the doomed doc so the confirm step shows what's being removed.
    try:
        current = target.read_text()
    except OSError:
        current = ""
    rendered = (f"# DELETE {delete_id} from {corpus}\n"
                f"# The entry below will be REMOVED on confirm:\n\n{current}")
    pid = proposal_id or f"prop-del-{delete_id}-{uuid.uuid4().hex[:8]}"
    return Proposal(
        proposal_id=pid,
        doc_id=delete_id,
        corpus=corpus,
        target_path=str(target),
        rendered=rendered,
        is_edit=False,
        meta=meta,
        is_delete=True,
    )


def propose_merge(
    corpus: str,
    doc_ids: list,
    content: str,
    corpus_dir: Path,
    meta: dict | None = None,
    proposal_id: str | None = None,
) -> Proposal:
    """Build a MERGE proposal — WRITES NOTHING. Confirming it (human-gated)
    overwrites doc_ids[0] with `content` (canonical-in-place, id preserved)
    and deletes doc_ids[1:] (the absorbed docs) AFTER the canonical write.

    The canonical doc's frontmatter records merged_from=[absorbed ids] so the
    confirm preview and the on-disk result both show exactly what was folded
    in. Every id must be a plain doc-id inside corpus_dir (same traversal
    guard as edit/delete) and must exist — you can't merge what isn't there.
    """
    if len(doc_ids) < 2:
        raise ProposalError("merge needs at least two doc ids (canonical first)")
    if len(set(doc_ids)) != len(doc_ids):
        raise ProposalError("merge doc_ids contains duplicates")
    base = corpus_dir.resolve()
    for did in doc_ids:
        if not _ID_RE.fullmatch(did):
            raise ProposalError(
                f"doc id {did!r} is not a valid doc id (expected prefix-NNN)")
        t = (corpus_dir / f"{did}.md").resolve()
        if base not in t.parents:
            raise ProposalError(f"refusing target {t} outside corpus dir {base}")
        if not t.exists():
            raise ProposalError(f"merge source {did} does not exist in {corpus!r}")

    canonical, absorbed = doc_ids[0], list(doc_ids[1:])
    meta = dict(meta or {})
    meta["merged_from"] = absorbed
    # Reuse propose() for the canonical edit: same meta defaults, title
    # derivation, validation, and boundary checks — one code path to trust.
    pr = propose(corpus, content, corpus_dir, meta=meta, edit_id=canonical,
                 proposal_id=proposal_id)
    pr.merge_absorbs = absorbed
    pr.proposal_id = proposal_id or f"prop-merge-{canonical}-{uuid.uuid4().hex[:8]}"
    return pr
