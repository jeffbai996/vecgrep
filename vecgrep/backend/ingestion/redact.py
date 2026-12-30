"""Generic secret redaction for documents entering vecgrep ingestion.

Masks high-confidence credentials (private keys, API tokens, TOTP/2FA seeds,
and config key=value secrets) before chunking, contextualization, and indexing
while leaving ordinary logs, code expressions, and placeholder values intact.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters.base import Document

REDACTION_MASK = "[REDACTED]"

_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})

# High-confidence token and key block shapes.
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)
_TOKEN_BODIES = (
    # OpenAI / Anthropic style API keys.
    r"sk-(?:ant-[a-z0-9]+-|proj-)?[A-Za-z0-9_-]{20,}",
    # GitHub personal access and app tokens.
    r"(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}",
    # Google API keys.
    r"AIza[0-9A-Za-z_-]{35}",
    # AWS access key IDs.
    r"AKIA[0-9A-Z]{16}",
    # Slack bot/user tokens.
    r"xox[baprs]-[A-Za-z0-9-]{10,}",
    # Three-segment base64/HMAC bot tokens.
    r"[MNO][A-Za-z\d_-]{23,27}\.[\w-]{6}\.[\w-]{27,38}",
)
# Without leading word boundaries the regex engine can scan for possible
# initial characters in one pass. A body match still needs the exact rules.
_TOKEN_CANDIDATE = re.compile("|".join(_TOKEN_BODIES))
_TOKEN_PATTERNS = tuple(re.compile(rf"\b{body}\b") for body in _TOKEN_BODIES)

# otpauth:// TOTP/HOTP provisioning URI secret parameter.
_OTPAUTH_SECRET_RE = re.compile(
    r"(otpauth://[^\s'\"`<>]+[?&]secret=)([A-Za-z2-7=]{8,})",
    re.IGNORECASE,
)

# Named INI/config/env credential fields (keep key readable, mask real values).
_NAMED_FIELD = (
    r"TwsTotpSecret|IbkrTotpSecret|TotpSecret|TotpSeed|TotpKey|"
    r"IbPassword|FixPassword|IbLoginId|FixLoginId|"
    r"TOTP_SECRET|TOTP_SEED|TWO_FACTOR_SECRET|OTP_SECRET|MFA_SECRET|"
    r"IBC_PASSWORD|IBKR_PASSWORD|IB_PASSWORD"
)
# Quoted values may contain spaces, punctuation, or escaped quotes on one line;
# unquoted values allow internal ',', ';', and '\' while leaving trailing ','
# or ';' syntax delimiters intact so code expressions do not false-positive.
_VALUE_BRANCHES = (
    r'(?:"(?P<dval>(?:[^"\\\r\n]|\\.)+)"'
    r"|'(?P<sval>[^'\r\n]+)'"
    r"|(?P<uval>[^\s'\"`#\)\]},;](?:[^\s'\"`#\)\]}]*[^\s'\"`#\)\]},;])?))"
)
_NAMED_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    rf"(?P<key>{_NAMED_FIELD})"
    r"(?P<sep>\s*[:=]\s*)"
    + _VALUE_BRANCHES,
    re.IGNORECASE,
)

# Generic UPPER_SNAKE env-style credential assignments (requires '=' to avoid
# matching ordinary prose sentences or type annotations).
_ENV_FIELD = (
    r"[A-Z][A-Z0-9_]*_(?:TOTP_SECRET|TOTP_SEED|OTP_SECRET|MFA_SECRET|"
    r"API_KEY|API_SECRET|CLIENT_SECRET|PRIVATE_KEY|SECRET_KEY|"
    r"ACCESS_TOKEN|REFRESH_TOKEN|PASSWORD)"
)
_ENV_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    rf"(?P<key>{_ENV_FIELD})"
    r"(?P<sep>\s*=\s*)"
    + _VALUE_BRANCHES
)

_PLACEHOLDERS = frozenset({
    "edemo",
    "demouser",
    "none",
    "null",
    "true",
    "false",
    "redacted",
    "changeme",
    "placeholder",
    "dummy",
    "secret",
    "password",
    "token",
    "test",
    "sample",
    "undefined",
})

_PLACEHOLDER_PREFIXES = (
    "your_",
    "your-",
    "example",
    "xxx",
    "<",
    "$",
    "{",
    "[",
    "*",
    "(",
    "os.",
    "env.",
    "self.",
    "cls.",
    "config.",
    "settings.",
    "args.",
    "params.",
    "req.",
    "request.",
    "getattr(",
    "getenv(",
)


def _is_placeholder_or_code(value: str) -> bool:
    stripped = value.strip()
    if len(stripped) < 4:
        return True
    low = stripped.lower()
    if low in _PLACEHOLDERS:
        return True
    if low.startswith(_PLACEHOLDER_PREFIXES):
        return True
    if "redacted" in low:
        return True
    # Dotted identifier or function call in source code (e.g. cfg.totp_secret).
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", stripped))


def _mask_kv(match: re.Match[str]) -> str:
    dval = match.group("dval")
    sval = match.group("sval")
    if dval is not None:
        quote, val = '"', dval
    elif sval is not None:
        quote, val = "'", sval
    else:
        quote, val = "", match.group("uval")
    if _is_placeholder_or_code(val):
        return match.group(0)
    return f"{match.group('key')}{match.group('sep')}{quote}{REDACTION_MASK}{quote}"


def redaction_enabled() -> bool:
    """True unless VECGREP_REDACT_SECRETS explicitly disables ingestion masking."""
    raw = os.environ.get("VECGREP_REDACT_SECRETS", "1").strip().lower()
    return raw not in _DISABLED_VALUES


def redact_secrets(text: str) -> str:
    """Return `text` with credential-shaped values replaced by REDACTION_MASK."""
    if not text:
        return text
    out = _PRIVATE_KEY.sub(REDACTION_MASK, text)
    if _TOKEN_CANDIDATE.search(out):
        # A substitution can expose a new boundary for a later pattern.
        for pattern in _TOKEN_PATTERNS:
            out = pattern.sub(REDACTION_MASK, out)
    # These patterns require literal separators. Avoid full regex scans of
    # prose without them.
    if "://" in out:
        out = _OTPAUTH_SECRET_RE.sub(rf"\1{REDACTION_MASK}", out)
    if ":" in out or "=" in out:
        out = _NAMED_CREDENTIAL_RE.sub(_mask_kv, out)
    if "=" in out:
        out = _ENV_CREDENTIAL_RE.sub(_mask_kv, out)
    return out


_CREDENTIAL_FIELD = re.compile(rf"(?i:{_NAMED_FIELD})|{_ENV_FIELD}")


def redact_context(text: str) -> str:
    """Apply ingestion policy to generated text and previously queued context."""
    return redact_secrets(text) if redaction_enabled() else text


def _sensitive_key(key: Any) -> bool:
    return isinstance(key, str) and bool(_CREDENTIAL_FIELD.fullmatch(key))


def _metadata_value(value: Any, *, sensitive: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            key: _metadata_value(item, sensitive=sensitive or _sensitive_key(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_metadata_value(item, sensitive=sensitive) for item in value)
    if sensitive and value is not None and value != "":
        return REDACTION_MASK
    return redact_secrets(value) if isinstance(value, str) else value


_FM_OPEN_RE = re.compile(r"\A---\r?(?:\n|\Z)")
_FM_CLOSE_RE = re.compile(r"\r?\n---\r?(?=\n|\Z)")


def _mask_frontmatter(text: str, meta: dict) -> str:
    # Mask both text and lifted metadata representations, including duplicate
    # and multiline values, and still mask sensitive lines through EOF when the
    # closing standalone `---` fence is missing.
    close_match = _FM_CLOSE_RE.search(text, 3)
    closed = close_match is not None
    head = text[:close_match.start()] if closed else text
    tail = text[close_match.start():] if closed else ""
    safe = []
    sensitive_indent = None
    unclosed_flow = False
    for line in head.split("\n"):
        key, sep, val_part = line.partition(":")
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if sensitive_indent is not None:
            if closed:
                is_continuation = indent > sensitive_indent or not (sep and key.strip().isidentifier())
            else:
                is_continuation = indent > sensitive_indent or (
                    unclosed_flow and bool(stripped) and not (sep and key.strip().isidentifier())
                )
            if is_continuation:
                if sep and key.strip() in meta and key.strip() not in {"adapter", "path"}:
                    meta[key.strip()] = REDACTION_MASK
                if not closed and unclosed_flow and stripped in {"]", "}", '"', "'"}:
                    unclosed_flow = False
                continue
            sensitive_indent = None
            unclosed_flow = False
        if sep and _sensitive_key(key.strip()):
            sensitive_indent = indent
            v = val_part.strip()
            unclosed_flow = (
                (not v)
                or v[0] in "|>[{"
                or (v[0] in "'\"" and (len(v) == 1 or not v.endswith(v[0])))
            )
            line = f"{key}: {REDACTION_MASK}"
        safe.append(line)
    return "\n".join(safe) + tail


def redact_document(doc: Document) -> Document:
    """Mask content and parsed metadata before either enters a derived store."""
    if not redaction_enabled():
        return doc
    from dataclasses import replace

    # Keep adapter-owned routing fields intact. A filename may resemble a token.
    adapter = doc.metadata.get("adapter")
    routing = {"adapter", "path"}
    if adapter == "discord_jsonl":
        routing.add("channel")
    if adapter in {"image", "pdf"}:
        routing.add("visual_original")
    meta = {
        key: value if key in routing else _metadata_value(value, sensitive=_sensitive_key(key))
        for key, value in doc.metadata.items()
    }
    # Strip leading UTF-8 BOM before detecting markdown frontmatter, and match
    # entire PEM blocks before masking individual field headers.
    text = doc.text.lstrip("\ufeff")
    if adapter == "markdown" and _FM_OPEN_RE.match(text):
        text = _mask_frontmatter(_PRIVATE_KEY.sub(REDACTION_MASK, text), meta)
    text = redact_secrets(text)
    if text == doc.text and meta == doc.metadata:
        return doc
    source_id = doc.source_id
    if adapter in {"chatgpt_export", "claude_export"}:
        # ID-less conversations use the title as a fragment (optionally with an
        # index suffix when duplicate titles occur). Keep real IDs and paths
        # stable without collapsing distinct masked titles together.
        title = doc.metadata.get("title")
        if title and title != meta["title"]:
            prefix = f"{meta.get('path')}#{title}"
            if source_id == prefix:
                fragment = hashlib.sha256(title.encode()).hexdigest()
                source_id = f"{meta['path']}#{fragment}"
            elif source_id.startswith(f"{prefix}-"):
                suffix = source_id[len(prefix):]
                fragment = hashlib.sha256(title.encode()).hexdigest()
                source_id = f"{meta['path']}#{fragment}{suffix}"
    return replace(doc, source_id=source_id, text=text, metadata=meta)
