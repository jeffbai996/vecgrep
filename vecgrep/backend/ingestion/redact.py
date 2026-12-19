"""Generic secret redaction for documents entering vecgrep ingestion.

Masks high-confidence credentials (private keys, API tokens, TOTP/2FA seeds,
and config key=value secrets) before chunking, contextualization, and indexing
while leaving ordinary logs, code expressions, and placeholder values intact.
"""
from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .adapters.base import Document

REDACTION_MASK = "[REDACTED]"

_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})

# High-confidence token and key block shapes.
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private key blocks, whole.
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
    # OpenAI / Anthropic style API keys.
    re.compile(r"\bsk-(?:ant-[a-z0-9]+-|proj-)?[A-Za-z0-9_-]{20,}\b"),
    # GitHub personal access and app tokens.
    re.compile(r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}\b"),
    # Google API keys.
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    # AWS access key IDs.
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Slack bot/user tokens.
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Three-segment base64/HMAC bot tokens.
    re.compile(r"\b[MNO][A-Za-z\d_-]{23,27}\.[\w-]{6}\.[\w-]{27,38}\b"),
)

# otpauth:// TOTP/HOTP provisioning URI secret parameter.
_OTPAUTH_SECRET_RE = re.compile(
    r"(otpauth://[^\s'\"`<>]+[?&]secret=)([A-Za-z2-7=]{8,})",
    re.IGNORECASE,
)

# Named INI/config/env credential fields (keep key readable, mask real values).
_NAMED_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<key>"
    r"TwsTotpSecret|IbkrTotpSecret|TotpSecret|TotpSeed|TotpKey|"
    r"IbPassword|FixPassword|IbLoginId|FixLoginId|"
    r"TOTP_SECRET|TOTP_SEED|TWO_FACTOR_SECRET|OTP_SECRET|MFA_SECRET|"
    r"IBC_PASSWORD|IBKR_PASSWORD|IB_PASSWORD"
    r")"
    r"(?P<sep>\s*[:=]\s*)"
    r"(?P<quote>['\"]?)"
    r"(?P<val>[^\s'\"`#;\\,\)\]}]+)"
    r"(?P=quote)",
    re.IGNORECASE,
)

# Generic UPPER_SNAKE env-style credential assignments (requires '=' to avoid
# matching ordinary prose sentences or type annotations).
_ENV_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<key>[A-Z][A-Z0-9_]*_(?:TOTP_SECRET|TOTP_SEED|OTP_SECRET|MFA_SECRET|"
    r"API_KEY|API_SECRET|CLIENT_SECRET|PRIVATE_KEY|SECRET_KEY|"
    r"ACCESS_TOKEN|REFRESH_TOKEN|PASSWORD))"
    r"(?P<sep>\s*=\s*)"
    r"(?P<quote>['\"]?)"
    r"(?P<val>[^\s'\"`#;\\,\)\]}]+)"
    r"(?P=quote)"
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
    if len(value) < 4:
        return True
    low = value.lower()
    if low in _PLACEHOLDERS:
        return True
    if low.startswith(_PLACEHOLDER_PREFIXES):
        return True
    if "redacted" in low:
        return True
    # Dotted identifier or function call in source code (e.g. cfg.totp_secret).
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", value))


def _mask_kv(match: re.Match[str]) -> str:
    val = match.group("val")
    if _is_placeholder_or_code(val):
        return match.group(0)
    quote = match.group("quote")
    return f"{match.group('key')}{match.group('sep')}{quote}{REDACTION_MASK}{quote}"


def redaction_enabled() -> bool:
    """True unless VECGREP_REDACT_SECRETS explicitly disables ingestion masking."""
    raw = os.environ.get("VECGREP_REDACT_SECRETS", "1").strip().lower()
    return raw not in _DISABLED_VALUES


def redact_secrets(text: str) -> str:
    """Return `text` with credential-shaped values replaced by REDACTION_MASK."""
    if not text:
        return text
    out = text
    for pattern in _TOKEN_PATTERNS:
        out = pattern.sub(REDACTION_MASK, out)
    out = _OTPAUTH_SECRET_RE.sub(rf"\1{REDACTION_MASK}", out)
    out = _NAMED_CREDENTIAL_RE.sub(_mask_kv, out)
    out = _ENV_CREDENTIAL_RE.sub(_mask_kv, out)
    return out


def redact_document(doc: Document) -> Document:
    """Return `doc` with secret-shaped text masked when redaction is enabled."""
    if not redaction_enabled() or not doc.text:
        return doc
    cleaned = redact_secrets(doc.text)
    if cleaned == doc.text:
        return doc
    from dataclasses import replace

    return replace(doc, text=cleaned)
