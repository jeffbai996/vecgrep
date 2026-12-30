"""Runtime config for vecgrep.

Single source of truth: env vars > config.json > defaults.
"""
from __future__ import annotations

import ipaddress
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse


class ConfigError(ValueError):
    """Invalid or unsafe runtime configuration update."""


OAUTH_APPROVAL_ENV = "VECGREP_OAUTH_APPROVAL_TOKEN"

ENV_MAP = {
    "VECGREP_OLLAMA_URL": "ollama_url",
    "VECGREP_OLLAMA_FALLBACK_URL": "ollama_fallback_url",
    "VECGREP_OLLAMA_OVERFLOW_URL": "ollama_overflow_url",
    "VECGREP_OLLAMA_NUM_BATCH": "ollama_num_batch",
    "VECGREP_EMBED_MODEL": "embed_model",
    "OPENAI_API_KEY": "openai_api_key",
    "VECGREP_OPENAI_EMBED_MODEL": "openai_embed_model",
    "VECGREP_API_HOST": "api_host",
    "VECGREP_API_PORT": "api_port",
    "VECGREP_TOP_K": "default_top_k",
    "VECGREP_API_TOKEN": "api_token",
    "VECGREP_REST_ALLOWED_HOSTS": "rest_allowed_hosts",
    "VECGREP_ADMIN_TOKEN": "admin_token",
    "VECGREP_QDRANT_URL": "qdrant_url",
    "VECGREP_BM25_BACKEND": "bm25_backend",
    "VECGREP_OAUTH_ENABLED": "oauth_enabled",
    "VECGREP_OAUTH_ISSUER_URL": "oauth_issuer_url",
    "VECGREP_OAUTH_TAILNET_APPROVAL_URL": "oauth_tailnet_approval_url",
    "VECGREP_OAUTH_PUBLIC_PORT": "oauth_public_port",
    "VECGREP_OAUTH_LOOPBACK_BYPASS": "oauth_loopback_bypass",
    "VECGREP_OAUTH_TAILSCALE_IDENTITY_BYPASS": "oauth_tailscale_identity_bypass",
    "VECGREP_MCP_ALLOWED_HOSTS": "mcp_allowed_hosts",
    "VECGREP_MCP_ALLOWED_ORIGINS": "mcp_allowed_origins",
    OAUTH_APPROVAL_ENV: "oauth_approval_token",
    "VECGREP_THREAD_POOL_SIZE": "thread_pool_size",
    "VECGREP_SEARCH_LOCK_TIMEOUT_S": "search_lock_timeout_s",
    "VECGREP_EMBED_CACHE_MAX_ROWS": "embed_cache_max_rows",
}

EDITABLE_FIELDS = {
    "ollama_url",
    "ollama_fallback_url",
    "ollama_overflow_url",
    "ollama_num_batch",
    "embed_model",
    "openai_embed_model",
    "api_host",
    "api_port",
    "rest_allowed_hosts",
    "default_top_k",
    "oauth_enabled",
    "oauth_issuer_url", "oauth_tailnet_approval_url",
    "oauth_public_port",
    "oauth_loopback_bypass",
    "oauth_tailscale_identity_bypass",
    "mcp_allowed_hosts",
    "mcp_allowed_origins",
    "qdrant_url",
    "bm25_backend",
    "backup_enabled",
    "backup_frequency",
    "backup_time",
    "backup_weekday",
    "backup_destination",
    "backup_retention",
    "cross_corpus_exclude",
    "unscoped_exclude",
    "rerank_prior",
    "search_fanout_workers",
}
SECRET_FIELDS = {
    "openai_api_key", "api_token", "admin_token", "oauth_approval_token",
}
STRUCTURAL_FIELDS = {
    "api_host", "api_port", "rest_allowed_hosts", "qdrant_url", "bm25_backend", "oauth_enabled",
    "oauth_issuer_url", "oauth_tailnet_approval_url", "oauth_loopback_bypass", "oauth_tailscale_identity_bypass",
    "oauth_public_port",
    "mcp_allowed_hosts", "mcp_allowed_origins",
}


# Sizing rationale lives with the cache (embed/cache.py): the cap must exceed
# the number of distinct chunk texts across every corpus, or a repair re-embeds.
DEFAULT_EMBED_CACHE_MAX_ROWS = 2_000_000


def _home() -> Path:
    return Path(os.environ.get("VECGREP_HOME", Path.home() / ".vecgrep")).expanduser()


@dataclass
class Settings:
    home: Path = field(default_factory=_home)
    ollama_url: str = "http://localhost:11434"
    # Optional second Ollama endpoint. When set, embed-backend selection probes
    # ollama_url first and transparently falls back to this one if the primary
    # is unreachable, before considering OpenAI. Lets a deployment run a primary
    # (e.g. a GPU box) with a local-host fallback. Unset (None) = no fallback.
    ollama_fallback_url: str | None = None
    # Optional Ollama endpoints for bulk embedding, comma-separated. Batches
    # (indexing) go here first, spread across every endpoint that is up, and
    # fall back to the primary on any failure; single texts (queries) always
    # use the primary. Each must serve the same model as the primary so
    # vectors stay compatible. Unset (None) = primary only.
    ollama_overflow_url: str | None = None
    # Optional per-request Ollama runner batch bound. Lowering this reduces
    # model working memory without changing weights, context, or vector shape.
    # None preserves the model/runtime default.
    ollama_num_batch: int | None = None
    embed_model: str = "bge-m3"
    openai_api_key: str | None = None
    openai_embed_model: str = "text-embedding-3-small"
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    default_top_k: int = 5
    # If set, all /api/* routes (except /api/health) require a matching
    # `Authorization: Bearer <token>` header. A non-loopback bind requires a
    # strong value. Unset (None) remains valid for the default loopback-only
    # service when a proxy exposes only the separately authenticated MCP routes.
    api_token: str | None = None
    # Exact, port-qualified Host values for trusted reverse proxies that expose
    # the tokenless REST API through a separate network-access boundary.
    rest_allowed_hosts: list[str] = field(default_factory=list)
    # Separate credential for the mutation-capable /api/admin surface. Admin
    # routes otherwise accept only requests whose peer socket AND Host header
    # are loopback.
    admin_token: str | None = None
    # OAuth on proxied /mcp requests. When oauth_enabled, vecgrep runs an embedded
    # OAuth 2.1 authorization server (the SDK mounts /authorize, /token,
    # /.well-known and gates /mcp with bearer-token middleware) — so a client
    # that speaks OAuth (claude.ai) can authenticate. oauth_issuer_url is the
    # public base URL the MCP endpoint is reachable at (deployment-specific, set
    # via env — never hardcode). Internal callers reach /api over localhost/
    # tailnet with no token (network-trust); OAuth gates proxied /mcp traffic.
    oauth_enabled: bool = False
    oauth_issuer_url: str | None = None
    # Optional private approval page on the same HTTPS host (a different port).
    oauth_tailnet_approval_url: str | None = None
    # Public proxies use this separate loopback listener.
    oauth_public_port: int = 8766
    # Preserve trusted direct-to-loopback MCP clients while OAuth protects
    # requests that traversed a proxy. The bypass is allowed only when the peer
    # socket is loopback and neither standard forwarding header is present.
    # Set false to require OAuth even for direct local MCP clients.
    oauth_loopback_bypass: bool = True
    # Tailscale Serve strips client-supplied identity headers and adds the
    # authenticated tailnet user's identity. Funnel deliberately supplies no
    # identity headers. Trust that distinction for user-owned remote nodes.
    # oauth_loopback_bypass is the master kill switch for all MCP bypasses.
    oauth_tailscale_identity_bypass: bool = True
    # MCP's DNS-rebinding guard always permits loopback and automatically
    # permits the configured OAuth issuer. Private reverse proxies or browser
    # clients on other origins must be named explicitly here.
    mcp_allowed_hosts: list[str] = field(default_factory=list)
    mcp_allowed_origins: list[str] = field(default_factory=list)
    # Separate owner-presence credential for the public OAuth authorize page.
    # Dynamic client registration authenticates no human by itself; without
    # this gate anyone who discovers the public MCP URL could mint a token.
    oauth_approval_token: str | None = None
    # If set, use Qdrant in server mode at this URL instead of embedded mode.
    # Embedded mode locks the storage dir to a single process — incompatible
    # with running `vecgrep serve` and `vecgrep watch` simultaneously. Server
    # mode shares one daemon across all clients. Recommended for any setup
    # with concurrent readers/writers. Example: "http://localhost:6333".
    qdrant_url: str | None = None
    # Lexical sidecar implementation. Pickle preserves the historical default;
    # SQLite keeps large corpora off the Python heap after an explicit migration.
    bm25_backend: str = "pickle"
    backup_enabled: bool = False
    backup_frequency: str = "daily"
    backup_time: str = "03:00"
    backup_weekday: int = 0
    backup_destination: str | None = None
    backup_retention: int = 7
    # AnyIO's default worker-thread limiter for run_in_threadpool (any sync
    # route/dependency FastAPI bridges to a thread) is sized for a dedicated
    # host, not a lightly-loaded background service — a live instance was
    # observed holding 63 threads under a few requests/minute. 8 comfortably
    # covers real concurrent bursts without carrying that idle overhead.
    thread_pool_size: int = 8
    # Corpora an UNSCOPED search skips, as fnmatch patterns. `eval-*` corpora
    # are side-by-side copies built by vecgrep.eval to price a config change
    # (see vecgrep/eval/__init__.py); fanning out over one double-counts its
    # source corpus -- every hit returns twice, verbatim, eating two slots --
    # and doubles the fan-out cost. Naming a corpus explicitly always reaches
    # it, so the eval harness can still query its own build.
    cross_corpus_exclude: list[str] = field(default_factory=lambda: ["eval-*"])
    # Real corpora a bare query leaves out, as fnmatch patterns. Unlike
    # cross_corpus_exclude these are not hidden from any list: they are large
    # corpora (source code, terminal transcripts) whose volume crowds curated
    # corpora out of the reranked pool and supplies most false positives on
    # queries with no answer. Naming one still searches it.
    unscoped_exclude: list[str] = field(default_factory=list)
    # Re-apply each corpus's rank weight to the reranker's score. Off, the
    # weight only picks which candidates the cross-encoder sees, and it
    # re-sorts on text alone, so a curated corpus loses close calls to an old
    # transcript of the conversation that produced it.
    rerank_prior: bool = False
    # Process-wide corpus-search worker bound shared by REST/MCP requests using
    # the same settings generation. The fan-out was serial, so latency was the
    # SUM of per-corpus cost: measured 16.3s across 8 corpora where the slowest
    # single corpus was 5.3s. 1 restores serial behavior.
    search_fanout_workers: int = 8
    # How long one corpus gets to admit a search before it is skipped. Search
    # is the one caller that can degrade: an unscoped search drops the busy
    # corpus to a warning and answers from the rest, and a named one reports
    # instead of hanging. Admission used to be unbounded, so a reader stalled
    # on a saturated disk plus one queued writer took that corpus offline for
    # every client until vecgrep-serve was restarted. 0 restores the wait.
    search_lock_timeout_s: float = 10.0
    # Row cap on the shared embedding cache; <= 0 disables it. Every process
    # that writes the cache evicts down to its own cap, so a deployment that
    # raises it must do so here (or in every process environment), not only
    # in the service unit.
    embed_cache_max_rows: int = DEFAULT_EMBED_CACHE_MAX_ROWS

    @property
    def qdrant_path(self) -> Path:
        return self.home / "qdrant"

    @property
    def corpora_file(self) -> Path:
        return self.home / "corpora.json"

    @property
    def config_file(self) -> Path:
        return self.home / "config.json"

    def ensure_dirs(self) -> None:
        for path in (self.home, self.qdrant_path):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                path.chmod(0o700)
            except OSError:
                # Non-POSIX filesystems may not implement Unix modes. The
                # service umask still protects files on supported deployments.
                pass


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


_NULLABLE_ENV_ATTRS = frozenset({
    "ollama_fallback_url",
    "ollama_overflow_url",
    "ollama_num_batch",
    "openai_api_key",
    "api_token",
    "admin_token",
    "qdrant_url",
    "oauth_issuer_url",
    "oauth_tailnet_approval_url",
    "oauth_approval_token",
    "backup_destination",
})
_LIST_ENV_ATTRS = frozenset({
    "rest_allowed_hosts",
    "mcp_allowed_hosts",
    "mcp_allowed_origins",
})
_INT_EDIT_FIELDS = frozenset({
    "api_port", "default_top_k", "backup_weekday", "backup_retention",
    "ollama_num_batch", "oauth_public_port", "search_fanout_workers",
})
_BOOL_EDIT_FIELDS = frozenset({
    "oauth_enabled", "oauth_loopback_bypass",
    "oauth_tailscale_identity_bypass", "backup_enabled", "rerank_prior",
})
_NULLABLE_EDIT_FIELDS = frozenset({
    "ollama_fallback_url", "ollama_overflow_url", "ollama_num_batch",
    "oauth_issuer_url", "oauth_tailnet_approval_url", "qdrant_url",
    "backup_destination",
})


def load_settings() -> Settings:
    s = Settings()
    file_cfg = _load_json(s.config_file)
    for key, val in file_cfg.items():
        if hasattr(s, key) and key != "home":
            setattr(s, key, val)

    for env_key, attr in ENV_MAP.items():
        if env_key in os.environ:
            val = os.environ[env_key]
            # `VECGREP_FOO=` means unset for nullable attributes, empty list for
            # list attributes, and falls back to file/default for required scalars.
            if isinstance(val, str) and not val.strip():
                if attr in _NULLABLE_ENV_ATTRS:
                    setattr(s, attr, None)
                elif attr in _LIST_ENV_ATTRS:
                    setattr(s, attr, [])
                continue
            if attr in {"api_port", "default_top_k", "backup_weekday", "backup_retention",
                        "thread_pool_size", "ollama_num_batch", "oauth_public_port",
                        "embed_cache_max_rows"}:
                val = int(val)
            elif attr in {"search_lock_timeout_s"}:
                val = float(val)
            elif attr in {
                "oauth_enabled", "oauth_loopback_bypass",
                "oauth_tailscale_identity_bypass", "backup_enabled",
            }:
                val = val.strip().lower() in ("1", "true", "yes", "on")
            elif attr in {
                "rest_allowed_hosts", "mcp_allowed_hosts", "mcp_allowed_origins",
            }:
                val = [item.strip() for item in val.split(",") if item.strip()]
            setattr(s, attr, val)

    validate_settings(s)
    return s


def config_provenance(settings: Settings | None = None) -> dict[str, str]:
    """Return the effective source for every configurable setting."""
    settings = settings or get_settings()
    file_cfg = _load_json(settings.config_file)
    env_attrs = {attr for env, attr in ENV_MAP.items() if env in os.environ}
    return {
        field_name: (
            "env" if field_name in env_attrs else "file" if field_name in file_cfg else "default"
        )
        for field_name in EDITABLE_FIELDS | SECRET_FIELDS
    }


def _validate_url(name: str, value: str | None) -> None:
    if value is None:
        return
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{name} must be an http or https URL")


def _is_loopback_host(value: str) -> bool:
    if value.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(value.strip("[]")).is_loopback
    except ValueError:
        return False


def _validate_mcp_allowed_host(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError("MCP allowed hosts must be non-empty strings")
    if "://" in value or any(char.isspace() for char in value):
        raise ConfigError(f"MCP allowed host is not a Host value: {value!r}")
    if "*" in value and not value.endswith(":*"):
        raise ConfigError("MCP allowed hosts support only a terminal :* port wildcard")

    base = value.removesuffix(":*")
    if "*" in base or any(char in base for char in "/?#@"):
        raise ConfigError(f"MCP allowed host is invalid: {value!r}")
    parsed = urlparse(f"//{base}")
    if not parsed.hostname or parsed.username or parsed.password or parsed.path:
        raise ConfigError(f"MCP allowed host is invalid: {value!r}")
    try:
        _ = parsed.port  # Accessing the property validates a present port.
    except ValueError as exc:
        raise ConfigError(f"MCP allowed host has an invalid port: {value!r}") from exc


def _validate_mcp_allowed_origin(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError("MCP allowed origins must be non-empty strings")
    if "*" in value and not value.endswith(":*"):
        raise ConfigError("MCP allowed origins support only a terminal :* port wildcard")

    base = value.removesuffix(":*")
    if "*" in base:
        raise ConfigError(f"MCP allowed origin is invalid: {value!r}")
    parsed = urlparse(base)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError(f"MCP allowed origin must be an http(s) origin: {value!r}")
    try:
        _ = parsed.port  # Accessing the property validates a present port.
    except ValueError as exc:
        raise ConfigError(f"MCP allowed origin has an invalid port: {value!r}") from exc


def _validate_rest_allowed_host(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ConfigError("REST allowed hosts must be non-empty strings")
    if (
        "://" in value
        or "*" in value
        or any(char.isspace() for char in value)
        or any(char in value for char in "/?#@")
    ):
        raise ConfigError(f"REST allowed host is invalid: {value!r}")
    parsed = urlparse(f"//{value}")
    if not parsed.hostname or parsed.username or parsed.password or parsed.path:
        raise ConfigError(f"REST allowed host is invalid: {value!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ConfigError(f"REST allowed host has an invalid port: {value!r}") from exc
    if port is None:
        raise ConfigError("REST allowed hosts must include an explicit port")


def validate_settings(settings: Settings) -> None:
    _validate_url("ollama_url", settings.ollama_url)
    _validate_url("ollama_fallback_url", settings.ollama_fallback_url)
    for url in (settings.ollama_overflow_url or "").split(","):
        if url.strip():
            _validate_url("ollama_overflow_url", url.strip())
    _validate_url("qdrant_url", settings.qdrant_url)
    _validate_url("oauth_issuer_url", settings.oauth_issuer_url)
    if settings.oauth_tailnet_approval_url:
        try:
            private = urlparse(settings.oauth_tailnet_approval_url)
            issuer = urlparse(settings.oauth_issuer_url or "")
            distinct_port = (private.port or 443) != (issuer.port or 443)
        except (TypeError, ValueError) as exc:
            raise ConfigError("oauth_tailnet_approval_url is invalid") from exc
        if (private.scheme != "https" or issuer.scheme != "https"
                or not private.hostname or private.hostname != issuer.hostname
                or not distinct_port or private.username or private.password
                or private.path != "/oauth/unlock" or private.query or private.fragment):
            raise ConfigError("oauth_tailnet_approval_url must be an HTTPS /oauth/unlock URL "
                              "on the issuer host with a different port")
    if not isinstance(settings.api_host, str) or not settings.api_host.strip():
        raise ConfigError("api_host must be a non-empty string")
    for int_name in ("api_port", "oauth_public_port", "default_top_k", "backup_weekday",
                     "backup_retention", "search_fanout_workers"):
        int_val = getattr(settings, int_name)
        if isinstance(int_val, bool) or not isinstance(int_val, int):
            raise ConfigError(f"{int_name} must be an integer")
    if settings.ollama_num_batch is not None and (
        isinstance(settings.ollama_num_batch, bool)
        or not isinstance(settings.ollama_num_batch, int)
    ):
        raise ConfigError("ollama_num_batch must be an integer")
    if not 1 <= settings.api_port <= 65535:
        raise ConfigError("api_port must be between 1 and 65535")
    if not 1 <= settings.oauth_public_port <= 65535:
        raise ConfigError("oauth_public_port must be between 1 and 65535")
    if settings.oauth_enabled and settings.oauth_public_port == settings.api_port:
        raise ConfigError("OAuth public and private listeners must use different ports")
    if settings.default_top_k <= 0:
        raise ConfigError("default_top_k must be positive")
    if settings.ollama_num_batch is not None and settings.ollama_num_batch <= 0:
        raise ConfigError("ollama_num_batch must be positive")
    if settings.search_fanout_workers < 1:
        raise ConfigError("search_fanout_workers must be a positive integer")
    if not isinstance(settings.rerank_prior, bool):
        raise ConfigError("rerank_prior must be a boolean")
    for list_name in ("cross_corpus_exclude", "unscoped_exclude"):
        patterns = getattr(settings, list_name)
        if not isinstance(patterns, list) or not all(isinstance(item, str) for item in patterns):
            raise ConfigError(f"{list_name} must be a list of strings")
    if isinstance(settings.embed_cache_max_rows, bool) or not isinstance(
            settings.embed_cache_max_rows, int):
        raise ConfigError("embed_cache_max_rows must be an integer (<= 0 disables the cap)")
    if settings.bm25_backend not in {"pickle", "sqlite"}:
        raise ConfigError("bm25_backend must be pickle or sqlite")
    for name in ("embed_model", "openai_embed_model"):
        if not str(getattr(settings, name)).strip():
            raise ConfigError(f"{name} must be non-empty")
    if settings.oauth_enabled and not settings.oauth_issuer_url:
        raise ConfigError("oauth_enabled requires an OAuth issuer URL")
    if not isinstance(settings.rest_allowed_hosts, list):
        raise ConfigError("REST allowed hosts must be a list")
    if not isinstance(settings.mcp_allowed_hosts, list):
        raise ConfigError("MCP allowed hosts must be a list")
    if not isinstance(settings.mcp_allowed_origins, list):
        raise ConfigError("MCP allowed origins must be a list")
    for allowed_host in settings.rest_allowed_hosts:
        _validate_rest_allowed_host(allowed_host)
    for allowed_host in settings.mcp_allowed_hosts:
        _validate_mcp_allowed_host(allowed_host)
    for allowed_origin in settings.mcp_allowed_origins:
        _validate_mcp_allowed_origin(allowed_origin)
    approval_token = (settings.oauth_approval_token or "").strip()
    api_token = (settings.api_token or "").strip()
    if settings.oauth_enabled and len(approval_token) < 32:
        raise ConfigError(
            "oauth_enabled requires VECGREP_OAUTH_APPROVAL_TOKEN with at least 32 characters"
        )
    if not _is_loopback_host(settings.api_host) and len(api_token) < 32:
        raise ConfigError(
            "a non-loopback api_host requires VECGREP_API_TOKEN with at least "
            "32 characters"
        )
    if settings.backup_frequency not in {"daily", "weekly"}:
        raise ConfigError("backup_frequency must be daily or weekly")
    try:
        hour, minute = (int(part) for part in settings.backup_time.split(":"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfigError("backup_time must use HH:MM") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ConfigError("backup_time must use HH:MM")
    if not 0 <= int(settings.backup_weekday) <= 6:
        raise ConfigError("backup_weekday must be between 0 and 6")
    if int(settings.backup_retention) <= 0:
        raise ConfigError("backup_retention must be positive")


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, 0o600)
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def update_config(
    updates: dict,
    *,
    confirm_qdrant: str | None = None,
) -> dict:
    """Validate and atomically persist non-secret settings.

    Unknown existing keys are retained for forward compatibility. Fields
    currently controlled by the environment stay read-only.
    """
    unknown = set(updates) - EDITABLE_FIELDS
    if unknown:
        raise ConfigError(f"Unknown or non-editable setting: {min(unknown)}")
    env_attrs = {attr for env, attr in ENV_MAP.items() if env in os.environ}
    overridden = set(updates) & env_attrs
    if overridden:
        raise ConfigError(f"Setting is controlled by environment: {min(overridden)}")

    current = load_settings()
    normalized: dict = {}
    for name, value in updates.items():
        if name in _NULLABLE_EDIT_FIELDS and (value is None or value == ""):
            value = None
        elif name in _INT_EDIT_FIELDS:
            if isinstance(value, bool):
                raise ConfigError(f"{name} must be an integer")
            try:
                value = int(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{name} must be an integer") from exc
        elif name in _BOOL_EDIT_FIELDS:
            if not isinstance(value, bool):
                raise ConfigError(f"{name} must be a boolean")
        normalized[name] = value

    if ("qdrant_url" in normalized and normalized["qdrant_url"] != current.qdrant_url
            and confirm_qdrant != normalized["qdrant_url"]):
        raise ConfigError("Qdrant URL change requires typed confirmation of the new URL")

    candidate = Settings(**{
        name: getattr(current, name)
        for name in Settings.__dataclass_fields__
    })
    for name, value in normalized.items():
        setattr(candidate, name, value)
    validate_settings(candidate)

    raw = _load_json(current.config_file)
    raw.update(normalized)
    _atomic_write_json(current.config_file, raw)
    return raw


def reset_settings() -> Settings:
    global _settings
    _settings = None
    return get_settings()


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings()
        _settings.ensure_dirs()
    return _settings
