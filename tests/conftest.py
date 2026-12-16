"""Shared fixtures.

Tests use a deterministic fake embedding backend instead of Ollama/OpenAI
so they're hermetic and fast. Each test gets a fresh VECGREP_HOME under
tmp_path, isolated from any real ~/.vecgrep on the dev box.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

# NumPy is imported by the service. One BLAS thread per worker also leaves
# room for tests that start a fresh interpreter under xdist.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from vecgrep.backend import config as cfg_mod
from vecgrep.backend.embed.base import EmbedBackend
from vecgrep.backend.service import VecgrepService


class StubEmbed(EmbedBackend):
    """Tiny deterministic embed backend with a configurable identity.

    Vector is derived from text content so semantically related strings
    score together, but the function is stable across runs (no RNG).
    """

    name = "stub"
    model = "stub-1"
    dim = 16
    calls = 0

    def __init__(self, name: str = "stub", model: str = "stub-1", dim: int = 16) -> None:
        type(self).calls = 0
        self.name = name
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        type(self).calls += 1
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            # Codepoint-based: similar prefixes -> similar vectors.
            for i, ch in enumerate(t.lower()[: self.dim]):
                v[i] = (ord(ch) - 96) / 26.0 if ch.isalpha() else (ord(ch) % 26) / 26.0
            out.append(v)
        return out


@pytest.fixture(autouse=True)
def _isolated_reranker(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The cross-encoder score cache is module state and outlives a test.

    Left alone, one test that scores ("q", five chunks) makes the next test
    that expects those pairs to reach the model see nothing but hits -- found
    the day the cache landed, when test_rerank_memory_bounds's
    "released even when scoring raises" stopped raising because nothing was
    scored. Every test starts with an empty cache.
    """
    from vecgrep.backend import rerank

    # HTTP lifespan tests must not load model weights into shared caches.
    monkeypatch.setattr(rerank, "warm_at_boot", lambda: False)
    rerank.clear_score_cache()
    yield
    rerank.clear_score_cache()


# The Google connector redirects the OAuth tests register. Production pins the
# owner's own Gemini redirects the same way, in OAUTH_GOOGLE_REDIRECT_URIS.
PINNED_GOOGLE_REDIRECTS = [
    "https://oauth-redirect.googleusercontent.com/r/custom-mcp",
    *(f"https://{host}.googleusercontent.com/{kind}/user_bound_custom-mcp-host_example"
      for kind in ("r", "a")
      for host in ("oauth-redirect-sandbox", "oauth-redirect-test", "oauth-redirect")),
]


@pytest.fixture(autouse=True)
def _pinned_google_connector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OAUTH_GOOGLE_REDIRECT_URIS", " ".join(PINNED_GOOGLE_REDIRECTS))


@pytest.fixture(scope="session", autouse=True)
def _tokenizer_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Give each worker its own writable tiktoken cache."""
    cache = tmp_path_factory.mktemp("tiktoken")
    default_cache = str(Path(tempfile.gettempdir()) / "data-gym-cache")
    existing = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR", default_cache))
    if existing:
        # Reuse the public vocabulary when cached. Tiktoken verifies its hash
        # and handles any replacement inside the worker's directory.
        url = b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        key = hashlib.sha1(url, usedforsecurity=False).hexdigest()
        source = Path(existing) / key
        if source.is_file():
            shutil.copyfile(source, cache / key)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
        yield


@pytest.fixture(autouse=True)
def vg_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate VECGREP_HOME per test. Resets the config singleton so the
    new env var actually wins.
    """
    home = tmp_path / "vg"
    # An inherited endpoint or credential must never redirect a test to a
    # running instance, even when that test forgot to request this fixture.
    for key in list(os.environ):
        if key.startswith("VECGREP_") or key == "OPENAI_API_KEY":
            monkeypatch.delenv(key)
    monkeypatch.setenv("VECGREP_HOME", str(home))
    # Embedding receipts and route rows go to a shared database outside
    # VECGREP_HOME; a test batch must never land in the operator's copy.
    monkeypatch.setenv("LOCAL_LLM_USAGE_DB", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setattr(cfg_mod, "_settings", None)
    original_init = cfg_mod.Settings.__init__

    def isolated_init(settings, *args, **kwargs):
        original_init(settings, *args, **kwargs)
        assert settings.home.resolve().is_relative_to(tmp_path.resolve()), (
            "Settings home resolves outside the test directory"
        )

    monkeypatch.setattr(cfg_mod.Settings, "__init__", isolated_init)
    yield home


@pytest.fixture
def stub_backend() -> StubEmbed:
    return StubEmbed()


@pytest.fixture
def svc(vg_home: Path, stub_backend: StubEmbed) -> Iterator[VecgrepService]:
    """An in-memory service for tests that exercise one service instance."""
    service = VecgrepService(ephemeral=True)
    service._backend_cache["auto"] = stub_backend
    try:
        yield service
    finally:
        service.store.client.close()


@pytest.fixture
def persistent_svc(vg_home: Path, stub_backend: StubEmbed) -> Iterator[VecgrepService]:
    """A disk-backed service for persistence, recovery and embedding cache tests."""
    from vecgrep.backend.embed.cache import CachedBackend

    s = VecgrepService(ephemeral=False)
    assert s._embed_cache is not None
    s._backend_cache["auto"] = CachedBackend(stub_backend, s._embed_cache)
    try:
        yield s
    finally:
        s.store.client.close()


@pytest.fixture
def make_doc(tmp_path: Path):
    """Factory for creating temp source files inside tmp_path."""

    def _make(name: str, content: str) -> Path:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return p

    return _make
