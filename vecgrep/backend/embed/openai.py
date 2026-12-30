from __future__ import annotations

import math

from .base import EmbedBackend, EmbedBackendError

# OpenAI's text-embedding-3-small returns 1536 by default.
_KNOWN_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


_DEFAULT_TIMEOUT_S = 30.0
_DEFAULT_MAX_RETRIES = 1


class OpenAIBackend(EmbedBackend):
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout: float = _DEFAULT_TIMEOUT_S,
        max_retries: int = _DEFAULT_MAX_RETRIES,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise EmbedBackendError(
                "openai package not installed. Install with `pip install vecgrep[openai]`."
            ) from e

        self.model = model
        self._client = OpenAI(
            api_key=api_key, timeout=timeout, max_retries=max_retries
        )
        self.dim = _KNOWN_DIMS.get(model) or self._probe_dim()

    def _probe_dim(self) -> int:
        return len(self.embed_one("probe"))

    def close(self) -> None:
        closer = getattr(self._client, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001, S110 -- best-effort resource cleanup
                pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = self._client.embeddings.create(model=self.model, input=texts)
        except Exception as e:
            raise EmbedBackendError(f"OpenAI embeddings request failed: {e}") from e
        data = getattr(resp, "data", None)
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbedBackendError(
                f"OpenAI embeddings returned {len(data) if isinstance(data, list) else 'invalid'} "
                f"rows for {len(texts)} inputs"
            )
        indexed: list[tuple[int, object]] = []
        for item in data:
            idx = getattr(item, "index", None)
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise EmbedBackendError("OpenAI embeddings response missing valid item index")
            indexed.append((idx, getattr(item, "embedding", None)))
        if sorted(idx for idx, _ in indexed) != list(range(len(texts))):
            raise EmbedBackendError("OpenAI embeddings response indices are not contiguous 0..n-1")
        indexed.sort(key=lambda pair: pair[0])
        expected_dim = getattr(self, "dim", None)
        out: list[list[float]] = []
        for _idx, vec in indexed:
            if not (isinstance(vec, list) and bool(vec)):
                raise EmbedBackendError("OpenAI embeddings returned an empty or malformed vector")
            if expected_dim is not None and len(vec) != expected_dim:
                raise EmbedBackendError(
                    f"OpenAI embeddings returned dim={len(vec)}, expected {expected_dim}"
                )
            if not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in vec
            ):
                raise EmbedBackendError("OpenAI embeddings returned non-finite values")
            out.append(vec)
        return out
