"""Contract test for BT-24: QdrantStore must invalidate stale _known_collections cache after out-of-band collection drop."""
from __future__ import annotations

from vecgrep.backend.store.qdrant_store import QdrantStore


def test_bt24_qdrant_store_recovers_after_out_of_band_collection_drop() -> None:
    store = QdrantStore(None)
    store.ensure_collection("bt24_corpus", 4)
    assert store._has_collection("bt24_corpus") is True

    # Simulate another process (e.g. CLI delete-corpus) dropping the collection
    # directly on Qdrant without going through this QdrantStore instance.
    store.client.delete_collection("bt24_corpus")

    # Subsequent ensure_collection + upsert must recreate the collection rather
    # than trusting the stale _known_collections cache and failing with 404/ValueError.
    store.ensure_collection("bt24_corpus", 4)
    store.upsert(
        "bt24_corpus",
        ["00000000-0000-0000-0000-000000000001"],
        [[0.1, 0.2, 0.3, 0.4]],
        [{"source": "doc.md", "text": "hello"}],
    )
    assert store.count("bt24_corpus") == 1
