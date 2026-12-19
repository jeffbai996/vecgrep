"""Contract test for BT-07: vecgrep TokenStore must fsync oauth_state.json before replace and guard state under _save_lock."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from mcp.shared.auth import OAuthClientInformationFull

from vecgrep.backend.auth.store import TokenStore


def test_bt07_token_store_fsyncs_and_guards_concurrent_ops(tmp_path: Path, monkeypatch) -> None:
    state_path = tmp_path / "oauth_state.json"
    store = TokenStore(path=str(state_path))

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)

    client = OAuthClientInformationFull(
        client_id="client-bt07",
        client_secret=None,
        redirect_uris=["https://example.test/cb"],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    store.save_client(client)
    assert len(fsync_calls) >= 1, (
        "TokenStore._save_unlocked() replaced oauth_state.json without calling os.fsync() on the temp file"
    )

    # Verify concurrent dict mutations and reads hold _save_lock without RuntimeError
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for i in range(40):
                cid = f"c-{i % 16}"
                c = OAuthClientInformationFull(
                    client_id=cid,
                    client_secret=None,
                    redirect_uris=["https://example.test/cb"],
                    grant_types=["authorization_code", "refresh_token"],
                    response_types=["code"],
                    token_endpoint_auth_method="none",
                )
                store.save_client(c)
                store.revoke_client(cid)
        except BaseException as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(80):
                store.counts()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors, f"concurrent TokenStore operations raised: {errors!r}"
