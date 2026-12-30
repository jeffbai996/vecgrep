"""OAuth token store — the lifecycle WE own (the SDK does HTTP/PKCE/crypto).

Mint, load, expire, and revoke access tokens, refresh tokens, and authorization
codes, using the MCP SDK's data types so the provider can hand them straight to
the SDK. These tests pin the lifecycle invariants that matter for security:
expiry is enforced, revoked tokens stop loading, a code is single-use, and
scopes round-trip.
"""
from __future__ import annotations

import time

import pytest
from mcp.shared.auth import OAuthClientInformationFull
from pydantic import AnyUrl

from vecgrep.backend.auth.store import TokenStore


@pytest.fixture
def store():
    return TokenStore()


def _client(client_id: str, issued_at: int) -> OAuthClientInformationFull:
    return OAuthClientInformationFull(
        client_id=client_id,
        client_id_issued_at=issued_at,
        redirect_uris=[AnyUrl("https://example.test/callback")],
    )


# --- access tokens ---

def test_issue_and_load_access_token(store):
    at = store.issue_access_token(client_id="c1", scopes=["read"], ttl_s=3600)
    loaded = store.load_access_token(at.token)
    assert loaded is not None
    assert loaded.client_id == "c1"
    assert loaded.scopes == ["read"]


def test_expired_access_token_does_not_load(store):
    at = store.issue_access_token(client_id="c1", scopes=["read"], ttl_s=-1)  # already expired
    assert store.load_access_token(at.token) is None


def test_revoked_access_token_does_not_load(store):
    at = store.issue_access_token(client_id="c1", scopes=["read"], ttl_s=3600)
    store.revoke(at.token)
    assert store.load_access_token(at.token) is None


def test_unknown_access_token_is_none(store):
    assert store.load_access_token("never-issued") is None


def test_access_tokens_default_to_one_hour(store):
    """A leaked access token stops working within the hour; the year-long
    approval lives in the refresh token, which rotates it silently."""
    before = time.time()
    at = store.issue_access_token(client_id="c1", scopes=["read"])
    assert 3600 - 5 <= at.expires_at - before <= 3600 + 5


def test_refresh_tokens_default_to_a_year(store):
    before = time.time()
    rt = store.issue_refresh_token(client_id="c1", scopes=["read"])
    assert 365 * 86400 - 5 <= rt.expires_at - before <= 365 * 86400 + 5


def test_loading_clamps_legacy_access_tokens_to_the_current_lifetime(tmp_path):
    """State written while access tokens lived a year loads with every access
    token due within the hour; nothing is extended, and the file is rewritten
    so a restart cannot bring the old lifetime back."""
    import json
    path = tmp_path / "oauth_state.json"
    first = TokenStore(path=str(path))
    at = first.issue_access_token(client_id="c1", scopes=["read"], ttl_s=300 * 86400)
    rt = first.issue_refresh_token(client_id="c1", scopes=["read"], ttl_s=400 * 86400)
    short = first.issue_access_token(client_id="c1", scopes=["read"], ttl_s=60)
    before = time.time()
    second = TokenStore(path=str(path))
    loaded = second.load_access_token(at.token)
    assert loaded is not None and loaded.expires_at is not None and loaded.expires_at <= before + 3600 + 5
    loaded_rt = second.load_refresh_token("c1", rt.token)
    assert loaded_rt is not None and loaded_rt.expires_at is not None and loaded_rt.expires_at <= before + 365 * 86400 + 5
    loaded_short = second.load_access_token(short.token)
    assert loaded_short is not None and loaded_short.expires_at is not None and loaded_short.expires_at <= before + 60 + 5, "never extended"
    on_disk = json.loads(path.read_text())
    assert on_disk["access"][at.token]["expires_at"] <= before + 3600 + 5


# --- refresh tokens ---

def test_issue_and_load_refresh_token(store):
    rt = store.issue_refresh_token(client_id="c1", scopes=["read", "propose"])
    loaded = store.load_refresh_token("c1", rt.token)
    assert loaded is not None
    assert set(loaded.scopes) == {"read", "propose"}


def test_refresh_token_wrong_client_rejected(store):
    rt = store.issue_refresh_token(client_id="c1", scopes=["read"])
    assert store.load_refresh_token("other-client", rt.token) is None


def test_revoked_refresh_token_does_not_load(store):
    rt = store.issue_refresh_token(client_id="c1", scopes=["read"])
    store.revoke(rt.token)
    assert store.load_refresh_token("c1", rt.token) is None


# --- authorization codes (single-use) ---

def test_issue_and_consume_authorization_code(store):
    code = store.issue_authorization_code(
        client_id="c1", scopes=["read"], code_challenge="abc",
        redirect_uri="https://claude.ai/cb",
    )
    loaded = store.load_authorization_code("c1", code.code)
    assert loaded is not None
    assert loaded.code_challenge == "abc"


def test_authorization_code_is_single_use(store):
    code = store.issue_authorization_code(
        client_id="c1", scopes=["read"], code_challenge="abc",
        redirect_uri="https://claude.ai/cb",
    )
    assert store.consume_authorization_code("c1", code.code) is not None
    # second consume fails — a replayed code can't mint a second token
    assert store.consume_authorization_code("c1", code.code) is None


def test_expired_authorization_code_does_not_load(store):
    code = store.issue_authorization_code(
        client_id="c1", scopes=["read"], code_challenge="abc",
        redirect_uri="https://claude.ai/cb", ttl_s=-1,
    )
    assert store.load_authorization_code("c1", code.code) is None


# --- scope enforcement helper ---

def test_token_has_scope(store):
    at = store.issue_access_token(client_id="c1", scopes=["read"], ttl_s=3600)
    assert store.token_has_scope(at.token, "read") is True
    assert store.token_has_scope(at.token, "propose") is False


# --- dynamic-client retention bounds ---

def test_registration_at_the_unapproved_cap_is_refused_and_pending_clients_are_kept(monkeypatch):
    """Evicting the oldest pending client let one address push out a
    connector still waiting for approval (funnel review 2026-11-02)."""
    from vecgrep.backend.auth.store import RegistrationCapacityError
    monkeypatch.setattr("vecgrep.backend.auth.store._now", lambda: 100.0)
    store = TokenStore(max_unapproved_clients=2, unapproved_client_ttl_s=10_000)
    store.save_client(_client("authorized", 1))
    store.issue_access_token("authorized", ["read"])

    store.save_client(_client("unapproved-old", 2))
    store.save_client(_client("unapproved-new", 3))
    with pytest.raises(RegistrationCapacityError):
        store.save_client(_client("unapproved-newest", 4))

    assert set(store.clients()) == {"authorized", "unapproved-old", "unapproved-new"}


def test_unapproved_registrations_expire_after_an_hour_by_default(monkeypatch):
    now = [10_000.0]
    monkeypatch.setattr("vecgrep.backend.auth.store._now", lambda: now[0])
    store = TokenStore()
    store.save_client(_client("pending", 10_000))
    now[0] += 3601
    store.save_client(_client("later", 13_601))
    assert store.get_client("pending") is None


def test_expired_unapproved_clients_are_pruned(monkeypatch):
    monkeypatch.setattr("vecgrep.backend.auth.store._now", lambda: 1_000.0)
    store = TokenStore(max_unapproved_clients=5, unapproved_client_ttl_s=60)
    store.save_client(_client("stale", 900))
    store.save_client(_client("fresh", 1_000))

    assert store.get_client("stale") is None
    assert store.get_client("fresh") is not None


# ----- admin surface (inventory panel) -----

def test_counts_reflect_live_tokens(store):
    store.issue_access_token("c1", ["read"])
    store.issue_access_token("c1", ["read"])
    store.issue_refresh_token("c1", ["read"])
    store.issue_access_token("c2", ["read"])
    c = store.counts()
    assert c["access"] == 3
    assert c["refresh"] == 1
    assert c["by_client"]["c1"]["access"] == 2


def test_revoke_client_kills_all_its_tokens(store):
    a1 = store.issue_access_token("c1", ["read"])
    r1 = store.issue_refresh_token("c1", ["read"])
    a2 = store.issue_access_token("c2", ["read"])
    assert store.revoke_client("c1") == 2
    assert store.load_access_token(a1.token) is None
    assert store.load_refresh_token("c1", r1.token) is None
    assert store.load_access_token(a2.token) is not None


# ----- refresh-token families (replay of a rotated token revokes the approval) -----

def test_rotated_refresh_token_replacement_works(store):
    at, rt = store.issue_token_pair("c1", ["read", "propose"])
    pair = store.rotate_refresh_token("c1", rt.token, ["read"])
    assert pair is not None
    new_at, new_rt = pair
    assert store.load_access_token(new_at.token).scopes == ["read"]
    assert store.load_refresh_token("c1", new_rt.token).scopes == ["read"]
    assert store.load_access_token(at.token) is not None, "rotation leaves access tokens alone"
    second = store.rotate_refresh_token("c1", new_rt.token, ["read"])
    assert second is not None, "the replacement rotates in turn"
    # presenting the retired token again is a replay (pinned below)
    assert store.load_refresh_token("c1", rt.token) is None


def test_replaying_a_rotated_refresh_token_revokes_its_family(store):
    at, rt = store.issue_token_pair("c1", ["read"])
    new_at, new_rt = store.rotate_refresh_token("c1", rt.token, ["read"])
    other_at, other_rt = store.issue_token_pair("c1", ["read"])

    assert store.rotate_refresh_token("c1", rt.token, ["read"]) is None
    assert store.load_access_token(at.token) is None
    assert store.load_access_token(new_at.token) is None
    assert store.load_refresh_token("c1", new_rt.token) is None
    # a second approval of the same client is a separate family
    assert store.load_access_token(other_at.token) is not None
    assert store.load_refresh_token("c1", other_rt.token) is not None


def test_loading_a_rotated_refresh_token_revokes_its_family(store):
    """The SDK loads the presented token before it exchanges it, so the replay
    signal is acted on at load time too."""
    _at, rt = store.issue_token_pair("c1", ["read"])
    new_at, new_rt = store.rotate_refresh_token("c1", rt.token, ["read"])
    assert store.load_refresh_token("c1", rt.token) is None
    assert store.load_access_token(new_at.token) is None
    assert store.load_refresh_token("c1", new_rt.token) is None


def test_replay_by_another_client_revokes_nothing(store):
    _at, rt = store.issue_token_pair("c1", ["read"])
    new_at, new_rt = store.rotate_refresh_token("c1", rt.token, ["read"])
    assert store.rotate_refresh_token("c2", rt.token, ["read"]) is None
    assert store.load_refresh_token("c2", rt.token) is None
    assert store.load_access_token(new_at.token) is not None
    assert store.load_refresh_token("c1", new_rt.token) is not None


def test_rotation_cannot_widen_scopes(store):
    _at, rt = store.issue_token_pair("c1", ["read"])
    assert store.rotate_refresh_token("c1", rt.token, ["read", "propose"]) is None
    assert store.load_refresh_token("c1", rt.token) is not None, "a refused widening consumes nothing"


def test_revoking_a_refresh_token_revokes_its_family_access_tokens(store):
    at, rt = store.issue_token_pair("c1", ["read"])
    new_at, new_rt = store.rotate_refresh_token("c1", rt.token, ["read"])
    other_at, other_rt = store.issue_token_pair("c1", ["read"])
    store.revoke(new_rt.token)
    assert store.load_refresh_token("c1", new_rt.token) is None
    assert store.load_access_token(at.token) is None
    assert store.load_access_token(new_at.token) is None
    assert store.load_access_token(other_at.token) is not None
    assert store.load_refresh_token("c1", other_rt.token) is not None


def test_revoking_an_access_token_leaves_its_family(store):
    at, rt = store.issue_token_pair("c1", ["read"])
    store.revoke(at.token)
    assert store.load_access_token(at.token) is None
    assert store.load_refresh_token("c1", rt.token) is not None


def test_access_token_loads_are_unchanged(store):
    at = store.issue_access_token("c1", ["read", "propose"], ttl_s=3600, resource="https://r.test/mcp")
    _pair_at, rt = store.issue_token_pair("c1", ["read"])
    store.rotate_refresh_token("c1", rt.token, ["read"])
    loaded = store.load_access_token(at.token)
    assert loaded is not None
    assert (loaded.token, loaded.client_id, loaded.scopes, loaded.expires_at, loaded.resource) == (
        at.token, "c1", ["read", "propose"], at.expires_at, "https://r.test/mcp")
    assert store.token_has_scope(at.token, "propose") is True


def test_replay_is_detected_after_a_restart(tmp_path):
    path = str(tmp_path / "oauth_state.json")
    first = TokenStore(path=path)
    _at, rt = first.issue_token_pair("c1", ["read"])
    rotated = first.rotate_refresh_token("c1", rt.token, ["read"])
    assert rotated is not None
    new_at, new_rt = rotated
    second = TokenStore(path=path)
    assert second.load_refresh_token("c1", new_rt.token) is not None
    assert second.rotate_refresh_token("c1", rt.token, ["read"]) is None
    assert second.load_access_token(new_at.token) is None
    assert second.load_refresh_token("c1", new_rt.token) is None
    third = TokenStore(path=path)
    assert third.load_refresh_token("c1", new_rt.token) is None, "the revocation is persisted"


def _legacy_state(path, now):
    """The state shape written before families existed."""
    import json

    def tok(token, client, ttl):
        return {"token": token, "client_id": client, "scopes": ["read"],
                "expires_at": int(now + ttl), "resource": None}

    state = {
        "access": {"vgat_legacy-a": tok("vgat_legacy-a", "c1", 1800)},
        "refresh": {
            "vgrt_legacy-1": tok("vgrt_legacy-1", "c1", 400 * 86400),
            "vgrt_legacy-2": tok("vgrt_legacy-2", "c2", 30 * 86400),
        },
        "clients": {},
    }
    path.write_text(json.dumps(state))


def test_legacy_state_without_families_loads_rotates_and_is_rewritten(tmp_path):
    import json
    path = tmp_path / "oauth_state.json"
    before = time.time()
    _legacy_state(path, before)

    store = TokenStore(path=str(path))
    assert store.load_access_token("vgat_legacy-a") is not None
    legacy = store.load_refresh_token("c1", "vgrt_legacy-1")
    assert legacy is not None
    assert legacy.expires_at is not None and legacy.expires_at <= before + 365 * 86400 + 5, "the lifetime clamp still applies"
    assert store.load_refresh_token("c2", "vgrt_legacy-2") is not None

    on_disk = json.loads(path.read_text())
    families = on_disk["families"]
    assert len(families) == 2, "each legacy refresh token gets its own family"
    assert {r["family"] for r in on_disk["refresh"].values()} == set(families)
    assert on_disk["access"]["vgat_legacy-a"]["family"] == on_disk["refresh"]["vgrt_legacy-1"]["family"]

    rotated = store.rotate_refresh_token("c1", "vgrt_legacy-1", ["read"])
    assert rotated is not None
    new_at, new_rt = rotated
    assert store.load_refresh_token("c1", new_rt.token) is not None

    restarted = TokenStore(path=str(path))
    assert restarted.rotate_refresh_token("c1", "vgrt_legacy-1", ["read"]) is None
    assert restarted.load_access_token(new_at.token) is None
    assert restarted.load_refresh_token("c1", new_rt.token) is None
    assert restarted.load_access_token("vgat_legacy-a") is None
    assert restarted.load_refresh_token("c2", "vgrt_legacy-2") is not None, "other families untouched"


def test_legacy_load_keeps_every_live_token(tmp_path):
    path = tmp_path / "oauth_state.json"
    _legacy_state(path, time.time())
    store = TokenStore(path=str(path))
    counts = store.counts()
    assert (counts["access"], counts["refresh"], counts["families"]) == (1, 2, 2)
    again = TokenStore(path=str(path)).counts()
    assert (again["access"], again["refresh"], again["families"]) == (1, 2, 2)


def test_revoke_client_drops_its_families(store):
    store.issue_token_pair("c1", ["read"])
    store.issue_token_pair("c2", ["read"])
    store.revoke_client("c1")
    assert store.counts()["families"] == 1


def test_google_connector_access_tokens_match_refresh_lifetime(tmp_path):
    """Google's Gemini web MCP proxy caches bearer tokens across worker pools
    without refreshing 1-hour access tokens on chat turns."""
    path = tmp_path / "oauth_state.json"
    store = TokenStore(path=str(path))
    google = OAuthClientInformationFull(
        client_id="google-1",
        client_name="Google",
        redirect_uris=[AnyUrl("https://oauth-redirect.googleusercontent.com/r/custom-mcp")],
    )
    store.save_client(google)
    before = time.time()
    at, rt = store.issue_token_pair("google-1", ["read"])
    assert at.expires_at is not None and at.expires_at >= before + 365 * 86400 - 5
    rotated = store.rotate_refresh_token("google-1", rt.token, ["read"])
    assert rotated is not None
    rotated_at, _ = rotated
    assert rotated_at.expires_at is not None and rotated_at.expires_at >= before + 365 * 86400 - 5
    reloaded = TokenStore(path=str(path))
    loaded_at = reloaded.load_access_token(rotated_at.token)
    assert loaded_at is not None and loaded_at.expires_at is not None and loaded_at.expires_at >= before + 365 * 86400 - 5


def test_load_access_token_reloads_when_state_file_changes_on_disk(tmp_path):
    path = tmp_path / "oauth_state.json"
    writer = TokenStore(path=str(path))
    reader = TokenStore(path=str(path))
    at = writer.issue_access_token("c1", ["read"])
    assert reader.load_access_token(at.token) is not None



def test_a_clients_access_tokens_are_capped_at_sixteen(store):
    """Rotation leaves earlier access tokens to expire on their own, so an
    approved client rotating in a loop would otherwise grow the state."""
    first = [store.issue_access_token("c1", ["read"], ttl_s=3600 + i) for i in range(20)]
    other = store.issue_access_token("c2", ["read"], ttl_s=3600)
    live = [at for at in first if store.load_access_token(at.token) is not None]
    assert len(live) == 16
    assert live == first[4:], "the soonest-expiring go first"
    assert store.load_access_token(other.token) is not None, "another client's tokens are untouched"


def test_two_writers_on_one_state_file_do_not_collide(tmp_path):
    """Two processes holding the same state file used to write one fixed
    .tmp path, and the second os.replace found it gone."""
    import json
    import threading

    path = tmp_path / "oauth_state.json"
    stores = [TokenStore(path=str(path)), TokenStore(path=str(path))]
    errors: list[BaseException] = []

    def mint(store: TokenStore, name: str) -> None:
        try:
            for _ in range(40):
                store.issue_access_token(name, ["read"], ttl_s=3600)
        except BaseException as exc:  # noqa: BLE001 -- the test reports any failure below
            errors.append(exc)

    threads = [threading.Thread(target=mint, args=(st, f"c{i}")) for i, st in enumerate(stores)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    remaining = {p.name for p in tmp_path.iterdir()}
    assert "oauth_state.json" in remaining
    assert remaining <= {"oauth_state.json", "oauth_state.json.lock"}, "no temporary file is left behind"
    json.loads(path.read_text())


def test_external_revocation_invalidates_cache_and_is_not_resurrected_on_save(tmp_path):
    path = str(tmp_path / "oauth_state.json")
    writer = TokenStore(path=path)
    cached = TokenStore(path=path)

    at1, rt1 = writer.issue_token_pair("c1", ["read"])
    # Warm cached instance's in-memory dicts.
    assert cached.load_access_token(at1.token) is not None
    assert cached.load_refresh_token("c1", rt1.token) is not None

    # External process revokes the access token.
    writer.revoke(at1.token)
    assert cached.load_access_token(at1.token) is None

    # Next mutation on `cached` must not resurrect `at1` on disk.
    at2 = cached.issue_access_token("c2", ["read"])
    reloaded = TokenStore(path=path)
    assert reloaded.load_access_token(at1.token) is None
    assert reloaded.load_access_token(at2.token) is not None

    # External client revocation invalidates cached refresh token and stays revoked after save.
    writer.revoke_client("c1")
    assert cached.load_refresh_token("c1", rt1.token) is None
    cached.save_client(_client("c3", int(time.time())))
    reloaded2 = TokenStore(path=path)
    assert reloaded2.load_refresh_token("c1", rt1.token) is None
    assert reloaded2.get_client("c3") is not None


def test_deleting_or_corrupting_state_file_clears_cached_tokens(tmp_path):
    path = tmp_path / "oauth_state.json"
    store = TokenStore(path=str(path))
    at, rt = store.issue_token_pair("c1", ["read"])
    store.save_client(_client("c1", int(time.time())))
    assert store.load_access_token(at.token) is not None

    # Deleting the state file clears in-memory dicts.
    path.unlink()
    assert store.load_access_token(at.token) is None
    assert store.load_refresh_token("c1", rt.token) is None
    assert store.get_client("c1") is None

    # Re-seed and corrupt on disk: reload clears in-memory dicts (fail closed).
    at2, rt2 = store.issue_token_pair("c1", ["read"])
    assert store.load_access_token(at2.token) is not None
    path.write_text("{corrupt")
    assert store.load_access_token(at2.token) is None
    assert store.load_refresh_token("c1", rt2.token) is None


def test_token_store_state_lock_excludes_other_process(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "oauth_state.json"
    store = TokenStore(path=str(path))
    store.issue_access_token("c1", ["read"])

    # While holding _state_lock(), another process must see EWOULDBLOCK on <path>.lock.
    lock_path = str(path) + ".lock"
    with store._state_lock():
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import fcntl, sys\n"
                    f"fh = open({lock_path!r}, 'r+')\n"
                    "try:\n"
                    "  fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "  sys.exit(2)\n"
                    "except BlockingIOError:\n"
                    "  sys.exit(0)\n"
                ),
            ],
            check=False,
        )
        assert proc.returncode == 0
