"""VecgrepOAuthProvider — implements the MCP SDK's OAuthAuthorizationServerProvider.

Wires the 9 SDK interface methods to the TokenStore. The SDK owns the HTTP
routes and PKCE: its /token route verifies the client's code_verifier against
the stored code_challenge BEFORE calling exchange_authorization_code, so this
provider only stores the challenge and mints tokens for a code the SDK already
validated. Dynamic client registration is supported (claude.ai self-registers).
"""
from __future__ import annotations

from urllib.parse import unquote, urlsplit

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from .redirects import (
    authorization_response_uri,
    resolve_redirect,
    validate_redirect_uri,
)
from .scopes import (
    MCP_READ_ONLY,
    VALID_SCOPES,
    UnsupportedScope,
    effective_scopes,
    is_ro_resource,
)
from .store import _ACCESS_TTL_S, RegistrationCapacityError, TokenStore, _is_google_connector


def _has_unsafe_resource_path(resource: str | None) -> bool:
    if not resource:
        return False
    raw_path = urlsplit(str(resource)).path or ""
    if "%2f" in raw_path.lower() or "%5c" in raw_path.lower() or "\\" in raw_path:
        return True
    unquoted = unquote(raw_path)
    if "\\" in unquoted or "\x00" in unquoted:
        return True
    return ".." in raw_path.split("/") or ".." in unquoted.split("/")


def _same_origin_resource(requested: str | None, configured: str | None) -> bool:
    if not requested or not configured or _has_unsafe_resource_path(requested):
        return False
    req = urlsplit(str(requested))
    cfg = urlsplit(str(configured))
    return bool(
        req.scheme
        and req.netloc
        and (req.scheme.lower(), req.netloc.lower()) == (cfg.scheme.lower(), cfg.netloc.lower())
    )


def _matches_resource_or_ro(requested: str | None, configured: str | None) -> bool:
    if not requested or not configured:
        return False
    req = str(requested).rstrip("/")
    cfg = str(configured).rstrip("/")
    return req == cfg or req == f"{cfg}/ro"


def _matches_token_resource(token_resource: str | None, expected_resource: str) -> bool:
    """Compare RFC 8707 token audience against the configured resource URL."""
    from pydantic import AnyHttpUrl, ValidationError

    try:
        normalized_token = str(AnyHttpUrl(token_resource or ""))
        normalized_expected = str(AnyHttpUrl(expected_resource))
    except ValidationError:
        return False
    return normalized_token.removesuffix("/") == normalized_expected.removesuffix("/")


class VecgrepOAuthProvider(OAuthAuthorizationServerProvider):
    """Embedded auth server behind the HTTP owner-approval middleware.

    Dynamic registration is intentionally open for standards-compliant MCP
    clients, but the web layer must verify the vecgrep owner's approval token
    before this provider is reached. Scope model: read / propose. confirm is
    never a scope — it stays a human action off-protocol.
    """

    def __init__(self, valid_scopes: list[str] | None = None,
                 *, resource: str | None = None) -> None:
        import os
        # persisted when VECGREP_OAUTH_STATE_FILE is set (the service env does)
        self.store = TokenStore(
            path=os.environ.get("VECGREP_OAUTH_STATE_FILE", "").strip() or None,
            default_resource=resource,
        )
        self.resource = resource
        self.valid_scopes = list(VALID_SCOPES if valid_scopes is None else valid_scopes)

    @property
    def _clients(self) -> dict[str, OAuthClientInformationFull]:
        return self.store.clients()

    # ----- client registration -----
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self.store.get_client(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        try:
            if not client_info.redirect_uris:
                raise ValueError("missing redirect URIs")
            for uri in client_info.redirect_uris:
                validate_redirect_uri(str(uri))
        except ValueError as exc:
            raise RegistrationError("invalid_redirect_uri", "Invalid redirect URI") from exc
        try:
            self.store.save_client(client_info)
        except RegistrationCapacityError as exc:
            raise RegistrationError("invalid_client_metadata",
                                    "Registration capacity reached; try again later") from exc

    # ----- authorize: issue a code, redirect back to the client -----
    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        assert client.client_id is not None
        try:
            resolved = resolve_redirect(client, str(params.redirect_uri)
                                        if params.redirect_uri_provided_explicitly else None)
            if resolved != str(params.redirect_uri):
                raise ValueError("redirect changed")
        except ValueError as exc:
            raise AuthorizeError("invalid_request", "Invalid redirect URI") from exc
        requested_resource = str(params.resource) if params.resource else None
        if _has_unsafe_resource_path(requested_resource):
            raise AuthorizeError("invalid_request", "wrong OAuth resource")
        allow_ro = _matches_resource_or_ro(requested_resource, self.resource)
        allow_sibling = _is_google_connector(client) and _same_origin_resource(params.resource, self.resource)
        if self.resource and params.resource not in (None, self.resource) and not allow_ro and not allow_sibling:
            # RFC 8707 names this invalid_target, but the SDK validates error
            # codes against a list without it and would answer server_error.
            raise AuthorizeError("invalid_request", "wrong OAuth resource")
        is_ro = is_ro_resource(requested_resource)
        raw_scopes = params.scopes
        if _is_google_connector(client) and raw_scopes:
            mapped = [
                "read" if s.endswith(".read") else ("propose" if s.endswith(".write") else s)
                for s in raw_scopes
                if s != "offline_access"
            ]
            raw_scopes = list(dict.fromkeys(mapped)) or ["read"]
        allowed_scopes = (
            [s for s in self.valid_scopes if s == "read"]
            if is_ro
            else self.valid_scopes
        )
        try:
            scopes = effective_scopes(
                raw_scopes,
                valid_scopes=allowed_scopes,
            )
        except UnsupportedScope as exc:
            raise AuthorizeError("invalid_scope", str(exc)) from exc
        if is_ro:
            target_resource = (
                f"{self.resource.rstrip('/')}/ro"
                if self.resource
                else requested_resource
            )
        else:
            target_resource = (
                self.resource
                if (allow_ro or allow_sibling)
                else (params.resource or self.resource)
            )
        code = self.store.issue_authorization_code(
            client_id=client.client_id,
            scopes=scopes,
            code_challenge=params.code_challenge,
            redirect_uri=resolved,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=target_resource,
        )
        # Redirect the resource owner's browser back to the client with the
        # code and state, preserving the validated callback including its query.
        return authorization_response_uri(
            resolved, code=code.code, state=params.state
        )

    # ----- authorization code -----
    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        assert client.client_id is not None
        return self.store.load_authorization_code(client.client_id, authorization_code)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        assert client.client_id is not None
        # Single-use: consume so the code can't be replayed for a second token.
        # (The SDK already verified PKCE before we got here.)
        ac = self.store.consume_authorization_code(client.client_id, authorization_code.code)
        if ac is None:
            from mcp.server.auth.provider import TokenError
            raise TokenError("invalid_grant", "authorization code invalid or already used")
        # The approval starts a token family; every rotation stays in it.
        at, rt = self.store.issue_token_pair(client.client_id, ac.scopes, resource=ac.resource)
        return _oauth_token(at, rt)

    # ----- refresh token -----
    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        assert client.client_id is not None
        # A refresh token this client already rotated revokes its family here,
        # before the SDK answers invalid_grant.
        return self.store.load_refresh_token(client.client_id, refresh_token)

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        assert client.client_id is not None
        resource = getattr(refresh_token, "resource", None)
        is_ro = is_ro_resource(resource)
        if self.resource:
            expected_resource = (
                f"{self.resource.rstrip('/')}/ro" if is_ro else self.resource
            )
            if not _matches_token_resource(resource, expected_resource):
                from mcp.server.auth.provider import TokenError

                raise TokenError("invalid_grant", "refresh grant has no matching resource")
        # Reject before minting; filtering an invalid request must never renew
        # the original authority. Successor refresh grants stay narrowed too.
        allowed_scopes = (
            [s for s in self.valid_scopes if s == "read"]
            if is_ro
            else self.valid_scopes
        )
        granted = list(scopes or refresh_token.scopes)
        if (
            not granted
            or not set(granted).issubset(refresh_token.scopes)
            or not set(granted).issubset(allowed_scopes)
        ):
            from mcp.server.auth.provider import TokenError

            raise TokenError("invalid_scope", "unsupported requested scope")
        # Consume and reissue in one store call. A token already rotated means
        # a second copy exists: the store revokes its whole family and nothing
        # is minted.
        pair = self.store.rotate_refresh_token(client.client_id, refresh_token.token, granted)
        if pair is None:
            from mcp.server.auth.provider import TokenError

            raise TokenError("invalid_grant", "refresh token invalid or already used")
        at, rt = pair
        return _oauth_token(at, rt)

    # ----- access token (also the verify path the bearer middleware uses) -----
    async def load_access_token(self, token: str) -> AccessToken | None:
        at = self.store.load_access_token(token)
        if at is None:
            return None
        if self.resource:
            if _matches_token_resource(at.resource, self.resource):
                return at
            ro_resource = f"{self.resource.rstrip('/')}/ro"
            if (
                MCP_READ_ONLY.get()
                and _matches_token_resource(at.resource, ro_resource)
                and set(at.scopes).issubset({"read"})
            ):
                return at
            return None
        return at

    # ----- revocation -----
    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        self.store.revoke(token.token)


def _oauth_token(at: AccessToken, rt: RefreshToken) -> OAuthToken:
    from .store import _now
    expires_in = max(1, round(at.expires_at - _now())) if at.expires_at is not None else _ACCESS_TTL_S
    return OAuthToken(
        access_token=at.token,
        token_type="Bearer",
        expires_in=expires_in,
        scope=" ".join(at.scopes),
        refresh_token=rt.token,
    )
