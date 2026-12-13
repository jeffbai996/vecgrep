# OAuth on the MCP endpoint — setup guide

vecgrep can gate untrusted `/mcp` traffic with **OAuth 2.1**, using an embedded
authorization server. You want this in exactly one situation: **a remote MCP
client that speaks OAuth needs to reach your vecgrep over the public
internet** — the main example being claude.ai's custom connectors. If your
only clients are local (Claude Code over stdio, tools on your tailnet), you
can leave it off and keep using network trust. When OAuth is enabled for a
public connector, direct loopback clients and authenticated Tailscale Serve
users retain network trust on the private listener; public ingress never does.

## TL;DR — enabling it

```bash
# 1. Three env vars on the serve process (systemd unit, EnvironmentFile, shell):
VECGREP_OAUTH_ENABLED=1
VECGREP_OAUTH_ISSUER_URL=https://<your-public-host>/mcp   # the URL clients dial
VECGREP_OAUTH_APPROVAL_TOKEN=<strong random owner approval code>
VECGREP_OAUTH_PUBLIC_PORT=8766   # public proxy upstream; private clients stay on 8765
# Optional: offer public-browser requests a verified one-tap approval route.
# Same HTTPS hostname as the issuer, a different private Serve port.
VECGREP_OAUTH_TAILNET_APPROVAL_URL=https://<your-public-host>:8444/oauth/unlock
# Optional master rollback: false requires OAuth for every MCP request.
VECGREP_OAUTH_LOOPBACK_BYPASS=true
# Optional: false also requires OAuth for authenticated Tailscale Serve users.
VECGREP_OAUTH_TAILSCALE_IDENTITY_BYPASS=true
# Optional only for additional private proxy names or browser origins:
VECGREP_MCP_ALLOWED_HOSTS=private-proxy.example:8443
VECGREP_MCP_ALLOWED_ORIGINS=https://app.example

# 2. Restart `vecgrep serve`.

# 3. Point the client at https://<your-public-host>/mcp and connect.
#    claude.ai: Settings → Connectors → Add custom connector → paste the URL.
#    It discovers the auth server, registers itself, and opens a browser prompt.
#    Browsers go directly to Tailscale Serve for one approval; other sessions
#    use the owner approval code. There is no client ID to pre-provision.
```

Registration without a scope allows a client to request any supported scope
later. It grants no access: owner approval and PKCE remain required. Explicit
registration scopes stay restricted, and authorization without a scope still
grants only `read`.

For ChatGPT and other clients with tool-level authorization, HTTP tool discovery
declares `read` for queries and `read propose` for mutations. A read-only token
calling a mutation receives an MCP `isError` result with an
`mcp/www_authenticate` challenge requesting `read propose`; the tool does not
execute. Refresh the client's tool definitions after updating the server, then
approve the additional scope through the normal OAuth flow. Reconnecting with
an explicit `scope=read` will still produce a read-only token. Neither discovery
nor the challenge grants permissions or changes existing tokens.

Point every public TLS proxy route at `127.0.0.1:8766`, including
authorization and unlock routes. Keep private Tailscale Serve and local
clients on `VECGREP_API_PORT` (default `8765`). Public and private listeners
share one process, token store, and MCP session manager. The public listener
never trusts peer addresses or identity headers, and does not serve REST or
the UI. `VECGREP_OAUTH_PUBLIC_PORT` can select another unused port.

**Existing deployments must migrate their public upstreams from 8765 to 8766.**
Updating the code alone does not secure a public proxy still aimed at the
private listener. Preserve external URLs, paths, private upstreams, and issuer
configuration; only the public upstream port changes. On Windows/WSL, also
forward the new loopback port to the WSL listener before changing the proxy.
Never publish the private listener, even through a path-prefixed public URL.

`vecgrep serve` creates both sockets when OAuth is enabled, entering app
lifespan once. Custom ASGI launchers must likewise supply distinct accepted
socket ports matching the settings; unknown ingress gets no network bypass.
If OAuth or the MCP app is unavailable, public ingress fails closed.

The TLS proxy must expose the configured MCP path plus `/authorize`, `/token`,
`/register`, `/oauth/unlock`, `/oauth/continue`, `/.well-known/oauth-authorization-server`, and
the protected-resource metadata path advertised by discovery. Keep `/api/*`
private. Secret/path-prefixed MCP URLs are supported: the advertised resource
preserves the complete configured public path.

That's the whole setup. Everything below is what's happening and why.

## What actually runs

You did not just configure a client — vecgrep **is the authorization
server**. The MCP Python SDK ships the whole OAuth machinery; vecgrep
implements one interface (`OAuthAuthorizationServerProvider`, 9 methods in
`vecgrep/backend/auth/provider.py`) backed by a token store
(`auth/store.py`). The SDK owns:

- the HTTP routes: `/mcp/authorize`, `/mcp/token`, discovery under
  `/.well-known/*` (served at the **origin root**, deliberately — see
  gotcha 2),
- **PKCE** verification (the client proves it started the flow it's
  finishing),
- **Dynamic Client Registration** — the client registers itself at connect
  time, which is why there are no client IDs to configure. Each address may
  register six clients an hour. A registration that is never approved expires
  after an hour, and at most 32 can be pending; a new one at the cap is refused,
  and pending ones are kept,
- bearer-token gating of every `/mcp` request outside the trusted-network
  bypasses.

Dynamic registration does **not** prove that the person connecting is the
vecgrep owner. Before `/authorize` can mint a code, vecgrep therefore requires
an explicit approval in a no-store browser form. A verified Tailscale Serve
identity gets a one-click form protected by a request-bound, ten-minute,
SameSite=Strict intent cookie. Funnel and unverified sessions must enter the
separate `VECGREP_OAUTH_APPROVAL_TOKEN`. With
`VECGREP_OAUTH_TAILNET_APPROVAL_URL` configured, the public form offers
**Approve with Tailscale** and keeps the code as a fallback. The private page
posts its signed, request-bound intent back to the public origin. That origin
accepts it only with the matching HttpOnly intent cookie and configured private
Origin; it never trusts public identity headers. Cookies span ports, so the
private page must share the issuer's HTTPS hostname. The original client,
callback, PKCE challenge and state remain unchanged. The resulting year-long approval cookie
is HttpOnly, Secure, SameSite=Strict, and contains only an HMAC verifier—not the
approval token. The page's CSP permits form navigation only to vecgrep itself
and the registered OAuth callback origin; this is required for Safari, which
applies `form-action` across the authorization redirect chain.

Token lifecycle (the store's invariants):

| Artifact | Lifetime | Notes |
|---|---|---|
| authorization code | 5 min | **single-use** — a replayed code cannot mint a second token |
| access token | 1 hour | checked on every request; expired never loads |
| refresh token | 1 year | bound to the client_id that minted it; **single-use** — each refresh retires it and issues a replacement |
| token family | while any of its tokens lives | one per approval; every access and refresh token descended from that approval belongs to it |

Each approval starts a token family, and every rotation stays in it. Presenting
a refresh token that was already rotated means a second copy of it exists, so
the store revokes every access and refresh token of that family and answers
`invalid_grant`; the client re-approves once. Revoking a refresh token likewise
revokes its whole family; revoking an access token revokes only that token.
Refresh tokens carry their family under an HMAC keyed by a secret in the state
file, so a retired token is recognised without a record per rotation.

With `VECGREP_OAUTH_STATE_FILE` set, tokens, clients and families persist in a
0600 JSON file, so a restart keeps every client connected. A state file written
before families existed loads with one family per refresh token, and lifetimes
longer than the current maximum are clamped on load, never extended. Without
the setting tokens live in memory and a restart revokes everything.

Gemini keeps one bearer per hostname and presents it to every MCP behind that
hostname. With `OAUTH_GOOGLE_BEARER_REGISTRY` set to the same path for every
MCP on the origin, each one records the bearers it issues to Gemini there (a
sha256 digest, an expiry and a revocation time, never the token) and accepts a
bearer another MCP registered only under its own approval of Gemini: its
scopes, and no later expiry than that approval. Revoking a Gemini bearer at
any MCP revokes it at all of them. An entry lasts as long as the longest
copy any MCP records, so a revocation holds while any MCP could still accept
that token. Gemini is recognised by its exact redirect URIs, listed
space-separated in `OAUTH_GOOGLE_REDIRECT_URIS`, not by its client name or by
Google's redirect hosts alone: any Google Cloud project can register a redirect
on those hosts. A Gemini connector's redirects include the owner's Google
account in the path (`/r/user_bound_custom-mcp-<account>-<host>`), so copy them
from the approved Gemini client. With the setting empty, no client is treated
as Gemini. Other clients never touch the registry.

Scopes are `read` and `propose` only, and write-shaped tools enforce `propose`
at execution. The write path stays
propose → **human confirm**; confirm is never grantable via OAuth — an
authenticated client still cannot commit writes by itself.

Owner decision: one Approve grants `read` and `propose` together (e758f52).
Do not split it into separate approvals without the owner's agreement.

## What it does NOT change

- OAuth gates `/mcp` on the public listener unconditionally. Keep that listener
  loopback-bound and expose only MCP and OAuth routes through the public proxy. A non-loopback vecgrep bind
  separately requires a strong `VECGREP_API_TOKEN` and fails closed without it.
- MCP validates Host and Origin before the trusted-loopback or OAuth boundary.
  Loopback and the configured issuer are admitted automatically; private proxy
  aliases and separate browser origins require the explicit allowlists above.
- Local stdio MCP (`vecgrep mcp`) is untouched — no network, no auth.
- On the private listener, direct HTTP from a peer whose address is exactly `127.0.0.1` or `::1`
  (not any other `127.0.0.0/8` address, such as `127.0.0.2`) bypasses OAuth only when both
  `X-Forwarded-For` and `X-Forwarded-Proto` are absent. Any proxy marker makes
  the request untrusted unless the verified Tailscale Serve rule below applies.
- Private Tailscale Serve strips client-supplied identity headers and adds the logged-in
  tailnet user's identity. That verified header plus proxy transit, from a peer
  that is exactly `127.0.0.1` or `::1`, permits the
  (or, for Serve traffic, a client uvicorn rewrote from a `127.0.0.1` peer to the
  forwarded address with port 0)
  private tailnet bypass. Public listener requests always remain OAuth
  protected. Tagged nodes receive no user identity header and therefore need
  OAuth or an SSH tunnel to loopback.
- `VECGREP_OAUTH_LOOPBACK_BYPASS=false` is the master kill switch: it restores
  OAuth on every MCP request, including direct loopback and Tailscale Serve.
- With `VECGREP_OAUTH_ENABLED` unset, OAuth stays off; the MCP transport still
  admits only loopback Host/Origin values plus explicit allowlist entries.

## The three gotchas (why the wiring looks the way it does)

If you ever rewire this — or port the pattern to another MCP server — these
are the three failure modes that ate the first attempt:

1. **Mount the MCP sub-app; don't path-rewrite.** The SDK's auth routes
   (`/authorize`, `/token`) live *inside* the MCP sub-app. A wrapper that
   rewrites every `/mcp/*` request to `/` (the old single-handler trick)
   makes them unreachable — the flow 404s at step one. `Mount("/mcp", app)`
   preserves sub-paths.

2. **Discovery lives at the origin root.** Clients fetch
   `/.well-known/oauth-authorization-server` from the *root* of your host,
   not under `/mcp`. If a SPA catch-all answers root paths first, the client
   receives your HTML homepage where it expected JSON and gives up.
   vecgrep registers the discovery routes ahead of the SPA fallback.

3. **Bare `/mcp` must not redirect.** Behind a path-prefixing proxy
   (Tailscale Funnel and friends), a 307 from `/mcp` → `/mcp/` is emitted
   absolute-from-root, drops the proxy's prefix, and the client loops on
   redirects forever. vecgrep delegates bare `/mcp` into the sub-app
   in-process — no redirect ever leaves the server.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Client says "couldn't fetch metadata" | Discovery shadowed — check `curl https://host/.well-known/oauth-authorization-server` returns JSON, not HTML |
| Redirect loop on connect | Something upstream is redirecting bare `/mcp`; dial the URL exactly as configured |
| Client re-auths after every deploy | Expected — in-memory token store; restart = clean slate |
| 401 on `/mcp` but flow completed | Access token expired (1 h) and the client isn't using its refresh token — reconnect the client |
| Local client gets 401 | Confirm it dials the direct loopback listener and no local proxy injects forwarding headers; check `VECGREP_OAUTH_LOOPBACK_BYPASS` |
| Tailnet client gets 401 | Use Tailscale Serve from a user-owned node; tagged nodes have no user identity header and need OAuth or a loopback SSH tunnel |
| Flow works locally, fails via funnel | `VECGREP_OAUTH_ISSUER_URL` must be the PUBLIC url, not localhost — issuer mismatch fails validation |
| Loopback callback fails on a second device | A loopback redirect URI points at the localhost of the device that opened it; finish the flow on the client's own device |
| Public endpoint answers without OAuth when tested on the host | An on-host request can inherit tailnet identity; check public anonymity from outside the tailnet |

## Porting the pattern

The `auth/` module has no vecgrep-specific logic — token store + provider
lift onto any MCP server built on the Python SDK. Implement nothing yourself:
subclass the provider, hand the SDK `issuer_url`, `resource_server_url` and
client-registration options, and respect the three gotchas above.


## Resource-bound tokens

The public MCP gate validates `AccessToken.resource` against the exact configured
MCP endpoint using MCP SDK 1.30 or newer. The authorization server defaults an
omitted authorization resource to that endpoint and rejects another resource.
Authorization codes, access tokens, and persisted refresh grants retain this
binding; refresh rotation must not change the audience or widen scopes.

Tokens issued before resource binding was enforced need care during rollout:
unbound access tokens fail the public gate, and unbound refresh grants return
`invalid_grant`. Such clients require a fresh owner-approved authorization flow.
Do not assign an audience to old grants or edit token state to bypass this check.
Existing access tokens with the correct resource remain valid until their normal
expiry or revocation. The private listener and owner-approval boundaries are
unchanged. This change does not alter token lifetimes.
