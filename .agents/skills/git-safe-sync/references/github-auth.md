# Project GitHub authentication

Account: `laiting20021202`. Repository:
`https://github.com/Laiting20021202/social-safety-decision.git`.
The account name is public metadata. The token is stored only in the local OS
Secret Service keyring, never in this document, a remote URL or Git history.

The project helper is `scripts/git_credential_keyring.py`, run using
`/usr/bin/python3`. It requires the system PyGObject and Secret 1 typelib, a session
bus, and an unlocked default keyring. It is scoped to HTTPS, `github.com`, this
repository path and this account. A locked/unavailable keyring returns no secret;
it does not fall back to a plaintext file or prompt to unlock the collection.

Local Git configuration attaches the helper to the exact origin URL and enables
`credential.<origin-url>.useHttpPath`. The helper normalizes repository letter
case and the optional `.git` suffix. Configure this per repository, not globally,
and preserve unrelated helpers/settings. Worktrees of this repository share its
local Git configuration; the helper path must remain available.

When the user authorizes a new token, read it through a hidden prompt or an
existing secure input channel. Authenticate to GitHub without logging headers or
the token, verify the expected account and repository push permission, and store
it through the keyring API or Git's `credential approve` stdin protocol. Pass
secrets in memory/stdin, never as a shell argument, command substitution, shell
history line or plaintext temporary file. Do not change credentials just because
a connected GitHub tool has a separate authentication state.

To validate retrieval, invoke `git credential fill` only inside a subprocess that
captures stdout in memory and prints a boolean/account summary. Never run the
helper's `get` operation directly into tool output. A scoped `git push --dry-run`
can check Git transport access, but actual publication and remote SHA verification
are still required. Keep `GIT_TERMINAL_PROMPT=0` for unattended Git operations.

This local keyring does not travel with a clone. On a different host, authorize
and configure its secure credential store separately. If authentication fails,
report the status without revealing credentials; the connected GitHub tools may
still be available. Keyring contents are intentionally excluded from Git backups.

References: [Git credential protocol](https://git-scm.com/docs/git-credential)
and [credential helper configuration](https://git-scm.com/docs/gitcredentials).
