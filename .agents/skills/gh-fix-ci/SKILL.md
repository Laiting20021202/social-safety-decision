---
name: gh-fix-ci
description: Diagnose and repair GitHub Actions failures on this project's task PR using connected GitHub tools or gh, within existing task authorization and the Git recovery workflow.
---

# GitHub Actions repair — project adaptation

Adapted from OpenAI's curated skill; pins and original hashes are recorded in
`../skill-sources.lock.json`. Keep the bundled CLI helper and license.

1. Resolve repository, PR and head SHA. Prefer connected GitHub tools for check
   runs, combined status, workflow runs, jobs and logs. Missing `gh` or CLI login
   does not imply that the connector is unavailable.
2. For CLI fallback, verify `gh auth status` without exposing credentials and run
   `python3 <skill>/scripts/inspect_pr_checks.py --repo <repo> --pr <pr> --json`.
   Follow runtime permissions; never request a prohibited sandbox override.
3. Read the failing step/log context. Separate task regressions from missing
   credentials, infrastructure and pre-existing failures. External providers
   are outside this skill; report their details URL.
4. State the concrete cause and repair. Existing task implementation/repair
   authorization covers related CI fixes; continue without asking again. An
   inspection-only request does not authorize edits. Clarify genuinely new scope.
5. Use `git-safe-sync`, make the scoped fix, run relevant checks and update the
   existing task branch/PR. Do not change branch protections, secrets, security
   permissions or deployment settings just to turn a check green.
6. Verify CI on the delivered SHA. Pending checks remain pending; absent CI is
   not a passing suite. Report external blocks with the failure/run URL.
