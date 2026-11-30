---
name: git-safe-sync
description: Preserve and verify recovery of this project's Git work, then automatically validate, commit scoped changes, push a task branch, and maintain its GitHub draft PR after code, configuration, or skill edits. Also use for repository recovery.
---

# Project Git delivery and recovery

Read root `AGENTS.md` for the user's standing authorization. Apply this workflow at
the start and end of each editing task; do not create commits for read-only work.

## Before editing

1. Read `git status --short --branch`, staged/unstaged diffs, remotes and worktrees.
   Record the starting HEAD and the exact task paths; preserve existing edits.
2. Run `python3 .agents/skills/git-safe-sync/scripts/checkpoint.py create --repo .
   --output <absolute-private-backup-directory-outside-repo>` (one shell command).
   It creates a full reachable-history bundle, binary staged/unstaged patches,
   nonignored untracked archive and SHA-256 manifest, then restores them in a
   temporary repository and checks contents, executable modes and staging.
   Require `recovery_verified: true`; a branch or reflog alone does not back up
   uncommitted/untracked files. Use a unique output path; never overwrite backups.
3. For this Linux host, use `~/.local/state/openarm-recovery/<date>-<task>`.
   This is a local backup, not protection from disk loss. Report the path.
   The helper excludes ignored files, local Git configuration/hooks, unreachable
   objects and hardware/remote state. It refuses submodules, sparse indexes and
   merge-conflicted indexes. Separately preserve them if in scope. An unrelated
   nested untracked repository may be omitted with explicit
   `--exclude-untracked <relative-path>`; disclose that exclusion. Never silently
   omit relevant calibration files or research results merely because ignored.
4. If there are unrelated staged edits, use an isolated worktree for delivery.
   Transfer only this task's reviewed diff/new files. When a file already had
   edits, transfer only the task delta against the captured baseline, not its
   whole working copy. Use `codex/` for new branches and inspect the remote base.

## Validate and publish

Run the project's checks appropriate to the changed behavior, inspect the final
diff and sensitive/large artifacts, then stage explicit paths or reviewed hunks.
Never stage everything in a mixed worktree. Keep a single logical change per
commit, and do not amend a pre-existing or published commit as routine cleanup.

The user has authorized normal commits, pushes to task branches, and draft PR
creation/updates. Proceed without another approval for these steps. Do not merge,
delete remote branches, force-push, rewrite shared history, or deploy to hardware
without task-specific authorization. A push rejection is evidence to fetch and
inspect divergence, not permission to overwrite the remote. Avoid automatic
rebases in a dirty/shared worktree.

Prefer connected GitHub tools for PRs/checks and local Git for index/commit/push.
Discover the appropriate tool before falling back to `gh`. If local push lacks
credentials but the connector can write Git objects, it may publish an explicitly
reviewed task tree/commit on the task branch; fetch it back and verify matching
content. Do not export tokens or silently configure new authentication.

Reuse the open PR for the exact head/base. Describe the concrete behavior change,
checks, limitations, and `git revert <commit>` recovery. Do not include local
private backup contents in GitHub. Verify the remote commit equals the delivered
commit and check available CI before claiming synchronization. Missing CI is
"not configured", not a passing check. A service/network/auth failure leaves a
local checkpoint and commit; report the exact pending publication step.

For GitHub Actions failures load `gh-fix-ci`; for requested PR review fixes load
`gh-address-comments`; for nontrivial history work load `git-advanced-workflows`.
The task's existing repair authorization applies to related test/CI fixes.

## Recover without overwriting work

Run `python3 .agents/skills/git-safe-sync/scripts/checkpoint.py restore --snapshot
<backup> --destination <new-absolute-directory>` (one command). Checksums are
verified before restoration; existing destinations are rejected. Inspect the
recovered files/index first, then selectively recover the authorized changes.
Published changes normally use a new revert commit. Never use `reset --hard`,
`clean -fd` or a checkout over existing work as a routine recovery shortcut.

Verify helper changes with `python3 .agents/skills/git-safe-sync/scripts/test_checkpoint.py`.
Only state the recovery scope that was actually tested; ignored data, nested
repositories and lost disks need separate backups.
