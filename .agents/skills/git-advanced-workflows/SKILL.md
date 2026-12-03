---
name: git-advanced-workflows
description: Diagnose Git history, worktree and integration problems while preserving OpenArm experiments and staged work.
---

# Git history and worktrees

Follow the recovery and publication rules in `git-safe-sync`. Inspect `git worktree list --porcelain`, per-worktree status, remote refs and open PRs before selecting a branch. For a dirty shared checkout, isolate the task against the current base and transfer only its reviewed changes.

Use `git merge-base --is-ancestor` for ordinary ancestry. For a squash merge, match the PR's source SHA to the current remote head, and verify that the PR merge commit is reachable from remote main. A local “ahead” count alone cannot establish that a completed PR still needs merging. Preserve branches containing unique work, active PR bases and historically named releases. Use the project's guarded post-merge cleanup for completed task branches.

Use `git worktree repair` when a verified physical move has left a stale backlink. Check the original index and other worktrees after repair. Use `git reflog` to find missing local commits, retain them under a recovery ref, and use `git revert` for published changes. Detailed history operations live in [the upstream reference](references/details.md); apply them within the task's existing authorization.
