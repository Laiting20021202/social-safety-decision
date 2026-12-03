---
name: git-safe-sync
description: Back up OpenArm working changes, verify and merge the task PR, and retire its verified source branch.
---

# OpenArm Git delivery

## Preserve and isolate

1. Inspect HEAD, staging, unstaged changes, origins, worktrees and existing PRs. Reuse the branch and PR for the same deliverable. Start a new short-lived branch from current remote main only for independent work. Name its type, subsystem and purpose, e.g. `fix/retail-grasp-feedback`.
2. Before editing, run `python3 .agents/skills/git-safe-sync/scripts/checkpoint.py create --repo . --output <new-private-absolute-path>`. Use `~/.local/state/openarm-recovery/` on this workstation. Require the isolated restore to report `recovery_verified: true`. The bundle, index and working patches, and untracked archive preserve reachable history and ordinary Git files. Record any exclusions. Ignored recordings, nested repositories, local Git settings, unreachable objects and hardware state need separate treatment when in scope. For unrelated nested repositories, pass their exact paths with `--exclude-untracked`.
3. In a mixed worktree, use an isolated checkout and transfer only this task's delta. Keep other staged changes and unsaved work in place. A temporary detached checkout is sufficient for local verification.

## Review and integrate

- Have the project steward finish file placement and the matching root README update. Put the workflow, API, test or evidence change in the same commit as the behavior. Stage specific files or reviewed hunks. Run `python3 scripts/check_delivery.py --staged` and the relevant subsystem tests. On a PR use `--range <base-sha> <head-sha>`. Record versions, validation environment and remaining hardware acceptance where relevant.
- Push normally, verify the remote SHA and update the existing PR. Describe behavior, tests and rollback. Prefer the connected GitHub tools; the repository credential helper is documented in [GitHub authentication](references/github-auth.md). Keep credentials in the keyring and out of output.
- Before merging, verify the latest head, base `main`, reviewed diff, mergeability, required reviews, unresolved threads and checks. For failing Actions inspect the first failing job log, reproduce the relevant check locally and repair on the same PR. Address blocking comments, test the revision and recheck the new head. If CI is absent, record that and verify local checks and recovery under the repository's actual requirements. Keep incomplete experiments as drafts with a specific outstanding acceptance condition.
- The user authorizes a normal squash merge tied to the tested head when the gates pass. Confirm GitHub's merged flag, merge SHA and reachability from remote main. Recover published changes with `git revert <merge-sha>`. Keep local main and other worktrees intact when dirty; fast-forward a clean main checkout only.

## Retire a completed task branch

The user authorizes cleanup after verified integration. From a checkout with current objects run `python3 .agents/skills/git-safe-sync/scripts/retire_merged.py --repo . --backup-dir <new-private-absolute-path> --apply <PR-number>`. The helper verifies the branch still points at the merged PR head, the merge is reachable from remote main, the source belongs to this repo and no open PR depends on it. It writes the recovery mapping and bundle, restores the original tip in isolation and guards the advertised old SHA during an ordinary delete. Report the result. Preserve historical lines, protected branches, changed tips, drafts and other users' worktrees. Force-push, shared-history rewrites and hardware deployment are outside this authorization.

## Restore

Restore an ordinary checkpoint to a new directory with `python3 .agents/skills/git-safe-sync/scripts/checkpoint.py restore --snapshot <backup> --destination <new-absolute-directory>`. Verify recovered contents and index before selectively transferring work. The branch-cleanup receipt includes its own restore instructions. For a complex history issue also read `git-advanced-workflows`.
