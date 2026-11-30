---
name: openarm-can-diagnostics
description: Run a passive CAN-FD preflight for every authorized OpenArm hardware subtask and localize arm-not-moving faults across the host, bus, motor feedback, ros2_control, planning and safety layers. Does not authorize actuation or bus reset.
---

# OpenArm CAN evidence and fault isolation

Load `openarm-hardware` and the task's existing hardware README first. For every
physical task, gather current evidence on the CAN host before any authorized
bringup or motion. Repeat after power, adapter, namespace, owner or controller
changes. For offline code/configuration tasks, use saved evidence and fixtures;
report live hardware verification as pending rather than contacting hardware.

## Passive preflight

Use `scripts/can_preflight.py` on the confirmed CAN host. It only reads netlink,
procfs, process names, Docker metadata/logs and optional ROS listing commands;
it opens no CAN socket and sends no CAN frame. Run for example:

```bash
python3 .agents/skills/openarm-can-diagnostics/scripts/can_preflight.py \
  --output /tmp/openarm-can-<unique-run>.json \
  --container laiting-openarm-gateway
```

Use the *observed* existing gateway name, or omit `--container` if absent.
For an authorized remote inspection, use `ssh -T -x -o BatchMode=yes -o
ConnectTimeout=5 <confirmed-host>` and stream this script to remote `python3 -`
or use an existing same-version remote checkout. Keep output files unique; copy
the JSON back to a private result directory. Never substitute a local workstation
without CAN and claim this diagnoses the robot. The project host aliases are in
root `AGENTS.md`; confirm the host's role before selecting one.

Only add `--expect-idle` before launching a *new* CAN owner. Existing subscribers
are normal for a running gateway; `/proc/net/can/rcvlist_*` shows receivers, not
proof of multiple transmitters. Inspect ownership before drawing that conclusion.
The project's existing `hardware/guarded_curl/can_claims.sh` is an exclusive-owner
startup gate, not a running-system health test.

Exit 1 indicates an observed link fault, exit 2 incomplete evidence, and exit 0
only no fault in the observed link metadata. All outputs explicitly leave
`motion_authorized` and `motor_health_verified` false. Missing tools/permissions
are unknown, not success. A permission-denied kernel log must be disclosed as
unobserved. Also inspect failed Docker/ROS commands even if link checks passed.

Do not run `cansend`, `cangen`, motor-check/discover/monitor, raw Python CAN code,
`ip link set`, `recover-feedback`, gateway restart, controller state switches,
motor enable/disable/zero/flash, or an upstream demo as a passive check. Even a
query command transmits frames and can break this driver's exclusive ownership.
Active tests require current authorization covering the exact action, support
and clearance; reuse already-valid authorization rather than repeatedly asking.

## Isolate the first failing layer

Read [references/fault-isolation.md](references/fault-isolation.md) for the
decision table, project-specific driver messages, and evidence needed to
distinguish candidates. Preserve timestamps and the first error before trying a
repair. An empty bus, an inactive trajectory controller or a safety hold can be
expected; none alone proves a broken motor. Match `/joint_states` by name.

For a stuck arm, trace host/interface → bus → per-ID feedback → hardware component
→ command interface/controller → trajectory/action → MoveIt/safety gate → actual
tracking/load. Find the earliest evidenced failure, including the responsible
host, side, interface, joint/ID, controller, timestamp and exact log line when
available. Separate confirmed observations, likely causes and missing evidence.
Do not guess motor error-code meanings: inspect the deployed library/firmware.

Report a small table of layer, evidence, conclusion, and next discriminating
check, with the raw JSON/log paths. Say "not yet localized" if candidates cannot
be separated. Preserve holding support: do not stop a loaded arm's controller,
power or gateway merely to free CAN. Follow the existing emergency/hand-over
procedure and current operator authorization for any state-changing repair.

Validate collector changes using `python3 .agents/skills/openarm-can-diagnostics/scripts/test_can_preflight.py`.
