---
name: openarm-hardware
description: OpenArm V10 hardware, DaMiao CAN-FD, joint mapping and ros2_control bringup adapted to this project's ROS 2 Humble gateway. Use for physical arm work, CAN or motor changes, encoder feedback, and arm-not-moving diagnosis.
---

# OpenArm V10 — project adaptation

Adapted from [Sazabi06/Openarm_Skills](https://github.com/Sazabi06/Openarm_Skills/tree/dd77f5319ab7b3f0867cc56be59fdec315372bb9/openarm-hardware).
This is a community skill, not an Enactic-certified diagnostic. Source pins and
original hashes are in `../skill-sources.lock.json`; the MIT notice is in `LICENSE`.

Read root `AGENTS.md`, `hardware/right_curl/README.md`, and
`openarm-can-diagnostics` before every physical subtask. Inspect the actual running
image/source/configuration; local edits may not be deployed.

## Project conventions

| Item | Baseline; recheck against deployment |
| --- | --- |
| Hardware | V10 dual 7-DOF arms, one actuated gripper per arm |
| CAN | `can0` right, `can1` left; CAN-FD 1 Mbit/s nominal, 5 Mbit/s data |
| ROS | Humble, Fast DDS, physical domain 88 |
| Gateway | Project gateway from `hardware/guarded_curl/gateway.sh`; no parallel upstream bringup |
| Startup | Encoder feedback with trajectory controllers initially inactive |
| Motors | J1/J2 DM8009; J3/J4 DM4340; J5/J6/J7 and gripper DM4310 in the checked driver |
| IDs | Per bus send `0x01..0x08`, receive `0x11..0x18`; confirm deployed mapping |
| Gripper | Single-finger stroke 0–0.044 m; shaft conversion `-1.0472 / 0.044` rad/m in the project driver |

Joint names are `openarm_{right,left}_joint1` through `joint7` and
`openarm_{right,left}_finger_joint1`. Match states by name. Message ordering is
publisher-dependent, not guaranteed alphabetical or physical order.

The upstream skill describes another robot's -1.148814 rad left J1 offset,
32 mm gripper stroke, compliance Kp/Kd floors and launch packages. Do not apply
those settings here. Use current URDF/controller YAML, calibration evidence and
`hardware/right_curl/lab_controller.md`. Gravity feedforward limits are not total
motor torque limits.

## Bringup and recovery

Identify the real CAN host and existing owner. Follow project launch/validation
entry points only when that physical action is authorized. Upstream activation
may enable motors and command a zero pose; launching hardware is not passive.
Never start a second CAN controller, even on a different ROS domain.

The passive diagnostic collector opens no CAN socket. Idle motors may not emit
frames without requests; an empty observation does not prove failure. Queries,
discover/monitor, `recover-feedback`, enable/disable, CAN down/up, zeroing and
flash writes are active operations. Do not use them as automatic retries.
Preserve holding support until an authorized physical hand-over is complete.

Trace link → per-ID feedback → hardware lifecycle → controller ownership →
trajectory acceptance → planning/safety gates → tracking/load. Do not change
gains, zero offsets, bitrates or limits merely to make a stuck arm move.

## Sources to inspect

- `hardware/right_curl/right_hardware.cpp`, `right.launch.py`, controller YAML,
  `openarm-test`, and `hardware/guarded_curl/{can_claims.sh,hardware_status.py,preflight.py}`.
- [Official CAN setup](https://docs.openarm.dev/setup/openarm-setup/can-setup/),
  [motor configuration](https://docs.openarm.dev/software/setup/motor-config/),
  [CAN library](https://github.com/enactic/openarm_can).

Current upstream API/CLI versions can differ from the lab's installed library.
Verify versions/source first; diagnosis does not imply package, firmware,
Isaac Sim or planner migration.
