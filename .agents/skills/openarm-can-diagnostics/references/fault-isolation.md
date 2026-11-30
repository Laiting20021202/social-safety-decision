# Evidence ladder for this OpenArm

Use the current `hardware/right_curl/README.md`, `right_hardware.cpp`, controller
YAML and gateway scripts as the deployment authority. This reference was checked
against the local worktree on 2026-11-30; re-read code before using exact thresholds.

| Layer / observation | What it establishes | Next discriminating evidence |
| --- | --- | --- |
| `can0`/`can1` absent | Interface missing in this host/network namespace | Host identity, USB enumeration/driver logs, existing container network mode; not enough to call the adapter broken |
| Interface DOWN; wrong FD/bitrate | Link configuration differs from the project's 1 Mbit/s / 5 Mbit/s CAN-FD | Save state and current owner before an authorized reconfiguration; do not reset a loaded arm |
| BUS-OFF, warning/passive state, rising errors | Transport fault exists | Correlate transmit/receive error deltas, USB disconnects, motor power, CAN-H/L, common ground, termination, rate/ID configuration; counters alone do not identify the wire or PSU |
| Old nonzero counters, no new errors | Historical error only | Compare a fresh bounded interval and the incident timestamps |
| UP / ERROR-ACTIVE, no RX and no TX | No active reply evidence | Determine whether the existing owner is polling; motors may be idle and need requests |
| TX rises, RX remains zero | Host transmitted; no received frames in interval | Existing driver's request/reply logs, power/bitrate/ID candidates; not proof of a particular failed motor |
| RX rises, one joint stale | Some traffic, not all motors verified | Per-ID freshness and matching joint names, deployed receive-ID mapping, first missing joint; never infer eight replies from aggregate traffic |
| CAN subscriptions present | Receivers exist | Identify gateway/controller owner; multiple subscriptions can belong to one process or a passive observer |
| Hardware unconfigured/error | Driver lifecycle failed | First configure/read error; parameter scaling/mode/ID evidence before assuming wiring |
| Hardware active; trajectory inactive | Feedback can be running while motion is intentionally disabled | Confirm requested operating mode; this project's startup uses inactive trajectory controllers |
| Unavailable/unclaimed position interface | Motion control chain incomplete | Component state, profile-specific expected joint list and controller claims; ROS domain 88 and container environment |
| Action rejected / safety gate blocked | Command never reached motion execution | Camera/TF freshness, measured starting envelope, collision/OctoMap, person/obstacle hold and trajectory acceptance |
| Command accepted, measured joint barely moves | Tracking failure further downstream | Time-aligned actual/desired/effort, trajectory replacement timing, motor status and load/support; do not immediately increase gain/torque |

## Exact driver evidence to look for

Read the deployed source and image digest; the local source may be newer than the
running image. The checked local driver uses send IDs `0x01..0x08` and replies
`0x11..0x18` on each bus; slot 8 is the gripper. Each reply must be length 8, match
the motor ID nibble and pass decoding; all eight feedback timestamps must be
younger than 100 ms. Confirm these rules again before decoding saved frames.

| Log text | Interpretation and next evidence |
| --- | --- |
| `is already carrying traffic` | Startup ownership/idle gate; inspect existing owner instead of starting another one |
| `no valid scaling/mode response` | No usable PMAX/VMAX/TMAX/CTRL_MODE reply or mismatched values; separate transport failure from mode/config incompatibility |
| `eight encoder replies; sensor acquisition ready` | That configure phase received eight replies; does not establish current freshness or enabled motors |
| `missing encoder feedback or competing bus traffic` / `missing or unexpected CAN feedback` | Composite failure: missing/stale/invalid frames or another writer are candidates; the log alone cannot distinguish them |
| `motor did not acknowledge enable` | Enable status was not confirmed; use saved per-ID state and firmware definitions before any retry |
| `motor status or tracking error outside test limits` | Status or tracking guard; compare state and command, not just aggregate CAN traffic |
| `incomplete controller switch` | Profile-specific strict resource group not acquired together; examine configured arm and gripper interfaces |
| `arm requires stationary encoders inside its configured starting envelope` | Starting pose/velocity guard; not evidence of a dead bus |
| `arm command exceeds the measured-state envelope` | Command/measurement safety constraint; do not widen it simply to get motion |

Use existing `openarm-test status` only after checking that the deployed command
maps to the project's read-only preflight. `recover-feedback` changes lifecycle
state and polls CAN; it is not equivalent to status. `gateway.sh` can configure
CAN/start containers, and upstream hardware activation may enable motors or send
a zero pose. These are active operations.

## Project evidence that prevents misdiagnosis

`hardware/right_curl/lab_controller.md` documents a previous 120 ms trajectory
being replaced about every 45 ms, repeatedly restarting interpolation. Later
timing allowed substantial motion; subsequent following errors still lacked
enough torque/load evidence to identify one physical cause. Inspect the current
implementation and incident logs; do not label all partial motion as CAN loss.
The same note distinguishes gravity feedforward limits from total motor torque.

## Upstream references (read, do not execute blindly)

- [OpenArm SocketCAN setup](https://docs.openarm.dev/setup/openarm-setup/can-setup/)
- [Motor configuration and troubleshooting](https://docs.openarm.dev/software/setup/motor-config/)
- [OpenArm CAN CLI](https://docs.openarm.dev/api-reference/can/cli/)
- [CAN library](https://github.com/enactic/openarm_can)
- [Linux SocketCAN documentation](https://docs.kernel.org/networking/can.html)

Current upstream utilities and include paths differ from the lab's installed
library. Verify installed version/help/source first; discovery, monitor and
motor-check commands may send frames. Do not install/upgrade the CAN library or
change the tested 4.5.0 simulation baseline as a diagnostic shortcut.
