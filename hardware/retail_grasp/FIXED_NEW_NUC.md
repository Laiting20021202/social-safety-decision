# New NUC fixed-route pouch test

The attended workflow places one pouch on the surveyed physical shelf. The left arm holds a named observation pose and the right arm follows recorded joint waypoints. The workstation reads live joint feedback, checks the route with private MoveIt and sends commands to the New NUC's existing ROS 2 Humble controllers. The workstation and Thor also run the paired-camera hand and point-cloud pipeline used for the [December 11 Isaac demo](sim3d/X9.md). The pouch overlay combines print evidence and gripper forward kinematics for inspection. It does not steer this fixed route.

## Replay the recorded Isaac route

Run on the workstation with ROS 2 Humble and the project Python environment.

```text
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip [--check]
```

Use the validation ZIP from the [take13 Isaac run](../../results/shelf_restock/retail-voxel-sync-20261211.json). With `--check`, the launcher reads the archive, validates the controller references and gripper openings against the archived URDF and exits before contacting ROS or the New NUC. The source is the live controller reference stream in `take13/direct-grasp-oxz79evf/tracking.jsonl`. It retains enough waypoints to stay within one encoder count of the recorded joint path. The archive supplies the static fixture and SRDF, the held-pouch pose and the recorded correction used to reconstruct the release pose.

The attended live command without `--check` performs the passive CAN preflight and checks the existing controller preload and hold, controller claims and live URDF on the New NUC. It uses the live model for limits and isolated MoveIt validation. At a supported, stationary start, it can make a checked inward correction for a small measured overrun, with every commanded target inside its joint limits. It then runs HOME, the recorded start and approach, grasp, lift, placement and return automatically. This mode uses live joints and gripper feedback without camera input. Align the physical pouch and shelf with the archived geometry and confirm clearance along the full route before starting.

If a recorded arm waypoint finishes outside the 0.015 rad measured tolerance, replay can use up to three endpoint corrections for the moving arm. Each attempt starts from fresh, stationary joint feedback. The correction stays within the live URDF position limits and existing encoder-relative command lead. MoveIt checks each corrective span before motion, and another correction requires a measured joint response. Replay verifies the original waypoint tolerance and checks the remaining path from the resulting measured pose. This uses the existing controller gains and CAN configuration.

`/cod_grasp/obstacle_stop` is a separate transient-local `std_msgs/msg/Bool` input. Replay starts clear when no publisher is present. A `true` stops refreshing the finite trajectory windows, allowing the buffered brake to settle and the controllers to hold. An explicit `false` allows replay to continue after measured standstill. It discards stale commands and revalidates the correction or remaining path from live joints. When enabled separately, the profile-based perception process sends this topic when it confirms a hand inside the work area and clears it after a valid clear result. The profile-based `together` mode uses the hand-clear lease described below.

## Profile for the physical workcell

Copy [the profile template](fixed-new.example.json) and fill it with measurements from this installation. The template is incomplete. Paths can be absolute or relative to the profile. Keep the previous hardware route and Isaac poses as separate records.

| Input | Fields and source |
|---|---|
| Site profile | The template records control domain `4`, `control_namespace` `/openarm_dev_lab` and `ros_container` `openarm-dev-lab`. The live URDF maps the right arm to `can1` and the left to `can2`. The base uses `can0`. Fill in the observed `camera_domain`. In `camera_topics`, assign each camera its full ROS `node`, topic `prefix` and actual optical `frame`. Supply measured `workspace_bounds_m` as min and max XYZ corners in `openarm_body_link0` in metres. Include the arm, gripper and carried pouch along the taught route when surveying the protected area. Set the `workcell`, `mount`, `hand_checkpoint` and `route` paths. The checkpoint must match the stage E SHA-256 in [the profile reader](fixed_profile.py). |
| `workcell` directory | Save `native.urdf` from the live `/openarm_dev_lab/robot_description`, the matching MoveIt `robot.srdf` and a physical pouch print `reference.jpg`. The URDF must match the live bytes and the verified hardware interface for each arm. |
| `workcell/request.json` | Use the surveyed physical `scene`. The reference pouch and shelf view use `occupied_front_m`, `board_x_m`, `occupied_center_m` and `deck_z_m`. Include `scene.visible_bounds_m` as the surveyed XY min and max for pouch tracking. Use `chest.size` as decoded RGB `[height, width]`, `chest.base_from_chest` as the same matrix saved in the mount, and `chest.print_scale_m` as the width and height of the reference print in metres. Include the joint snapshot under `joints` for viewer initialization. Motion replaces it with current feedback in the MoveIt request. Supply `fixed_obstacles` with measured `support` and `shelf` AABBs and any other obstacles in the motion volume. Each object has min and max XYZ in the base frame in metres. `placed_fixed_pouch` is reserved for the withdrawal check. |
| `mount.json` | Set `cameras` to the serial map, `robot_sha256` to the URDF hash, and `base_from_chest` and `hand_from_wrist` to the measured rigid 4 × 4 optical transforms in metres. The chest is `camera1` (serial `243522070379`) and the left wrist is `fixed_left` (serial `327322062928`). Save `errors_mm` and `errors_deg` as paired residual arrays with at least six entries. The profile limits each residual to 15 mm and 2°. Under `camera_info.camera1` and `camera_info.fixed_left`, save `size` as `[width, height]`, nine row-major `K` values, distortion vector `D` and `distortion_model` from live ROS CameraInfo. |
| Route file | Set `robot_sha256` and `workcell_sha256` from the exact URDF and request file bytes. Record `left_poses` as named seven-joint vectors in radians, a `default_left` observation pose, and `right_park`. The optional `home_left` names an entry in `left_poses` for `HOME`. It defaults to `default_left`. In `right_stages`, give seven-joint waypoints for `approach`, `lift`, `transfer`, `seat` and `withdraw`. The last withdrawal waypoint is `right_park`. Also record `open_m` for the gripper opening within the measured limits and the 18–44 mm software range, `pouch_in_tool` as a rigid tool-from-pouch transform in metres, and `placed_pouch_bounds_m` as the surveyed min and max XYZ corners in the base frame. |

Profile validation checks format, hashes, bounds and joint limits. The surveyed workspace and route still need on-site review for coverage, clearance and the actual pouch fit.

## Launch and operation

Run from the workspace on the same workstation used for the Isaac demo. Use the project Python environment with ROS 2 Humble, workstation Docker for isolated MoveIt, the OpenArm description meshes for RViz, and the existing `thor` and `tidybot_openarm_new` SSH aliases. The profile-based test uses the New NUC's existing arms, gripper and joint-state controllers, plus the two ROS camera publishers. The launcher does not start or reconfigure those devices.

```bash
./hardware/retail_grasp/fixed-test together --profile /path/to/new-nuc.json --check
```

`--check` verifies local profile files without contacting ROS, MoveIt or either remote host. `motion --profile … --check` checks the motion inputs, `perception --profile … --check` checks the perception inputs, and `together` checks both. An offline check is not an acceptance test.

After the physical preflight, on-site support, clearance and authorization are in place, run `fixed-test together --profile …` from an attended terminal. It starts perception and the foreground motion session and closes its perception process when motion exits. Separate runs use `fixed-test perception --profile …` and `fixed-test motion --profile …` on the same workstation with matching profile files. Motion first discovers the joint feedback and command endpoints through DDS. It then reads `ListControllers`, the live URDF and the joint-state publisher's DDS participant ID from inside `openarm-dev-lab` over SSH. It verifies that the participant matches the one discovered by the workstation, checks the active controller claims and verifies the live URDF against the profile. If the workstation has also received the URDF over DDS, the two copies must match. Motion verifies fresh joint feedback and the existing hold before accepting terminal commands. The motion session prints its evidence directory under `~/.local/state/`. It records the passive CAN receipt and writes the joint controller references and feedback to `tracking.jsonl`. The New NUC passive preflight must confirm both arm buses in the current control environment. The test stops before enabling the terminal when those checks fail.

| Terminal command | Behavior |
|---|---|
| `HOME` | With the workcell clear and the gripper empty, check and return the right arm to `right_park` first, then check and move the left arm to `home_left`. Verify the measured hold of both arms and the current gripper position. The left observation pose selected for the next `RUN` is preserved. |
| `LEFT <name>` | Move at the fixed arm rate to a taught left observation pose with the right arm stationary at its taught park. |
| `RUN` | Check the selected left pose and take one pouch through the taught approach, lift, transfer, seat and withdrawal. Check the grip from measured feedback. MoveIt validates dense samples from current joints using the surveyed obstacles and the carried or placed pouch geometry as applicable. The right arm ends at `right_park` and the left stays at the observation pose. |
| `QUIT` | End an idle terminal session. Use Ctrl+C to interrupt an active command. |

For `HOME`, MoveIt checks each required span from the joints measured immediately before it and then checks the final held state. Each move requires the same hand-clear lease as `LEFT` and `RUN`. The gripper receives no new command. If the session is holding a pouch or has completed placement, clear the workcell before starting a new session for `HOME`.

## Data flow and stop behavior

```mermaid
flowchart LR
    subgraph NUC["New NUC / hrc631-NUC / openarm-dev-lab / ROS 2 Humble"]
        Cameras["RealSense chest and left-wrist camera nodes / camera domain"]
        Relay["Read-only cod_fixed_camera_reader"]
        Driver["OpenArm V10 controllers / domain 4 / openarm_dev_lab"]
        Readback["Read-only cod_fixed_controller_readback / domain 4"]
        Cameras -->|"Camera prefix with /color/image_raw/compressed and /color/camera_info"| Relay
        Relay <-->|"Camera node get_parameters for serial_no"| Cameras
        Readback <-->|"/openarm_dev_lab/controller_manager/list_controllers"| Driver
        Driver -->|"/openarm_dev_lab/robot_description and joint-state publisher DDS participant"| Readback
    end
    subgraph Workstation["Workstation / ROS 2 Humble / domain 4"]
        Pair["fixed_perception.py / RGB, CameraInfo and exposure-matched wrist FK"]
        Viewer["cod_grasp_rviz / stage E hand boxes, workspace guard and pouch overlays"]
        RViz["RViz / left-shoulder view"]
        Terminal["Attended terminal / HOME, LEFT, RUN and QUIT"]
        Motion["fixed_motion.py / checked paths and measured hold"]
        Archive["Take13 validation ZIP / joint references, static fixture and pouch fits"]
        Replay["fixed_isaac_motion.py / HOME, grasp, place and return"]
        Correction["EndpointCorrection / fresh stationary feedback and up to three attempts"]
        Archive -->|"Recorded controller references"| Replay
        Replay -->|"Measured waypoint error exceeds 0.015 rad"| Correction
        Correction -->|"Moving arm only / live limits, lead and measured response"| Replay
        Terminal -->|"HOME checks right park, then left home, then final hold"| Motion
        Pair -->|"Fresh RGB hand evidence"| Viewer
        Viewer -->|"/cod_grasp/hand_stop and /cod_grasp/fixed_guard"| Motion
        Viewer -.->|"/cod_grasp/obstacle_stop when perception is running"| Replay
        Motion -->|"/cod_grasp/held_pouch"| Viewer
        Viewer -->|"/cod_grasp/cloud, /cod_grasp/recognition and /cod_grasp/status"| RViz
    end
    subgraph Thor["Jetson Thor / isolated GPU container"]
        Model["temporal_pair.py --worker / Temporal MASt3R and stage E"]
    end
    subgraph Planner["Workstation / private MoveIt container / loopback domain 191"]
        Worker["active/worker.py"]
        Check["move_group / surveyed shelf and pouch geometry"]
        Worker -->|"/apply_planning_scene and /check_state_validity"| Check
        Check -->|"State validity"| Worker
    end
    Relay -->|"SSH streams RGB and CameraInfo to /cod_grasp/input/{camera1,fixed_left} and child /camera_info"| Pair
    Driver -->|"DDS /openarm_dev_lab/joint_states"| Pair
    Driver -->|"DDS /openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| Motion
    Motion -->|"SSH docker exec / starts the read-only inventory query"| Readback
    Readback -->|"SSH JSON / controller claims, live URDF and publisher participant ID"| Motion
    Replay -->|"SSH docker exec / same read-only inventory query"| Readback
    Readback -->|"SSH JSON / controller claims, live URDF and publisher participant ID"| Replay
    Driver -->|"DDS /openarm_dev_lab/joint_states and arm controller states"| Replay
    Pair -->|"SSH / calibrated RGB pair and same-exposure MediaPipe regions"| Model
    Model -->|"SSH / scene_hand cells, 3D boxes and synchronized scene points"| Viewer
    Motion -->|"stdin / fixed_validate with measured joints, path samples and the HOME hold"| Worker
    Worker -->|"stdout / validation result"| Motion
    Replay -->|"stdin / recorded_validate / correction and remaining path from measured joints"| Worker
    Worker -->|"stdout / validation result"| Replay
    Motion -->|"DDS /openarm_dev_lab/{left,right}_joint_trajectory_controller/joint_trajectory and /openarm_dev_lab/right_gripper_controller/commands"| Driver
    Replay -->|"DDS /openarm_dev_lab/{left,right}_joint_trajectory_controller/joint_trajectory and /openarm_dev_lab/right_gripper_controller/commands"| Driver
```

The camera relay checks the physical serial, optical frame and ROS publisher before relaying the original image timestamps and calibration. Thor's RGB and CameraInfo synchronizer allows up to 40 ms across the pair and requires joints within 25 ms of exposure. The independent RGB guard accepts up to 45 ms skew. The profile-based guard requires both cameras and uses the pinned stage E hand checkpoint, with no chest-only depth fallback. RViz shows the synchronized cloud and hand boxes from the same inference. The stop guard evaluates fresher RGB independently of RViz marker lifetime.

The guard starts stopped. It requires joints younger than 250 ms, a paired Thor result younger than 1.25 s, and three distinct clear RGB pairs younger than 450 ms. Missing or stale data, an unresolved hand, or a current 3D hand box intersecting the protected workspace triggers STOP. The calculation expands localized hand boxes by 20 mm before intersection. A localized hand outside the protected volume can remain clear.

The Bool at `/cod_grasp/hand_stop` can veto motion when true. Permission requires a fresh `std_msgs/msg/String` lease on `/cod_grasp/fixed_guard` containing the session, wall-clock `stamp_ns`, `stop` and a digest of the profile, URDF, workcell request, camera mount and resolved `control_namespace`. The lease expires after 350 ms. Motion checks that both topics have one expected publisher from the same DDS participant. STOP or lease loss during motion ends the command and ceases to refresh the finite arm trajectory windows. The gripper retains its last commanded opening. This path issues no automatic release or resume. Finite trajectory expiration and the existing controller determine the physical response. The lease duration is not a measured stop time.

## Verification and remaining work

### December 13 take13 HOME tracking

At 16:24:56 local time, the physical replay stopped at `home_right` before grasp. The controller reference for `openarm_right_joint2` reached +0.03746885 rad. Measured motion plateaued at +0.01430533 rad, leaving a 0.02316 rad error against the 0.015 rad endpoint tolerance. The source tracking SHA-256 is in `take13_home_tracking.hardware_attempt`. A passive read at 16:29:31 found the New NUC bringup stopped. The kernel log was unavailable. [Hardware trace summary](../../results/shelf_restock/new-nuc-fixed-20261213.json)

The isolated rerun started the correction from that measured waypoint. MoveIt accepted a proposed command of +0.056462936 rad and checked the complete remaining route, with 13,938 state samples in total. The virtual actuator settled at +0.03329942 rad, 0.00417 rad from the nominal waypoint. The isolated rerun sent zero hardware commands, and 338 local tests passed. The physical response to the correction and the placement result remain unverified. [Correction test evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json)

### December 13 take13 motion replay baseline

The offline check validated 72,485 controller reference axis values and retained the path within one encoder count. Isolated MoveIt validated 13,927 state samples through the complete replay using a live New NUC URDF snapshot, the archived SRDF and the archived fixture. The 335 local tests included isolated ROS 2 Humble DDS coverage of a clear start without a publisher, a pause, and resumption with a fresh command after revalidation. The isolated path check created no hardware publishers. This baseline preceded the physical HOME attempt. [Replay evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json)

### December 13 HOME preflight, 15:42:39 local time

The read-only check observed the existing hold, two active arm hardware components and five active controllers. Both CAN buses were `ERROR-ACTIVE`, with RX and TX each increasing by 1,600 packets per bus. The kernel log was unavailable. The check sent zero motion commands.

The candidate HOME reference comes from the initial arm joints in the Isaac recording archive at `take13/direct-grasp-oxz79evf/request.json`. The `home_preflight.isaac_start_reference` record lists joint 1 through joint 7 for each arm. Treat these values as a starting point for measuring and checking the physical workcell before building a deployable route. [HOME evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json) · [Take 13 Isaac record](../../results/shelf_restock/retail-voxel-sync-20261211.json)

Isolated MoveIt used the live New NUC URDF, the archived SRDF and offline fixture geometry. It rejected the physical starting state before either arm was staged. The raw left fourth joint measured −0.007438773 rad and the right gripper −5.609935 × 10⁻⁵ m, both below their zero lower limits. An in-bounds offline fixture passed 19 right-arm samples, 16 left-arm samples and one final hold sample. All 332 local tests passed. Physical HOME remains pending fresh in-bounds feedback, a surveyed workcell and a live paired-camera guard.

### December 13 controller check, 15:23–15:27 local time

The workstation read 16 fresh joint positions and both arm controller states through DDS in `/openarm_dev_lab`. The two arm and right-gripper command endpoints shared the joint-state publisher's DDS participant. A separate root `/joint_states` publisher was also visible. Direct DDS delivery of the `ListControllers` reply and live URDF was incomplete.

At 15:27:52, the SSH readback from `openarm-dev-lab` matched the workstation's joint-state publisher participant ID. It confirmed the claims of five active controllers and verified the live hardware plugin and CAN assignments. The existing hold check confirmed two successive updates of each arm controller's stationary reference. The read-only check sent zero motion commands. All 331 local tests passed. [Controller check evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json)

The physical trial still requires paired ROS RGB and CameraInfo, measured camera mounts, a surveyed workcell and a taught route. Real pickup, upright placement and the hand-stop response remain untested.

### Earlier December 13 diagnostics

- The first read-only snapshot saw `can1` and `can2` in `ERROR-PASSIVE` with no packet counter growth. At 14:14 both buses were `ERROR-WARNING`, with RX 0 and TX 8 unchanged over one second. The earlier isolated container had no arm controller or hardware access. The two camera serials were observed in sequential SDK reads. [Earlier verification record](../../results/shelf_restock/new-nuc-fixed-20261213.json)
- The 15:16 passive CAN sample preceded this namespace check. Both buses were `ERROR-ACTIVE`, with RX and TX each increasing by 2,400 packets per bus over 1.5 seconds.
- Earlier offline tests covered motion, perception and isolated DDS. The combined launcher accepted an offline schema fixture and rejected `can0` as an arm interface. Isolated MoveIt accepted the feasible fixture, vetoed a withdrawal with an overlapping placed-pouch obstacle and passed the check after removing that obstacle.
