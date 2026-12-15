# New NUC fixed-route pouch test

The attended workflow places one pouch on the surveyed physical shelf. The left arm holds a named observation pose and the right arm follows recorded joint waypoints. The workstation reads live joint feedback, checks the route with private MoveIt and sends commands to the New NUC's existing ROS 2 Humble controllers. The workstation and Thor also run the paired-camera hand and point-cloud pipeline used for the [December 11 Isaac demo](sim3d/X9.md). The pouch overlay combines print evidence and gripper forward kinematics for inspection. It does not steer this fixed route.

During the December 13 preview, the user restored the New NUC bringup. **OpenArm New NUC live** received physical camera and joint input and the left arm stayed at its observation pose for the independent empty right-arm reach test. The [December 15 empty-gripper trial](#empty-gripper-replay-on-the-new-nuc) ended with both arm drivers stopped. The profile-based `together` motion workflow remains draft. Absolute chest translation, wrist extrinsics and equal camera height are not qualified, and an empty-scene cycle does not establish real-hand protection or full pick-and-place acceptance.

## December 14 reliability revision

The focused offline regression passed 52 tests, and the complete retail suite excluding `sim3d` passed 603 tests with the existing description package loaded. Another 41 geometry checks passed, including five tests also in the retail run. Exact collinear transit points can now share one checked straight span, improving only those redundant stops; corners, reversals and contact-stage stops remain. A persistent lag above the existing 0.066 rad pause threshold stops refreshing the finite trajectory before the 0.105 rad hard limit. The event records the joint, measured/desired angles and feedback timestamp. Recorded transit and empty reach recovery are bounded to two measured-hold/revalidation attempts at reduced velocity. Freshness, joint limits, grip and measured endpoint checks remain required. These changes have not been deployed to the New NUC. [Verification environment, log hashes and source hashes](../../results/shelf_restock/field-reliability-20261214.json).

Profile-based geometry now uses [stereo_check.py](stereo_check.py): same-exposure reciprocal RGB features are triangulated with the calibrated baseline, spatially deduplicated, split into disjoint fit/held-out cells and compared with both current pointmaps. Each eye needs held-out P90 error at most 12 mm. The reported suggested scale is diagnostic and is not silently applied. Unsupported, non-finite or depth-ambiguous hand cells remain unresolved; they cannot produce an accepted hand box or clear motion. Fresh paired RGB with no hand can clear the hand gate without a new Thor inference. A positive hand still requires fresh qualified E geometry; missing or stale 3D remains unresolved and stops. The earlier added no-hand Thor requirement was withdrawn after reading the user’s specified A–F image. Old RViz clouds expire rather than remaining visible indefinitely.

The [user-supplied A–F runtime image](../../results/motion_architecture/details/temporal-mast3r-runtime-reference.png) is the controlling reference. Its F check takes E’s 3D hand boxes and the MoveIt remaining arm/gripper/pouch sweep; it does not require the entire Temporal scene in MoveIt. The New NUC gap is `WorkspaceStop` checking a whole workspace AABB instead of the remaining sweep, while `reach` bypasses E–F with its direct RGB gate. The independent gate and camera-free recorded playback remain diagnostic paths and do not establish A–F conformity. [Actual connection and correction](../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收). New NUC SSH was unreachable during this revision, and the saved preview still contains provisional physical extrinsics. [Findings, reproduction, required calibration and next acceptance](../../research/field_reliability/README.md).

The [saved physical calibration audit](../../results/shelf_restock/calibration-audit-20261214.json) rejected all five archived pairs. Each provided 165–184 reciprocal RGB features, zero geometrically consistent matches and epipolar P90 of 177.63–182.78 pixels under the provisional transforms. Every pair also failed the combined 40 ms RGB / 25 ms encoder timing requirement. These are diagnostic results on the December 13 captures, not an accepted replacement calibration.

## Replay the recorded Isaac route

Run on the workstation with ROS 2 Humble and the project Python environment.

```text
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip [--arm-rate 1..5] [--payload package|empty | --observer-waypoint N] [--on-nuc [--empty-stream steady|fast-return|flow]] [--check]
```

Use the validation ZIP from the [take13 Isaac run](../../results/shelf_restock/retail-voxel-sync-20261211.json). With `--check`, the launcher reads the archive, validates the controller references and gripper openings against the archived URDF and exits before contacting ROS or the New NUC. The source is the live controller reference stream in `take13/direct-grasp-oxz79evf/tracking.jsonl`. It retains enough waypoints to stay within one encoder count of the recorded joint path. The archive supplies the static fixture and SRDF, the held-pouch pose and the recorded correction used to reconstruct the release pose.

The attended live command without `--check` performs the passive CAN preflight and checks the existing controller preload and hold, controller claims and live URDF on the New NUC. It uses the live model for limits and isolated MoveIt validation. At a supported, stationary start, it can make a checked inward correction for a small measured overrun, with every commanded target inside its joint limits. It then runs HOME, the recorded start and approach, grasp, lift, placement and return automatically. This mode uses live joints and gripper feedback without camera input. Align the physical pouch and shelf with the archived geometry and confirm clearance along the full route before starting.

If a recorded arm waypoint finishes outside its measured tolerance, replay can use up to three corrections within the live joint limits. At `left_observe`, each span and trim starts at the fresh, stationary reference of the verified left joint trajectory controller (JTC). MoveIt checks paths from both the measured pose and the supporting reference, and replay verifies the hold again after planning. The endpoint requires joint errors within 0.015 rad and speeds ≤0.03 rad/s for 250 ms of advancing encoder time. During a `--payload empty` cycle, only left J2 at `left_observe` uses 0.018 rad and must also be inside its live limits. The separate `--observer-waypoint` trial keeps 0.015 rad on all joints. [Left shoulder evidence](#left-shoulder-hold-at-the-observation-waypoint).

Recorded replay's optional `--arm-rate` ranges from 1 to 5 and defaults to 1. It changes selected transit velocity caps up to 0.175 rad/s while retaining nominal acceleration/jerk bounds and contact/gripper rates. A dynamic following fault first lets the finite buffered trajectory brake, then rechecks the remaining route from measured joints. At most two transit recoveries reduce the velocity cap to at most 1× and then lower; continued divergence stops. This is not a guarantee of fivefold physical speed. The actual archive passed the offline check below for all 72,485 controller-reference axis values:

```bash
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --check --arm-rate 5
```

`/cod_grasp/obstacle_stop` is a separate transient-local `std_msgs/msg/Bool` input. Replay starts clear when no publisher is present. On the default recorded replay, a `true` stops refreshing finite trajectory windows. An explicit `false` permits that replay to discard stale commands, revalidate the remaining path from measured standstill and continue. During an active `flow` MoveIt goal, a `true` cancels the segment and ends the run. A subsequent `flow` run requires the normal supported start and a fresh path check. When enabled separately, the profile-based perception process sends this topic when it confirms a hand inside the work area and clears it after a valid clear result. The profile-based `together` mode uses the hand-clear lease described below.

### Empty-gripper replay on the New NUC

The workstation runs recorded motion and private MoveIt by default. `--payload empty` follows the archived route, verifies an empty pinch, opens the gripper at the shelf and returns. Adding `--on-nuc` runs the feedback loop with the existing JTCs in `openarm-dev-lab`, ROS domain 4, namespace `/openarm_dev_lab`. Route validation runs there on localhost MoveIt domain 191. The optional whole-goal executor for `flow` runs on control domain 4. The workstation stages the checked archive and sends an SSH heartbeat every 150 ms. This mode requires base speed (0.035 rad/s), a cleared route and an attending operator. The camera-free replay has no live A–F hand protection. [Data flow](#data-flow-and-stop-behavior).

**Prepare the archive and DDS profiles.** On the workstation, the first command checks the archive offline. For a direct SSH connection, the client and server fields of `SSH_CONNECTION` provide the workstation and NUC addresses for that session. Keep the paired profiles private and regenerate them if an address changes.

```bash
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --payload empty --on-nuc --check
read -r station_ipv4 station_port nuc_ipv4 nuc_port < <(
  ssh -T -x -o BatchMode=yes tidybot_openarm_new 'printf "%s\n" "$SSH_CONNECTION"'
)
dds_dir="$(mktemp -d)/peers"
python3 hardware/retail_grasp/fixed_dds.py --station "$station_ipv4" --nuc "$nuc_ipv4" --output "$dds_dir"
```

**Match the driver environment.** For workstation domain-4 DDS clients, export `FASTRTPS_DEFAULT_PROFILES_FILE="$dds_dir/direct-station.xml"`. Place `direct-nuc.xml` at a private absolute path inside the NUC container. The private `direct-launch.sh` receipt records the driver's `FASTRTPS_DEFAULT_PROFILES_FILE` pointing to that NUC file, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS`, `ROS_DOMAIN_ID=4` and `ROS_LOCALHOST_ONLY=0`. Its checksums and CAN counters belong to that capture. At the next authorized, supported bringup, verify the current driver, profile, controller owner and advancing replies from all 16 motors on right `can1` and left `can2`. The launcher requires an already verified, running driver. On the workstation export `OPENARM_NUC_DDS_PROFILE` with the absolute path of the NUC copy. If the NUC needs a CAN reader, export `OPENARM_CANDUMP` with the path of a trusted NUC-compatible executable on the workstation. [Profile generator](fixed_dds.py) · [NUC launcher](fixed_nuc.py).

**First physical attempt, December 15.** With gravity scale 0.6 and left/right caps of 2.0/0.0 Nm, the empty trial stopped at `supported_home` before `left_observe`. Left J4's +0.005 rad target produced a −0.008202 rad reading on all 45 samples in the final two seconds. Both arms shut down cleanly at 12:06:05 Taipei time. After power cycling, all 16 drives reported disabled on three checks. Each returned J4 encoder code `0x7FE9` (−0.008583 rad). A later attended test checked the elbow's mechanical zero and feedback. [First trial receipts](../../results/shelf_restock/take13-empty-20261215.json) · [Calibration and follow-up](#j4-calibration-and-left-observation-replay).

In a 23-second NUC sample the greatest joint-state age was 4.21 ms. An earlier window reached 608.8 ms. During an empty cycle, feedback older than 250 ms pauses command refresh while replay waits for a fresh sample. The original sample's age sets the 500 ms deadline. The empty cycle also uses 500 ms for an encoder sequence that stops advancing. Other modes retain the 240 ms sequence check. CAN feedback, controller ownership and tracking protections still apply.

The physical attempt checked CAN availability and ran with a 500 ms joint feedback deadline. No stale-frame wait was needed in the NUC run. After shutdown, the matching 500 ms sequence watchdog, the empty-cycle J2 tolerance, and two startup checks passed offline tests. The NUC launcher compares all 16 stationary ROS positions with CAN after MoveIt starts. A supported startup correction now requires 300 ms of stationary readings inside the limits. The workstation and NUC each passed 18 offline MoveIt checks over 13,888 states using gripper openings derived from the recording and a simulated gripper. The physical trial ended before any gripper motion. The software suite passed 641 tests with two existing warnings, excluding `sim3d` and `shoulder_view`. The 13 offline comparisons in the run evidence used the December 13 shoulder trace and a virtual actuator. At scale 0.6 and a 2.0 Nm left cap, the absolute J2 error was 0.00677 rad with either endpoint tolerance. Raising the scale to 0.7 or 0.8 gave the same J2 error and increased the largest residual on the other left joints. The measured J4 pose in the December 15 trial gives an estimated gravity term of −0.04289 Nm at scale 0.6, opposing the positive correction. That first attempt used the existing motor gains and encoder zeros. [Run evidence](../../results/shelf_restock/take13-empty-20261215.json).

### J4 calibration and left observation replay

At the operator-confirmed physical zero, Enactic's `openarm-can-set-zero` wrote left J4 once. Its encoder changed from `0x7FE7` (−0.00935 rad) to `0x7FFF` (−0.00019 rad). The other 15 position codes stayed the same. From this exact pose, a +0.005 rad command registered zero encoder ticks and the 300 ms in-range check stopped the trial. At a separately supported 1–2° bend, J4 read +0.03147 rad before enabling and +0.00248 rad after the driver's return to zero. All 16 drives then provided 300 enabled samples each. Retention of the new zero through a subsequent power cycle remains unverified. [Enactic V1 reference pose](https://docs.openarm.dev/1.0/software/setup/motor-config/#step-2-zero-position-calibration) · [Calibration receipts](../../results/shelf_restock/take13-j4-observer-20261215.json).

| Physical step | Recorded result |
|---|---|
| Empty `left_observe`, waypoints 3 → 4 | J2 targets were −0.619119 and −0.618319 rad. With the supporting controller reference at −0.675529 rad, J2 measured −0.612840 rad, 0.00548 rad from waypoint 4. After the controller was commanded toward the nominal waypoint again, J2 settled at −0.590333 rad. The 0.02799 rad error exceeded the 0.018 rad empty-shoulder tolerance. The run ended before pickup. |
| Left-only return | The immediate endpoint check reported 0.01564 rad of left J5 error against the 0.015 rad limit. A later read-only check covered 300 advancing packets over 2.99 s. J5 was 0.00916 rad from its park target and the largest left-arm error was 0.01127 rad. Neither arm had a trajectory publisher during that readback. |

When an empty observation waypoint is already inside tolerance, replay now validates the path from both the encoders and the supporting JTC reference. It verifies 250 ms of advancing, stationary feedback and the same supporting reference before advancing the waypoint without sending another trajectory. The NUC reproduced the recorded waypoint 3 → 4 transition with that reference intact. The first CAN capture now allows up to 250 ms for all 16 fresh enabled replies before creating command publishers. The NUC received the complete set in 4.26 ms. Subsequent CAN checks retain their existing timing. The retail regression suite passed 653 tests with two existing warnings. [Trace replay and test evidence](../../results/shelf_restock/take13-j4-observer-20261215.json).

The static gravity calculation covered 4,683 unloaded reference samples on the original route. With the trial's gravity settings, estimated tracking error exceeded the 0.105 rad hard limit at 198 samples. The highest estimate was 0.16997 rad at right J2 during `return_wrist`. A second offline calculation with 0.6 scale and 2.0 Nm caps on both arms still reached 0.12997 rad. This calculation used the URDF and position gains and excluded friction, inertia and contact. The full physical route and the revised adjacent-waypoint hold still need separate verification. [Load estimates and reproduction inputs](../../results/shelf_restock/take13-j4-observer-20261215.json).

### Modified right-arm empty cycle

One attended trial followed a modified take13 route through pickup, shelf and return. Private NUC runners resumed from checked holds using the right JTC and right gripper. Both arms used gravity scale 0.6 with 2.0 Nm caps. The greatest recorded left-joint displacement from its initial pose was 0.00076 rad. There was no package, camera input or live A–F hand check. The standard `--on-nuc` command runs the archived route. The lab's Unity bridge is a separate teleoperation setup. [Unity comparison](#left-shoulder-hold-at-the-observation-waypoint) · [Route and scope records](../../results/shelf_restock/take13-right-empty-20261215.json).

| Physical stage | Measured result |
|---|---|
| Pickup and empty pinch | Maximum joint error at pickup was 0.01157 rad. The right single-finger reading opened to 21.23 mm and closed to 1.96 mm, where the original pinch check stopped. After unloading, 43 samples confirmed a 2.00 mm hold with peak absolute shaft torque of 0.0122 Nm. |
| Carry and shelf | Right J2 tracking lag reached 0.06660 rad during carry. The remaining path used a shoulder angle with a lower modeled gravity load. A left-arm hold check paused that approach. After revalidation the right arm reached the shelf press with 0.01403 rad maximum joint error. The original 28 mm opening settled at 25.64 mm. After unloading, 42 samples confirmed a 25.59 mm open hold. |
| Withdrawal and park | At the 3× return cap (0.105 rad/s), the highest recorded JTC reference speed was 0.10184 rad/s. A missed refresh ended that segment. The remaining 70.44 s transit ran at a 1.5× cap (0.0525 rad/s), followed by one right J2 endpoint correction. Park settled at 13:32:40 Taipei time with 0.01251 rad maximum joint error. Before shutdown, all 16 ROS position channels held constant for 301 samples each and all 16 drives returned 300 enabled CAN replies each. |

At the operator handover, both hardware interfaces deactivated and the controller exited cleanly at 13:34:24. The last CAN replies from all 16 drives reported disabled. At 13:35:10 Docker stopped `openarm-dev-lab` with restart policy `no`. Only the idle sleep process and ROS CLI daemon remained when Docker's timeout ended in SIGKILL (exit 137, OOM false). Other containers remained in place. Hardware testing paused at handover. [Shutdown and final readback](../../results/shelf_restock/take13-right-empty-20261215.json).

The private runner checked the spline and the finite braking path for each 20 ms command window. Its right J2 tracking check required at least 0.002 rad of measured progress per 120 ms while lag was below 0.078 rad, with less than 0.012 rad of additional lag. The hard limit was 0.105 rad. That revision passed 666 retail tests with two existing warnings. Its 13 focused tests covered interpolation, joint and braking limits, missed windows, right-shoulder tracking and left-arm hold detection. Run the focused tests from the checkout root on ROS 2 Humble. [Trajectory code](fixed_stream.py) · [Offline tests](test_fixed_stream.py) · [Measured trace and test results](../../results/shelf_restock/take13-right-empty-20261215.json).

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/hardware/retail_grasp:$PWD/hardware/retail_grasp/single:$PWD/hardware/hand_guided:$PWD/.agents/skills/openarm-can-diagnostics/scripts:${PYTHONPATH:-}"
python3 -m pytest -q hardware/retail_grasp/test_fixed_stream.py
```

### Optional right-arm empty transfer

The comparison site runs ROS domain 44, resolves the CAN interfaces automatically and applies a build-time patch that starts each arm at a fresh, stationary measured pose. Its launch starts a 100 Hz controller manager with the arm JTCs and MoveIt. MoveIt submits each planned trajectory to `/{left,right}_joint_trajectory_controller/follow_joint_trajectory`. The site's separate Unity adapter publishes smoothed, rate-limited targets at 50 Hz to the forward position controllers, with a default Ready tolerance of 0.10 rad. The adapter matches our archived source. The specified launch starts no Unity node, and the classmate's session parameters are unknown. [Site launch](https://github.com/LesterLiou/openarm-bringup/blob/949f0394c0640b53dc296a56096709a316e24c72/launch/arm.launch.py#L45-L69) · [Image and controller configuration](https://github.com/LesterLiou/openarm-bringup/blob/949f0394c0640b53dc296a56096709a316e24c72/Dockerfile#L20-L35) · [Site interfaces](https://github.com/LesterLiou/openarm-bringup/blob/949f0394c0640b53dc296a56096709a316e24c72/docs/INTEGRATION.md#L19-L40) · [Measured-position startup patch](https://github.com/LesterLiou/openarm-bringup/blob/949f0394c0640b53dc296a56096709a316e24c72/patches/start-at-measured-position.patch) · [Pinned JTC YAML](https://github.com/hrc-pme/openarm_dev/blob/c5dd41c7c94e871e811b919c25d1a99c8113e272/docker/openarm_v10_bimanual_moveit_controllers.yaml) · [Unity adapter](https://github.com/hrc-pme/openarm_dev/blob/c5dd41c7c94e871e811b919c25d1a99c8113e272/ros2_ws/src/openarm_unity_teleop/openarm_unity_teleop/unity_adapter_node.py).

Our empty replay uses the New NUC's existing domain 4 driver, right `can1` and left `can2`. Both setups use right J2 gains Kp 50 and Kd 3.5. The comparison site's pinned position driver passes the commanded torque to the motors. The New NUC profile already adds model-based gravity feedforward at scale 0.6 with a 2.0 Nm cap per joint. The optional right-arm routes use the New NUC driver and its existing gains. [Pinned hardware implementation](https://github.com/hrc-pme/openarm_dev/blob/c5dd41c7c94e871e811b919c25d1a99c8113e272/ros2_ws/src/openarm_ros2/openarm_hardware/src/v10_simple_hardware.cpp) · [Pinned joint gains](https://github.com/hrc-pme/openarm_dev/blob/c5dd41c7c94e871e811b919c25d1a99c8113e272/ros2_ws/src/openarm_description/config/arm/v10/control_gains.yaml).

The usual `--payload empty --on-nuc` command selects the archived replay. Each command below verifies the original take13 ZIP and samples the nominal route offline. The `flow` check also reports the number of timed points in each complete MoveIt goal.

```bash
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --payload empty --on-nuc --empty-stream steady --check
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --payload empty --on-nuc --empty-stream fast-return --check
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --payload empty --on-nuc --empty-stream flow --check
```

All modes hold the left arm near home. The right arm moves from park to pickup, closes the empty gripper, and travels through lift and shelf approach to the shelf. It opens the gripper, then withdraws through the approach and lift to park. The outbound transfer cap is 0.0525 rad/s. Return caps are 0.0525 rad/s for `steady`, 0.105 rad/s for `fast-return` and 0.070 rad/s for `flow`. The lower-load 0.820 rad shelf approach is common to all three. At the earlier physical carry pause the measured J2 lag was 0.06651 rad, while the unloaded static model predicted 0.03735 rad. [Trajectory and gripper implementation](fixed_empty.py) · [Earlier gravity and tracking measurements](../../results/shelf_restock/empty-stream-offline-20261215.json).

`flow` rounds its two internal turns over 0.055 rad on either side of each waypoint and caps the short shelf segment at 0.035 rad/s. The surveyed route is checked first from the encoders and supporting joint trajectory controller (JTC) reference. A separate MoveIt `move_group` on control domain 4 receives one `ExecuteTrajectory` goal per right-arm segment. The guard verifies the trajectory fingerprint and forwards it to the existing right JTC as one `FollowJointTrajectory` goal. This applies to the move to park when needed, the pickup approach, each transfer, and any checked arm correction. Both actions must report success before the measured endpoint check. The outbound and return goals each contain 12 timed points and take a planned 75.696 s and 68.594 s from the archived supporting references. The local CLI uses a nominal pickup and reports 75.729 s outbound. Pickup, gripper close, shelf arrival, gripper open and park remain distinct feedback gates. [MoveIt execution](fixed_moveit.py) · [Offline execution and cancellation evidence](../../results/shelf_restock/moveit-execution-20261215.json).

During an active `flow` goal the motion process sends a local heartbeat about every 20 ms. Loss of that process or expiry of its 135 ms deadline causes an independent guard to request cancellation of the identified right JTC goal. It retries every 100 ms while the controller goal is pending cancellation. An obstacle signal or tracking fault also cancels the goal. While running, the motion process checks for a terminal JTC status and 250 ms of fresh joint feedback at or below 0.03 rad/s. If it cannot confirm standstill within two seconds, it records that the operator must check. Resumption requires a new check from measured rest. The outgoing action is already buffered in the JTC, so travel before a stop depends on cancellation and actuator response. The 0.0175 rad future-reference bound belongs to the earlier 20 ms `flow` stream. Physical stop time and travel for the complete-goal mode remain unmeasured. [Independent cancellation guard](fixed_moveit_guard.py) · [Historical streamed-flow comparison](../../results/shelf_restock/bringup-comparison-20261215.json).

For a moving right J2 with 0.066–0.078 rad of lag, the software checks progress every 120 ms. A positive requested advance requires at least half that advance in the commanded direction, bounded between one encoder tick and 0.002 rad. An increase in lag of 0.012 rad or a 0.105 rad error stops the motion. A stationary endpoint outside 0.015 rad but below 0.066 rad can enter a MoveIt-checked correction after 500 ms of stable, advancing feedback. Arrival still requires 250 ms within tolerance. `steady` and `fast-return` continue sending finite windows with checked braking paths and a 0.0175 rad future-reference travel bound per joint.

The empty gripper holds 2.0 mm closed or 25.7 mm open. Each transition requires at least 15 distinct CAN readings spanning 0.50 s, position within 0.5 mm of target, CAN and ROS widths within 0.2 mm, and absolute shaft torque below 0.10 Nm. The motion process continues monitoring the gripper hold during arm travel. A physical run requires the operator to return the machine explicitly, both arms supported, a cleared workcell, and the previously verified driver and controllers already running with gravity scale 0.6 and 2.0 Nm caps on both arms. The launcher requires an attended SSH heartbeat and never starts the driver. The camera-free route has no live A–F hand check. The afternoon validation ran offline after both arms were disabled and the lab container was stopped. [Startup and DDS checks](#empty-gripper-replay-on-the-new-nuc) · [MoveIt execution probe and reproduction](../../research/field_reliability/README.md#flow-右臂整段-moveit-執行).

### Left shoulder hold at the observation waypoint

On December 13 the take13 replay stopped at waypoint 3 of 5 in `left_observe`. The requested left J2 angle was −0.619119 rad. After 3.20 s of stationary feedback (73 samples), the JTC reference was −0.672826 rad and the encoder read −0.584611 rad. The arm was 0.03451 rad (1.98°) short of its waypoint. The larger 0.08822 rad gap was between the controller reference and the encoder. Each of the three trim trajectories reset the supporting reference toward the measured angle by 0.08677, 0.08587 and 0.08860 rad respectively. The capture's hardware description set gravity scale to zero on both arms. [Physical stop record](../../results/shelf_restock/new-nuc-fixed-20261213.json) · [Trace and gravity audit](../../results/shelf_restock/left-observer-gravity-20261214.json).

The archived NUC driver calculates gravity from the measured joints with Orocos KDL. At the final pose its original hardware library returned −4.15447 Nm on J2. The position term implied by `Kp × (q_ref − q)` was −4.41075 Nm. Their sign and magnitude support a gravity contribution. The historical trace lacks measured J2 torque. In new tracking logs, `joint_state_effort` records the available `JointState.effort` values in controller joint order when source stamps differ by at most 25 ms. Missing measurements appear as `null`. [Archived lab software](../openarm_dev/README.md) · [Offline audit](../../research/field_reliability/audit_gravity_hold.py).

The Unity adapter in the lab's archived `ros2_ws` source and normal install sends smoothed, speed- and acceleration-limited positions at 50 Hz to the forward position controllers. Its default Ready tolerance is 0.10 rad. Those settings explain how motion can look smooth with a static offset. The parameters used in the classmate's session are unknown. Enactic tested its VR stack on V2 and describes its V1 VR work as a simulation prototype. Its tracking FAQ attributes sag to gravity acting against low position gains and recommends checking the tool position. [Lab software archive](https://github.com/Laiting20021202/social-safety-decision/releases/tag/openarm-dev-lab-20261213) · [Enactic V1 VR discussion](https://github.com/enactic/openarm/discussions/600) · [Enactic tracking FAQ](https://docs.openarm.dev/faq/).

Two local replays used the archived arm model, measured offsets, a virtual actuator and the workstation's MoveIt. The candidate scale of 0.6, capped at 2.0 Nm per left joint and 0.0 Nm on the right, supplied −2.0 Nm on J2 at the failed waypoint.

| Offline replay | Zero feedforward | Candidate left-arm feedforward |
|---|---|---|
| Stationary waypoint 3 alone | Tracking guard stopped at a 0.08677 rad J2 gap | Reached after 2 trims, 6 paths and 164 MoveIt states |
| Normal observer entry through waypoints 1–3 | Tracking guard stopped at a 0.06755 rad J2 gap before waypoint 3 | Reached after 4 trims in total, 17 paths and 3,398 MoveIt states |

In the three-waypoint replay, the largest change between a span's initial command and its existing controller reference was 0 rad. The final absolute error was 0.00677 rad on J2 and 0.01023 rad at the worst left joint. Friction, cable forces and the actual wrist load still need measuring on this machine. [Replay assumptions, hashes and results](../../results/shelf_restock/left-observer-gravity-20261214.json).

Run the recorded hold audit from the checkout root with the original run directory. On the workstation, `~/.local/state/openarm-drive-check-20261214-evidence/REPLAY.md` gives the commands for the archived driver probe and both MoveIt replays. The retail regression suite passed 609 tests with two existing warnings, excluding `sim3d` and `shoulder_view`. [Test scope and input hashes](../../results/shelf_restock/left-observer-gravity-20261214.json).

```bash
python3 research/field_reliability/audit_gravity_hold.py /path/to/openarm-fixed-run --side left --stage left_observe
```

Check the target offline before reserving the equipment. The command reads the archive, reports the seven left joint targets for waypoint 3, and exits before ROS discovery.

```bash
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --observer-waypoint 3 --check
```

For the baseline and candidate trials, establish the same verified, load-bearing start pose before the observation route during each attended, supported bringup. The existing controller must already hold the arm there. At entry, `Native.existing_hold` requires every left controller reference to be within 0.055 rad of its encoder. If J2 still shows the previous stop's 0.08822 rad gap, the launcher declines control before sending a trajectory. [Controller entry check](native.py).

1. In the supported workcell, confirm the current URDF, controller owner and passive CAN preflight on `tidybot_openarm_new`. The captured trial used `openarm-dev-lab`, ROS domain 4, namespace `/openarm_dev_lab`, left `can2` and right `can1`. Record the installed driver identity, wrist load and mechanical reference pose. Compare encoder angle to an independent physical angle or TCP measurement before interpreting a joint zero offset. [New NUC bringup](../openarm_dev/README.md#open-the-container-and-start-both-arms) · [Enactic V1 zero-position procedure](https://docs.openarm.dev/1.0/software/setup/motor-config/#step-2-zero-position-calibration).
2. At the next authorized bringup, the three candidate arguments are `gravity_compensation_scale:=0.6 left_gravity_torque_limit_nm:=2.0 right_gravity_torque_limit_nm:=0.0` on the existing `openarm_bringup openarm.bimanual.launch.py` launcher. The scale of 0.6 comes from a prior lab setting. Because the scale is shared, the zero right cap preserves that arm's recorded zero feedforward. The 2.0 Nm cap applies to the modeled gravity term on each left joint. The hardware's `on_activate` enables the motors and requests a return to zero, so configuration changes belong to a supported, cleared startup with the current operator's authorization.
3. Run the command below at the recorded baseline and at the candidate setting. It starts from verified stationary feedback, checks the left-arm route in MoveIt, and uses only the left JTC command publisher at base speed. It executes the first three `left_observe` waypoints, then exits after the measured hold at waypoint 3. The existing right-arm and gripper controllers maintain their holds. Keep support available throughout and let the arm carry its own load during measurement. Record both arms' `gravity_monitor` logs (raw torque and scale), limits from the live URDF, JTC references and measured position, velocity and effort. Require all seven left joint errors ≤0.015 rad and speeds ≤0.03 rad/s for 250 ms. A wrong torque sign, growing residual, oscillation or a stale or changed controller ends the trial. Preserve the supporting hold for the operator and restore the recorded baseline at a supported restart. An independent angle or TCP measurement at another shoulder angle and after approaching from the opposite direction helps distinguish a joint zero offset from load or friction. [Tracking and hold checks](fixed_isaac_motion.py) · [Recorded conditions](../../results/shelf_restock/left-observer-gravity-20261214.json).

```bash
./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --observer-waypoint 3
```

## Profile for the physical workcell

Copy [the profile template](fixed-new.example.json) and fill it with measurements from this installation. The template is incomplete. Paths can be absolute or relative to the profile. Keep the previous hardware route and Isaac poses as separate records.

| Input | Fields and source |
|---|---|
| Site profile | The template records control domain `4`, `control_namespace` `/openarm_dev_lab` and `ros_container` `openarm-dev-lab`. The live URDF maps the right arm to `can1` and the left to `can2`. The base uses `can0`. Fill in the observed `camera_domain`. In `camera_topics`, assign each camera its full ROS `node`, topic `prefix` and actual optical `frame`. Supply measured `workspace_bounds_m` as min and max XYZ corners in `openarm_body_link0` in metres. Include the arm, gripper and carried pouch along the taught route when surveying the protected area. Set the `workcell`, `mount`, `hand_checkpoint` and `route` paths. The checkpoint must match the stage E SHA-256 in [the profile reader](fixed_profile.py). |
| Camera deployment | Optional `camera_container` selects the container hosting the two ROS camera nodes; it defaults to `ros_container` for existing profiles. The current preview uses `openarm-dev-lab-camera-preview`, ROS 2 Humble localhost domain `143`, independently of the arm-control container. |
| `workcell` directory | Save `native.urdf` from the live `/openarm_dev_lab/robot_description`, the matching MoveIt `robot.srdf` and a physical pouch print `reference.jpg`. The URDF must match the live bytes and the verified hardware interface for each arm. |
| `workcell/request.json` | Use the surveyed physical `scene`. The reference pouch and shelf view use `occupied_front_m`, `board_x_m`, `occupied_center_m` and `deck_z_m`. Include `scene.visible_bounds_m` as the surveyed XY min and max for pouch tracking. Use `chest.size` as decoded RGB `[height, width]`, `chest.base_from_chest` as the same matrix saved in the mount, and `chest.print_scale_m` as the width and height of the reference print in metres. Include the joint snapshot under `joints` for viewer initialization. Motion replaces it with current feedback in the MoveIt request. Supply `fixed_obstacles` with measured `support` and `shelf` AABBs and any other obstacles in the motion volume. Each object has min and max XYZ in the base frame in metres. `placed_fixed_pouch` is reserved for the withdrawal check. |
| `mount.json` | Set `cameras` to the serial map, `robot_sha256` to the URDF hash, and `base_from_chest` and `hand_from_wrist` to the measured rigid 4 × 4 optical transforms in metres. The chest is `camera1` (serial `243522070379`) and the left wrist is `fixed_left` (serial `327322062928`). Save `errors_mm` and `errors_deg` as paired residual arrays with at least six entries. The profile limits each residual to 15 mm and 2°. Under `camera_info.camera1` and `camera_info.fixed_left`, save `size` as `[width, height]`, nine row-major `K` values, distortion vector `D` and `distortion_model` from live ROS CameraInfo. |
| Route file | Set `robot_sha256` and `workcell_sha256` from the exact URDF and request file bytes. Record `left_poses` as named seven-joint vectors in radians, a `default_left` observation pose, and `right_park`. The optional `home_left` names an entry in `left_poses` for `HOME`. It defaults to `default_left`. In `right_stages`, give seven-joint waypoints for `approach`, `lift`, `transfer`, `seat` and `withdraw`. The last withdrawal waypoint is `right_park`. Also record `open_m` for the gripper opening within the measured limits and the 18–44 mm software range, `pouch_in_tool` as a rigid tool-from-pouch transform in metres, and `placed_pouch_bounds_m` as the surveyed min and max XYZ corners in the base frame. |

Profile validation checks format, hashes, bounds and joint limits. The surveyed workspace and route still need on-site review for coverage, clearance and the actual pouch fit.

The private view-only harness can diagnose live inputs with the user-approved provisional geometry. This does not relax the measured-input requirements of `fixed-test perception --profile` or the physical motion profile. There is no tracked preview CLI for that private harness.

## Physical preview and demo A-F alignment

The preview uses physical RGB and encoders; its read-only viewer publishes neither motion commands nor guard/stop permissions. The camera sidecar supplies chest D435 `243522070379` and wrist D415 `327322062928` RGB at 640×480/15 Hz, with no CAN role. Camera data uses the SSH relay independently of controller readback in `openarm-dev-lab`. The user restored the domain-4 bringup after the historical outage; `can1` is the right arm and `can2` the left.

A one-time aligned physical chest RGB-D survey now anchors the static visual landmarks and print/ROI preview. Depth was then disabled again on both cameras; subsequent overlay updates use RGB and the depth-anchored real print fit. Independent absolute extrinsic calibration still needs a known reference in the robot base frame. This setup survey does not provide the demo's online chest-only fallback or establish a qualified motion profile.

| Demo stage | Current physical preview and limits |
|---|---|
| A · Inputs | Concurrent physical RGB, SDK CameraInfo and joint feedback were verified again after the user restored bringup. The isolated preview applies a common measured New NUC clock offset to RGB, CameraInfo and joints. Camera and controller containers remain independent. |
| B–C · Geometry | Two-view Thor output was recovered after clock alignment, with a later five-second sample containing 15 colored clouds. Depth-plane orientation refinement assumes base-axis alignment; absolute chest translation and wrist extrinsics remain provisional. A colored cloud alone does not establish fresh hand geometry. |
| D · Memory | The demo-pinned worker processed ordered real pairs with geometry/feature memory, without simulated images or ground-truth hand boxes. A retained scene is not evidence of a fresh inference. |
| E · Hand and scene | Valid 17:46 packets contained `Hand / E` boxes with 40–307 positive cells, including sparse scenes. Some pairs failed the separate metric-scale support check below 32 support points. Earlier inside→clear decisions do not establish current live hand geometry or geometric accuracy. |
| F · Control | This preview has no command or guard publishers. Fixed mode uses work-area bounds and a MoveIt precheck, without the demo's full remaining swept-volume parity. A same-RGB chest-only scene fallback is hooked for read-only diagnosis when anchor checks pass, but no fresh successful live chest-only result has been measured; it cannot establish hand clearance. |

RViz uses [grasp-test.rviz](grasp-test.rviz) and take13's `openarm/Shoulder` plugin, built/cached by [shoulder_view/build.sh](shoulder_view/build.sh) and exposed through `AMENT_PREFIX_PATH`. **OpenArm New NUC live** runs on localhost domain `217`. Its separate latched `/cod_grasp/survey_cloud` contains 23,316 static RealSense fixture points. The blue 3D pouch is an RGB refit anchored by that survey, verified after relative scene/view change. Red E hand boxes and orange Thor raw scene points represent live output only while fresh. Static survey/retained pouch displays do not prove live hand clearance or measured base-frame accuracy; both depth streams remain disabled.

The private workstation launcher and adjustable preview JSON are maintained outside Git. The observed procedure starts the scoped SDK/ROS camera sidecar, relays the real camera pair and joint feedback, starts the demo-pinned Thor worker, and runs `grasp_test.view(..., read_only=True)`. The normal guarded `fixed-test perception --profile` path remains separate and requires calibrated inputs.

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
| `RUN` | Reach and verify the selected left observation pose before the right-arm approach. Then follow the taught approach, lift, transfer, seat and withdrawal, checking grip and dense MoveIt samples from measured joints. Only an empty approach in `together` supports the bounded hand pause below. If that approach resumes, hold at its endpoint without closing the gripper and require a pouch-alignment review. An uninterrupted run ends with the right arm at `right_park` and the left at its observation pose. |
| `QUIT` | End an idle terminal session. Use Ctrl+C to interrupt an active command. |

For `HOME`, MoveIt checks each required span from the joints measured immediately before it and then checks the final held state. Each move requires the same hand-clear lease as `LEFT` and `RUN`. The gripper receives no new command. If the session is holding a pouch or has completed placement, clear the workcell before starting a new session for `HOME`.

## Empty right-arm reach cycle

This is a separate attended physical test with an empty right gripper. It keeps the already positioned left arm in place and sends **no left-arm or gripper commands**. Use the current survey directory containing `native.urdf`, `robot.srdf`, `request.json` with padded measured shelf/support obstacles, and `camera-info.json`. The test verifies the existing controller/URDF ownership and plans the bounded reach from fresh measured joints. Its current forward-and-right target adds 0.27 rad to right J1, 0.40 rad to J2 and 0.05 rad to J4 relative to the surveyed park. These are nominal joint targets, not measured travel:

```bash
./hardware/retail_grasp/fixed-test reach --workcell /path/to/survey --cycles 1
```

`--cycles N` exits after N measured out-and-back returns. Omitting it repeats until **Ctrl+C**. Ctrl+C ends this test's publishing; the finite trajectory buffer brakes and the existing controller retains the hold. It is not a motor disable or a controller shutdown. The left arm and both finger positions are monitored without commanding them.

The reach gate reads both physical RGB streams directly through the serial-verified camera relay, checks their exact CameraInfo, and evaluates each full-frame exposure independently of RViz, Thor, `/cod_grasp/fixed_guard` or `/cod_grasp/obstacle_stop`. A hand detected in either image, stale/interrupted RGB or invalid image data prevents further trajectory refresh. Continuing requires a measured brake/hold, three new fresh clear pairs with independently advancing camera timestamps, the same control owner and a fresh MoveIt check of the remaining right-arm path. Left/finger drift ends the test. Dynamic following error allows at most two brake/revalidation attempts, reducing the cap first to the base rate and then half the base rate; unresolved error still stops. This independent gate does not qualify the complete Temporal architecture.

The earlier smaller route completed **seven empty-scene cycles**, with measured forward displacement 86.08–86.48 mm and a 2.93 mm return-position error. These historical results belong to `right-reach.log`. The larger route in `wide-reach.log` completed at least three returns by 19:17 CST. Two consecutive filmed cycles had encoder/FK-derived total displacement 227.98/227.81 mm: forward 130.72/130.45 mm, right 180.64/180.64 mm and up 47.50/47.43 mm. Both returned with 9.78 mm position error, at about 25.2 s per cycle. The original-speed continuous clip contains 1,236 frames over 51.50 s at 1484×938/24 fps (51.533 s selected wall-clock interval); its selected-cycle receipt is `right-reach-demo-measurements.json`. These estimates use live encoders and the robot model, without independent external position measurement. [Reach evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json), key `right_reach_empty_scene`.

Keep the physical **empty-scene** baseline separate from a controlled **real-hand entry/exit** trial, which was not practical on site and remains unperformed. A detector pause in an empty-scene log does not by itself verify a real human intrusion or a stopping distance. This reach mode does not grip a pouch, run the original take13 placement sequence or qualify the profile-based `together` hand gate.

Recording uses a fixed RViz view of the same physical robot graph, cameras and TF so on-site interaction cannot change the recorded angle. Both live views remain labelled chest and left wrist. Operating the robot does not require replacing the existing RViz session.

The saved local focused software run passed 187 tests with two existing warnings; this does not replace physical hand-response acceptance.

## Data flow and stop behavior

The diagram separates the independent right-arm reach from guarded profile motion and recorded replay. Dotted control edges are inactive in the read-only RViz preview. The separate attended calibration lift below did not execute the `together` path.

```mermaid
flowchart LR
    subgraph NUC["New NUC / hrc631-NUC"]
        subgraph CameraSidecar["openarm-dev-lab-camera-preview / Humble / localhost domain 143 / no CAN"]
            Cameras["Physical chest D435 and wrist D415 / RGB 640x480 at 15 Hz"]
            Relay["Read-only cod_fixed_camera_reader / camera_container"]
        end
        subgraph RouteCheck["openarm-dev-lab / localhost route validation / domain 191"]
            NucWorker["active/worker.py"]
            NucMoveIt["Route validation move_group"]
            NucWorker <-->|"/apply_planning_scene and /check_state_validity"| NucMoveIt
        end
        subgraph Control["openarm-dev-lab / existing operator-started control / Humble domain 4"]
            Driver["OpenArm V10 controllers / openarm_dev_lab"]
            Readback["Read-only cod_fixed_controller_readback"]
            NucReplay["fixed_nuc.py / optional base-speed empty replay"]
            EmptyTransfer["fixed_empty.EmptyTransfer / right arm and measured empty gripper"]
            FlowMoveIt["flow only / private execution move_group / control domain 4"]
            FlowGuard["flow only / independent checked_right action server"]
            RightTrial["Private right-only empty trial / fixed_stream.RightTransit"]
            NucWire["Passive candump / right can1 and left can2"]
            NucHold["RecordedDrive / already reached left observation waypoint"]
            NucWire -->|"Startup before command publishers / 16 fresh enabled replies within 250 ms"| NucReplay
            NucReplay -->|"MoveIt-checked measured pose and supporting JTC reference"| NucHold
            NucHold -->|"250 ms measured dwell and same reference / advance waypoint"| NucReplay
            Driver -->|"/openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| NucReplay
            NucReplay -->|"/openarm_dev_lab/{left,right}_joint_trajectory_controller/joint_trajectory and /openarm_dev_lab/right_gripper_controller/commands"| Driver
            NucWire -->|"Positions on both buses and right gripper shaft torque"| EmptyTransfer
            Driver -->|"/openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| EmptyTransfer
            EmptyTransfer -->|"steady and fast-return / /openarm_dev_lab/right_joint_trajectory_controller/joint_trajectory"| Driver
            EmptyTransfer -->|"all empty modes / /openarm_dev_lab/right_gripper_controller/commands"| Driver
            Driver -->|"/openarm_dev_lab/joint_states"| FlowMoveIt
            EmptyTransfer <-->|"/openarm_dev_lab/flow_UUID/execute_trajectory / segment goal and result"| FlowMoveIt
            EmptyTransfer -->|"/openarm_dev_lab/flow_UUID/trajectory_execution_event / stop"| FlowMoveIt
            FlowMoveIt <-->|"/openarm_dev_lab/flow_UUID/checked_right/follow_joint_trajectory / goal and result"| FlowGuard
            EmptyTransfer <-->|"Local socket / hash, UUID and heartbeat to guard / status and result to motion"| FlowGuard
            FlowGuard <-->|"/openarm_dev_lab/right_joint_trajectory_controller/follow_joint_trajectory / goal, cancel and result"| Driver
            EmptyTransfer -->|"Stop only / /openarm_dev_lab/right_joint_trajectory_controller/follow_joint_trajectory/_action/cancel_goal"| Driver
            NucWire -->|"Fresh motor feedback on can1 and can2"| RightTrial
            Driver -->|"/openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| RightTrial
            RightTrial -->|"/openarm_dev_lab/right_joint_trajectory_controller/joint_trajectory and /openarm_dev_lab/right_gripper_controller/commands"| Driver
        end
        NucReplay <-->|"stdin/stdout recorded_validate"| NucWorker
        EmptyTransfer <-->|"stdin/stdout recorded_validate / measured start, supporting reference and swept route"| NucWorker
        RightTrial <-->|"stdin/stdout recorded_validate / remaining route and brake tails"| NucWorker
        Cameras -->|"Camera prefix with /color/image_raw/compressed and /color/camera_info"| Relay
        Relay <-->|"Camera node get_parameters for serial_no"| Cameras
        Readback <-->|"/openarm_dev_lab/controller_manager/list_controllers"| Driver
        Driver -->|"/openarm_dev_lab/robot_description and joint-state publisher DDS participant"| Readback
    end
    subgraph Workstation["Workstation / ROS 2 Humble"]
        Pair["fixed_perception.py / RGB, CameraInfo and exposure-matched wrist FK"]
        JointBridge["Read-only JointState bridge / verified source in control domain 4"]
        ClockMap["Preview only / same measured clock-offset translation for RGB, CameraInfo and joints"]
        Survey["One-time RealSense fixture survey / 23316 points / static latched display"]
        NoHand["Trusted fresh two-camera no-hand evidence / brief reuse does not count a new pair"]
        Viewer["cod_grasp_rviz / live preview localhost domain 217 / no command or guard publishers"]
        RViz["OpenArm New NUC live / grasp-test.rviz and openarm/Shoulder / approximate 3D"]
        Terminal["Attended terminal / HOME, LEFT, RUN and QUIT"]
        Motion["fixed_motion.py / checked paths and measured hold"]
        Reach["right_reach.py / direct serial-verified dual-RGB hand gate / three new clear pairs / right arm only"]
        Pause["Together only / empty right approach after left observer is ready / hand pause up to 30 s"]
        Clear["Measured standstill 250 ms / three post-stop clear pairs / each camera advances"]
        Recheck["Same fresh guard and control owner / revalidate remaining path from measured joints"]
        PickupHold["After resumed approach / hold at pickup / review pouch alignment before grip"]
        Abort["Fault, timeout, owner change, drift, gripper or loaded phase / no automatic resume"]
        Archive["Take13 validation ZIP / joint references, static fixture and pouch fits"]
        Replay["Default workstation replay / full recorded route or selected left observation waypoint"]
        NucLaunch["fixed-test motion --payload empty --on-nuc / attended terminal"]
        RightTerminal["Attended private right-only launcher"]
        Correction["EndpointCorrection / fresh stationary feedback and up to three attempts"]
        Archive -->|"Recorded controller references"| Replay
        Replay -->|"Measured waypoint error exceeds the joint tolerance"| Correction
        Correction -->|"From the verified hold / 250 ms at target / empty left observer J2 0.018 rad, others 0.015 rad"| Replay
        Terminal -->|"HOME checks right park, then left home, then final hold"| Motion
        Pair -->|"Fresh RGB hand evidence"| Viewer
        Pair -->|"Complete fresh no-hand evidence from both views"| NoHand
        NoHand -->|"Fresh paired no-hand evidence can clear / no new Thor wait"| Viewer
        NoHand -->|"Evidence expires or data blindness"| Abort
        Viewer -.->|"Guarded profile mode only / hand_stop and fixed_guard / not published by preview"| Motion
        Motion -->|"Confirmed hand STOP / localized or awaiting localization"| Pause
        Pause -->|"Cease finite-window refresh / keep gripper opening"| Clear
        Clear -->|"Same profile, session and DDS peer / fresh lease"| Recheck
        Recheck -->|"New command after path validation"| Motion
        Motion -->|"Resumed approach reaches endpoint"| PickupHold
        PickupHold -->|"Operator review required / no automatic close"| Terminal
        Pause -->|"Any continuation condition fails"| Abort
        Viewer -.->|"Guarded profile mode only / obstacle_stop / not published by preview"| Replay
        Motion -->|"/cod_grasp/held_pouch"| Viewer
        Viewer -->|"/cod_grasp/cloud, /cod_grasp/recognition and /cod_grasp/status"| RViz
        Survey -->|"Survey data / published separately from live Thor output"| Viewer
        Viewer -->|"/cod_grasp/survey_cloud / static latched"| RViz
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
    Driver -->|"Guarded profile mode / DDS domain 4 joint_states"| Pair
    Driver -->|"Read-only DDS domain 4 joint_states"| JointBridge
    NucLaunch -->|"SSH / verified bundle and 150 ms operator heartbeat"| NucReplay
    NucLaunch -->|"SSH / explicit --empty-stream selection and same heartbeat"| EmptyTransfer
    RightTerminal -->|"SSH / scoped trial and operator heartbeat"| RightTrial
    Readback -->|"SSH confirms source DDS participant"| JointBridge
    Relay -->|"SSH physical RGB and exact CameraInfo / either-eye hand blocks reach refresh"| Reach
    Readback -->|"SSH controller claims, live URDF and publisher identity"| Reach
    Reach -->|"SSH read-only controller inventory"| Readback
    Driver -->|"DDS domain 4 / joint_states and controller feedback / monitor left and fingers"| Reach
    Reach -->|"fixed_validate / measured remaining right-arm path"| Worker
    Worker -->|"State-validity result"| Reach
    Reach -.->|"Attended reach only / /openarm_dev_lab/right_joint_trajectory_controller/joint_trajectory / no left or gripper commands"| Driver
    Relay -->|"Preview RGB and CameraInfo from SSH"| ClockMap
    JointBridge -->|"Verified joint samples"| ClockMap
    ClockMap -->|"Consistent preview stamps / localhost 217"| Pair
    Driver -->|"DDS /openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| Motion
    Motion -->|"SSH docker exec / starts the read-only inventory query"| Readback
    Readback -->|"SSH JSON / controller claims, live URDF and publisher participant ID"| Motion
    Replay -->|"SSH docker exec / same read-only inventory query"| Readback
    Readback -->|"SSH JSON / controller claims, live URDF and publisher participant ID"| Replay
    Driver -->|"DDS /openarm_dev_lab/joint_states and /openarm_dev_lab/{left,right}_joint_trajectory_controller/controller_state"| Replay
    Pair -->|"SSH / RGB pair, camera matrices and same-exposure MediaPipe regions"| Model
    Model -->|"SSH / scene_hand cells, 3D boxes and synchronized scene points"| Viewer
    Motion -->|"stdin / fixed_validate with measured joints, path samples and the HOME hold"| Worker
    Worker -->|"stdout / validation result"| Motion
    Replay -->|"recorded_validate / measured remaining path and left observer holding reference to trim target"| Worker
    Worker -->|"stdout / validation result"| Replay
    Motion -.->|"Attended motion mode only / namespaced joint_trajectory and gripper commands"| Driver
    Replay -.->|"Selected observation waypoint / /openarm_dev_lab/left_joint_trajectory_controller/joint_trajectory"| Driver
    Replay -.->|"Full recorded route / /openarm_dev_lab/{left,right}_joint_trajectory_controller/joint_trajectory and /openarm_dev_lab/right_gripper_controller/commands"| Driver
```

The camera relay checks the physical serial, optical frame and ROS publisher before relaying the original image timestamps and calibration. Thor's RGB and CameraInfo synchronizer allows up to 40 ms across the pair and requires joints within 25 ms of exposure. The independent RGB guard accepts up to 45 ms skew. The profile-based guard requires both cameras and uses the pinned stage E hand checkpoint, with no chest-only depth fallback. RViz shows the synchronized cloud and hand boxes from the same inference. The stop guard evaluates fresher RGB independently of RViz marker lifetime.

The guard starts stopped. It requires joints younger than 250 ms and three clear RGB pairs younger than 450 ms, with both camera timestamps advancing independently. Complete fresh paired no-hand evidence can clear without a new Thor scene. During briefly uneven camera arrivals, the last trusted two-camera clearance can be retained only within its existing RGB freshness limit; reusing it does not count a new clear pair. A hand seen in either view forces immediate reassessment. Expired or missing camera/joint evidence cannot clear the guard; a positive hand with unavailable or stale 3D remains unresolved and stops.

When a hand needs 3D evaluation, the paired Thor result must be younger than 1.25 s. The current New NUC policy stops for an unresolved hand or a qualified 3D hand box intersecting the whole protected workspace, with 20 mm expansion. This AABB policy is the remaining mismatch with F: the required check compares E’s box against the remaining arm/gripper/pouch sweep. Reuse `Guard.assess_voxel_hands` and `RouteSweep.metric_hit(remaining=True)` when wiring F; do not replace that route-specific check with a whole-workspace stop or a new whole-scene freshness requirement. [A–F mapping](../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收).

The Bool at `/cod_grasp/hand_stop` can veto motion when true. Permission requires a fresh `std_msgs/msg/String` lease on `/cod_grasp/fixed_guard` containing the session, wall-clock `stamp_ns`, `stop` and a digest of the profile, URDF, workcell request, camera mount and resolved `control_namespace`. The lease expires after 350 ms. Both topics must have one expected publisher from the same DDS participant. In `together`, the lease also carries `condition` and `clear_pair_ns` for the bounded approach continuation. An explicit Bool `false` alone does not grant permission.

`together` preserves the left-arm-ready → right-arm workflow. A localized or not-yet-localized hand may pause only the empty right-arm `approach`, for at most 30 seconds. The process stops refreshing finite trajectory windows while the controller brakes and holds; it retains the gripper opening. Continuation requires the same fresh profile/session/DDS guard, 250 ms of measured standstill, then three fresh clear pairs whose two camera timestamps each advance and all follow the measured stop. The controller owner must remain unchanged, and the left observation hold and gripper opening must stay within the existing tolerances. MoveIt revalidates the unfinished route from measured joints before a new command is built.

Faults or uncertainty, stale data/lease, timeout, peer or controller-owner changes, left-arm drift and changed gripper feedback prevent automatic continuation. Gripper actions, carried-pouch phases and seating do not gain automatic resume. If an empty approach resumed at all, reaching pickup holds the arm without closing the gripper; review the pouch alignment before a later grip. There is no automatic release. Separate profile `motion` retains its stop-and-exit behavior; recorded `--isaac-recording` replay retains its distinct `/cod_grasp/obstacle_stop` Bool clear-by-default mode. Finite-window expiration and the existing controller determine the physical response; neither the 350 ms lease nor the 250 ms standstill gate is a measured hardware stopping time.

## Verification and remaining work

### December 13 physical demo preview

**Historical outage, 17:49 CST:** the user's container did not show the raw ros2_control/device launch, and RViz reported `WAIT / JOINT FEEDBACK UNAVAILABLE`. The cause was not established. The user subsequently restored bringup. A later five-second viewer check received 321 joint updates, maximum gap 0.039 s, and 15 colored point-cloud frames containing 2,762–2,884 points each. The static survey and retained pouch display remain distinct from fresh hand evidence.

After the user started the New NUC bringup, a read-only check observed five active controllers and 16 live joint values. `can1` and `can2` each advanced RX and TX by 1,600 packets over one second, remained `ERROR-ACTIVE` and had zero TEC/REC. These are observations of the user's running controller, not a controller takeover by this preview.

The two physical cameras ran concurrently in the scoped sidecar, and Thor loaded the demo-matching hashes. The first verified scene publish contained 352 real points and RViz subscribed to it. Actual `Hand / E` boxes appeared, with at least five `HAND IN WORK AREA` observations and repeated `CLEAR`. The operator confirmed real hand entry; one log recorded `HAND IN WORK AREA` at 17:23:43.145 CST and `CLEAR` at 17:23:44.329 CST. The 1.184 s interval separates two decisions; it is not finger-entry latency or actuator stopping time. The live hand-outside-work-area trial remains pending. Approximate 3D is not a guarantee of real geometric accuracy. The RViz processes publish no motion commands or physical guard permissions; the separately authorized calibration lift is recorded below. [Physical preview evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json), key `physical_demo_preview`.

When clouds were missing, translating the measured New NUC clock offset consistently for RGB, CameraInfo and joints on the isolated preview recovered a real 2,927-point two-view Thor sample. Valid 17:46 E packets carried boxes with 40–307 positive cells; other pairs failed with fewer than 32 metric-scale support points. E boxes are displayed when valid even if the scene cloud is sparse. The 23,316-point static survey is latched on its own topic. The read-only chest-only scene hook has no successful fresh live result yet. These samples preceded the historical 17:49 outage; the later restored viewer sample is recorded above.

### One-time physical depth survey and RGB updates

The survey captured eight timestamp-matched chest RGB-D triplets. The selected 640×480 depth frame had 295,630 valid pixels; its SHA-256 starts `268d5486`. Pegboard and support plane fits gave an angle of 88.80°, with residuals of 1.35 and 1.17 mm. Assuming those surfaces align with the base axes, the orientation update was 9.85° relative to the Isaac seeds. That assumption does not independently establish absolute chest translation or the wrist mount.

Both cameras were verified with depth disabled after the survey. The RGB print fit now updates the depth-anchored overlays without further depth capture. A subsequent view showed about 85 mm of range change from the survey; this does not identify whether the package, camera or both moved. [Depth receipt, plane fit and RGB update evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json), key `physical_demo_preview`.

### Attended left-only calibration lift

The user authorized one low-speed physical left-arm lift for camera calibration. MoveIt checked 869 states against the padded real-depth fixture. This was a separate attended calibration exercise guarded by fresh dual RGB; the view-only RViz processes still had no command or physical guard publishers.

The initial 0.035 rad/s-cap lift stopped partway with left J7 reference −0.56111 rad versus measured −0.44652 rad, a 0.1146 rad tracking lag. Left J2 missed its target by 0.05155 rad. At that hold, measured speeds were about 0.011 rad/s or less and measured right-arm drift was 0.0 rad. The wrist view still showed the base then. Later observation recovery and the separate upright trial are recorded below; this initial attempt did not qualify a complete lift, calibrated stereo geometry or physical hand-stop behavior. [Calibration-lift plan and tracking evidence](../../results/shelf_restock/new-nuc-fixed-20261213.json), key `physical_demo_preview`.

### Observer recovery and upright attempt

After restored bringup, MoveIt-checked left-arm corrections produced an observation view. The first corrected pose had a maximum **nominal-goal** residual of 0.051248 rad at left J6; the largest **biased controller-reference** tracking error was 0.066634 rad at J4. The right arm's final measured change from its starting pose was 0.0003815 rad. A later image-paired pose had rebounded/shifted to a 0.079859 rad nominal residual, so view acquisition did not prove the earlier tolerance remained held. A separate retry logged two corrections and a 0.051630 rad nominal residual, with right-arm change 0.0 relative to that retry's start. Fresh pose validation remains necessary before further motion.

The separate wrist-upright plan checked 612 states. Its requested 0.175 rad/s cap gave a planned peak of 0.0933 rad/s, with nominal durations 33.75 s at the base cap and 21.10 s at the raised cap. The physical attempt encountered about 0.113 rad left-J7 following lag, let the finite trajectory brake, rechecked 416 remaining states and reduced to 1×. J7 still diverged, ending the attempt; the last reference-to-measurement lag was about 0.1111 rad. The right arm's measured change was 0.0. This failed partial upright move is not a completed take13 pickup or a physical 5× acceptance.

The user subsequently placed the left observer for the current right-only reach test; it is now left alone. No right-hand grip occurred, and the user returned the pouch to the take13 route. Equal camera height has not been confirmed. [Recovery, nominal/reference definitions and upright failure](../../results/shelf_restock/new-nuc-fixed-20261213.json), keys `physical_demo_preview.observer_recovery_followup` and `physical_demo_preview.upright_wrist_attempt`.

### December 13 take13 left-observation follow-up

The earlier take13 physical replay stopped at `left_observe` before the right-arm task. Its post-stop passive snapshot could not establish the target controller state or read the kernel log. The saved tracking samples and URDF support a separate review of the stationary left shoulder. [Physical trace and passive receipt](../../results/shelf_restock/new-nuc-fixed-20261213.json) · [Left shoulder hold at the observation waypoint](#left-shoulder-hold-at-the-observation-waypoint).

For the recorded `left_observe` segment alone, excluding dwell and endpoint retries, exact 5× time compression changes 63.26 s to 12.65 s and multiplies acceleration by 25 and jerk by 125. The geometric lower bound at the existing 0.035 rad/s cap is 38.06 s. This is offline timing analysis; no physical rate, gain, tolerance or gate was changed.

The first targeted run passed 95 tests using offline inputs, isolated DDS and synthetic joint feedback. The schema fixture and archive `--check` passed, including 72,485 controller-reference axis values. At that stop inspection, no target controller or measured site profile was available for a `together` trial. The later live preview, depth survey and separate partial calibration lift above do not qualify the `together` motion path. Keep the delivery draft: physical hand-stop response, resumed approach, stopping distance and placement are unverified. The earlier **Recorded OpenArm stop** RViz was a recorded-pose diagnostic.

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

At that controller-check stage, paired ROS RGB/CameraInfo and physical site measurements were still outstanding. The later preview above verifies concurrent camera input with provisional geometry; a measured motion profile, real pickup, upright placement and physical hand-stop response remain unqualified.

### Earlier December 13 diagnostics

- The first read-only snapshot saw `can1` and `can2` in `ERROR-PASSIVE` with no packet counter growth. At 14:14 both buses were `ERROR-WARNING`, with RX 0 and TX 8 unchanged over one second. The earlier isolated container had no arm controller or hardware access. The two camera serials were observed in sequential SDK reads. [Earlier verification record](../../results/shelf_restock/new-nuc-fixed-20261213.json)
- The 15:16 passive CAN sample preceded this namespace check. Both buses were `ERROR-ACTIVE`, with RX and TX each increasing by 2,400 packets per bus over 1.5 seconds.
- Earlier offline tests covered motion, perception and isolated DDS. The combined launcher accepted an offline schema fixture and rejected `can0` as an arm interface. Isolated MoveIt accepted the feasible fixture, vetoed a withdrawal with an overlapping placed-pouch obstacle and passed the check after removing that obstacle.
