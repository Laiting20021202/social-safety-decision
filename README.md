# Social Safety Decision

OpenArm ROS 2 workspace for the thesis **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation**. Hardware testing uses ROS 2 Humble and MoveIt. The simulation environment uses Isaac Sim 4.5.0.

## New NUC empty-gripper trial · December 15

At 13:32:40 Taipei time, the right arm returned to park after reaching the pickup and shelf positions on a modified take13 route. The empty gripper opened, closed and reopened. A missed command window stopped the 3× return. The remaining segment completed at a 1.5× speed cap, with a final park error of 0.01251 rad. This attended trial used private NUC runners, a stationary left arm and no live vision. At handover all 16 drives reported disabled and the lab container stopped. [Measured motion, pauses and return](hardware/retail_grasp/FIXED_NEW_NUC.md#modified-right-arm-empty-cycle) · [Right-arm trial evidence](results/shelf_restock/take13-right-empty-20261215.json).

The comparison site's MoveIt sends a complete trajectory to its controller. Its separate Unity adapter smooths position targets at 50 Hz. Our attended empty replay sends finite trajectories so a missed refresh can brake locally. Alongside `steady` and `fast-return`, the new opt-in `--empty-stream flow --check` previews a continuous right-arm route with rounded turns. From archived controller references the planned shelf transfer took 75.696 s and the return 68.594 s. Four offline MoveIt checks covered 58,858 states. At a matched return pose, a mock JTC completed with 100 ms of injected delay and braked with 250 ms. Hardware testing remains paused at handover. [Bringup and mode comparison](hardware/retail_grasp/FIXED_NEW_NUC.md#optional-right-arm-empty-transfer) · [Reproduction and measurements](research/field_reliability/README.md#站點單一軌跡與-flow-模式比較).

The first take13 empty-gripper trial stopped at `supported_home` on left J4. After a single-joint zero at the operator-confirmed elbow reference, J4 read +0.03147 rad at a supported 1–2° bend. The next physical run passed HOME and left observation waypoint 3, then stopped at waypoint 4 with 0.02799 rad of J2 error. A subsequent trace replay kept the existing shoulder reference when the next waypoint was already within tolerance. This correction still awaits a physical pass. [Calibration, shoulder stop and return](hardware/retail_grasp/FIXED_NEW_NUC.md#j4-calibration-and-left-observation-replay) · [Measured results](results/shelf_restock/take13-j4-observer-20261215.json).

## New NUC reliability revision · December 14

At take13 left observation waypoint 3 of 5, the new NUC's left shoulder (J2) held 0.03451 rad short of its target. The corrected replay starts each trim at the position reference already supporting the arm. The option `--observer-waypoint 3` ends at the original stop and sends trajectory commands only to the left arm controller. An offline replay of the first three waypoints with left-arm gravity compensation reached waypoint 3 with 0.00677 rad J2 error. The largest error across all seven left joints was 0.01023 rad. An empty-arm trial on the new NUC still needs to demonstrate ≤0.015 rad per joint for 250 ms. [Left shoulder trial and acceptance](hardware/retail_grasp/FIXED_NEW_NUC.md#left-shoulder-hold-at-the-observation-waypoint) · [Recorded and modeled results](results/shelf_restock/left-observer-gravity-20261214.json).

The offline revision removes some redundant stops on exactly collinear transit waypoints, adds earlier bounded tracking-lag handling with the existing 0.105 rad limit, and rejects disconnected or unsupported hand-cloud candidates. New NUC paired geometry now needs an independent common-feature stereo audit. Fresh paired no-hand RGB can clear the hand gate; a positive hand with missing or stale 3D remains unresolved and stops. The retail suite passed 603 tests; another 41 geometry checks passed, with five tests overlapping. All five saved physical RGB pairs failed timing/calibration qualification. Deployment, real-camera accuracy and physical stopping remain unverified because `tidybot_openarm_new` was unreachable during this revision. [Findings and next hardware acceptance](research/field_reliability/README.md) · [Verification summary](results/shelf_restock/field-reliability-20261214.json) · [Saved calibration audit](results/shelf_restock/calibration-audit-20261214.json).

The current New NUC fixed routes **do not yet implement stage F of the user-supplied A–F reference**: `WorkspaceStop` checks a whole workspace AABB rather than the remaining arm/gripper/pouch sweep, while `reach` bypasses E–F with its own RGB hand gate. Stage F combines E’s 3D hand boxes with the MoveIt remaining sweep; it does not require the full Temporal scene to be inserted into MoveIt. Keep diagnostic paths separate from A–F acceptance. [Required data flow and remaining connection](docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收).

## Lab environment archive and new NUC migration

The December 13 comparison confirmed that the old lab `openarm-dev` and the new
NUC's stopped container differ: 563 common Debian package versions and 24 compared
source/configuration files changed. The lab-provided environment is archived once,
with attribution, pinned checksums and an offline restore entry point. The live
capture is [published](https://github.com/Laiting20021202/social-safety-decision/releases/tag/openarm-dev-lab-20261213)
and restored on the new NUC in the `openarm-dev-lab` container, using
image tag `laiting-openarm-dev:lab`. The original acceptance matched all 146,584
file hashes and 15,137 symlink targets. The stable-name replacement retains the
same image ID and passed the ROS/native-library smoke check again. The sole
migration workspace is `~/laiting/openarm-dev-lab`. This lab's resident now uses
host networking to expose SocketCAN, with `NET_RAW` and a sleep-only entrypoint;
ROS stays on domain `92` with localhost-only discovery. The generic archive
restore still defaults to `network=none`. The operator-selected D435 chest and D415 arm cameras each
passed ten RGB-D frame pairs, and the requested auto-exposure/white-balance test
completed with five-second warmup reducing the chest tint. After motor power was
restored, an authorized status query received all 16 disabled-drive replies with
zero bus errors. That migration acceptance did not qualify arm mapping, motor
health or motion. The subsequent fixed-route experiments have their own controller,
camera and motion evidence below; new-robot calibration has not been accepted.
[Archive scope, environment versions, comparison and hardware acceptance](hardware/openarm_dev/README.md).
[Enter `openarm-dev-lab` and start both arms on the new NUC](hardware/openarm_dev/README.md#open-the-container-and-start-both-arms).

## Current test system

`grasp-test` performs single-pouch pick and place at the fixed workcell. The workstation plans an adaptive trajectory from reference waypoints, camera observations, and measured joint positions. The left arm raises the wrist camera into an observation pose. The right arm picks up the pouch, adjusts placement while gripping it, releases it and withdraws. MoveIt checks the return of both arms with the released pouch treated as a collision obstacle.

| Task | Where to start |
|---|---|
| Preview the route without sending motion commands | Run `./hardware/retail_grasp/openarm-cod-test grasp-test --preview` from the workstation with live cameras, joint feedback, and the taught reference data. [Test handbook](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Run the same test against Isaac | `./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start` uses live PhysX feedback and two RTX cameras on localhost domain 198, with the same Thor and RViz setup as hardware. Use `--hand inside` or `--hand outside` to select a visitor path and `--feed-offset-mm` to shift the initial pouch. [Hardware and Isaac architecture](hardware/retail_grasp/sim3d/grasp-parity.svg) · [Simulation commands and trial conditions](hardware/retail_grasp/sim3d/README.md#固定工位共用取放測試) · [Parity skill](.agents/skills/openarm-sim-parity/SKILL.md) |
| Run the convenience-store demo | `./hardware/retail_grasp/voxel-grasp-test --isaac --start --hand inside` opens the store with the calibrated hand model and a left-shoulder RViz view. Thor returns scene points and 3D hand evidence from the same RGB pair. [Setup, data flow and checks](hardware/retail_grasp/sim3d/X9.md) · [December 11 measurements](results/shelf_restock/retail-voxel-sync-20261211.json) |
| Record the Isaac hand-intrusion campaign | The v4 X9 protocol schedules 80 trials with 1.5× arm speed during `carry_to_shelf`, visitor approach at 1× and 2×, and measured TCP x = 0.140 m. The recorder collects separate video candidates for an in-path stop and an out-of-path continuation. The workstation SSD holds the raw bags and Thor runs inference. [Protocol, local archive, reporting, and video replay](research/field_reliability/ISAAC_HAND_TRIALS.md) |
| Check the recorded Isaac route for New NUC replay | `./hardware/retail_grasp/fixed-test motion --isaac-recording /path/to/validation.zip --check` reads the take13 archive offline. Add `--payload empty --on-nuc` to select the base-speed empty cycle. [Replay modes and startup](hardware/retail_grasp/FIXED_NEW_NUC.md#replay-the-recorded-isaac-route) |
| Prepare the New NUC fixed-route test | `./hardware/retail_grasp/fixed-test together --profile /path/to/new-nuc.json --check` checks the site inputs offline. [Setup, controls and verification limits](hardware/retail_grasp/FIXED_NEW_NUC.md) |
| Run the attended empty right-arm reach test | `./hardware/retail_grasp/fixed-test reach --workcell /path/to/survey --cycles 1` uses a direct serial-checked dual-RGB gate and commands only the right arm. [Scope, stop and separate hand trial](hardware/retail_grasp/FIXED_NEW_NUC.md#empty-right-arm-reach-cycle) |
| Review the physical A–F preview | [Live hardware RGB/joints, approximate 3D, RViz and remaining limits](hardware/retail_grasp/FIXED_NEW_NUC.md#physical-preview-and-demo-a-f-alignment) |
| Prepare an attended hardware test | [Startup and support requirements](hardware/retail_grasp/NOTES.md) · [Test procedure and ROS 2 interfaces](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Diagnose joint stops and measure hand-triggered stopping | [Joint fault checks, stopping measurements, and trial log](hardware/retail_grasp/NOTES.md#停機排查與手部停止驗收) |
| Review the frozen 15-trial Isaac validation | [Measured outcomes, per-trial recordings, and workstation parity](results/shelf_restock/20261210-isaac-shared-grasp-validation/README.md) |
| Review the Isaac chest-only mapping and placement pilots | [Point clouds, closed-grip press, and open-finger seating](results/shelf_restock/20261210-isaac-chest-tracking/README.md) |
| Review the December 10 pre-fix Isaac comparison | [Trial protocol, individual recordings, and measured outcomes](results/shelf_restock/20261210-isaac-trials/README.md) |
| Review the December 9 evidence | [Existing controller connection](results/shelf_restock/20261209-manual-domain/README.md) · [Startup checks](results/shelf_restock/20261209-manual-start/README.md) · [Thor measurements](results/shelf_restock/20261209-manual-thor/README.md) · [Request validation and RViz screenshot](results/shelf_restock/20261209-request-box/README.md) |
| Find other test modes | [`shelf-auto` and `shelf-stop`](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [`single-pouch` viewpoint and route preview](hardware/retail_grasp/single/README.md) |

### New NUC fixed-route workflow

The workstation validates taught waypoints against the surveyed shelf with private MoveIt. On the New NUC, motion uses ROS 2 Humble control domain 4 and `/openarm_dev_lab` joint feedback; the camera container/domain can be selected independently. The workstation sends motion commands over DDS and reads the controller inventory and live URDF through SSH in the existing `openarm-dev-lab` container. Thor uses the same Temporal MASt3R and stage E hand model as the December 11 Isaac demo. The attended `HOME` command checks and returns the right arm to park, moves the left arm to its named home pose, and verifies the measured hold. Profile-based `together` retains left-observer readiness before right-arm motion. Only an empty right-arm approach can pause for a hand and resume after measured standstill, fresh clearance from the same guard and remaining-route revalidation. After any resumed approach, it holds before gripping for a pouch-alignment review. Fresh complete no-hand evidence can bridge a brief uneven camera update within the existing RGB freshness limits. Positive hand evidence requires current qualified 3D; unknown geometry, actual camera blindness and control faults stop motion. [Guard contract and draft validation scope](hardware/retail_grasp/FIXED_NEW_NUC.md#data-flow-and-stop-behavior)

Motion-only take13 replay uses live joint feedback without camera input. After a physical attempt stopped at `home_right` before grasp, replay gained up to three MoveIt-checked endpoint corrections for the moving arm while retaining the 0.015 rad tolerance. `/cod_grasp/obstacle_stop` pauses replay on `true` and permits revalidation and resumption on `false`. The isolated rerun checked 13,938 MoveIt state samples with a virtual actuator response, and 338 local tests passed. The bringup was stopped in that post-attempt snapshot; the later physical preview initially used the user's restarted controller. Physical correction and placement remain unverified. [Site profile and checks](hardware/retail_grasp/FIXED_NEW_NUC.md) · [December 13 evidence](results/shelf_restock/new-nuc-fixed-20261213.json)

The user restored the New NUC bringup after the earlier joint-feedback outage. A five-second **OpenArm New NUC live** check received 321 joint updates and 15 colored cloud frames. The left arm now stays at its existing observation pose during the independent empty right-arm reach test; neither it nor the gripper receives commands from that test. Both depth streams remain disabled, and absolute chest translation, wrist extrinsics and equal camera height remain unqualified. The earlier small reach completed seven empty-scene cycles at about 8.6 cm forward displacement. The larger forward-and-right test completed at least three returns by 19:17 CST; the two filmed cycles extended 22.80/22.78 cm in total and returned within 9.78 mm. Controlled real-hand entry/exit has not been tested. [Reach scope and stopping](hardware/retail_grasp/FIXED_NEW_NUC.md#empty-right-arm-reach-cycle) · [Live preview and prior evidence](hardware/retail_grasp/FIXED_NEW_NUC.md#physical-preview-and-demo-a-f-alignment)

### Single-pouch test workflow

The attended route includes any required startup correction, left-arm observation, pickup, transfer, placement, and return to rest. HandWatch uses a full-frame pass per camera and withholds further trajectory segments when the hand interferes with the route. After standstill and fresh clearance, the workstation checks the remaining route from measured joints before resuming.

The shared application matches the pouch print in chest RGB and uses right-gripper forward kinematics to estimate the offset in the jaw plane. After lifting, the workstation evaluates left-wrist views and checks the selected motion with MoveIt. Fresh visual evidence can correct the final press while the gripper still holds the pouch. Release requires fresh paired images, a stationary verified grip, hand clearance, and a checked support footprint and gap. After withdrawal, the workstation uses a recent tracked pouch pose or the registered release pose to check a collision-free return from measured joints, right arm first.

### Historical placement and hand-stop trials

The held and released pouch share one track. The workstation combines RGB, exposure-matched joint FK, Thor points, and the measured package size. The fixed chest camera can supply current Thor point maps from consecutive frames when the wrist camera looks away. Reobserved shelf features validate the metric scale. The earlier closed-grip press audit measures the pouch center from the start to the end of the press before the gripper opens. The −3 mm Isaac pilot measured 13.92 mm inward against 14.07 mm planned. It had zero hand stops and the pouch remained upright on the shelf after opening and withdrawal. The P3 Isaac engineering run improved both wrist viewpoints and stopped on a tracking fault during the open-finger push after earlier contact with the pouch top.

Isaac pilot P5 was excluded after a Vulkan memory error interrupted the two camera streams. With two 640 × 360 cameras scheduled at 15 pairs per second, the headless viewport disabled, and updates limited to changes above the pouch mesh tolerance, P6 reached the open-finger push without a GPU interruption. The pouch bottom moved 52.8 mm inward during the push. A collision check blocked the final precision adjustment before the gripper could withdraw. P7 kept 31.70 mm of inward bottom-band movement after the arms returned to rest, with shelf support and zero final drift. The final bottom band was 71.18 mm from the backing at −11.81° yaw, outside the pilot alignment limits. The frozen fifteen-trial Isaac batch uses the P7 stroke, ±12 mm shelf-row registration, and post-release RGB reacquisition.

The first formal trial moved the bottom band 59 mm inward, then stopped at the settling check when the pouch spread the commanded 40 mm finger opening to 44 mm. The revised check accepts measured open fingers during the seating phases and retains the arm settling and shelf support checks. The next engineering block showed stable placement with 34.25 mm retained bottom-band advance and a verified hand hold followed by resumption in a separate intrusion trial. A false detection of the metal gripper and a hold after the visitor left exposed two remaining issues. The visitor trajectory stays fixed, with simulated visibility limited to the logged visit and exposure-matched wrist FK available when visual registration is insufficient.

The next engineering run retained 33.4 mm of inward bottom-band movement at 3.2° yaw. MoveIt blocked late withdrawal at the right wrist link and robot column while the hand-stop Boolean stayed false. The frozen `formal-shared-openarm-retreat-tv2_djoi` batch clears the carry correction, validates withdrawal from measured joints, and lifts farther out before rejoining the wrist-turn path. The latest revision passed 740 offline tests. [Pilot measurements and logs](results/shelf_restock/20261210-isaac-chest-tracking/README.md#開指推袋底工程試跑)

All 15 trials in the frozen Isaac cohort were scored on the shared workstation system. All five in-path visits paused and resumed without contact, and all five out-of-path visits continued without a hand stop. Among the five no-hand trials, two pouches stayed upright on the shelf, one met the inward seating criterion, and none met the combined placement, seating, and hand-stop criteria. All 157 frozen file hashes and the pinned hardware controller YAML matched. Physical hardware stayed idle for this validation. [Formal results and recordings](results/shelf_restock/20261210-isaac-shared-grasp-validation/README.md)

The offline transfer replay retained all 22 taught transfer waypoints. Peak clearance between the bottom of the pouch and the shelf dropped from 165.19 mm to 59.00 mm, and 5,835 sampled states passed from transfer to return to rest. An earlier hardware run lifted the pouch and stopped during transfer. An earlier read-only hardware check matched the installed controller YAML to Isaac. At that check, domain 4 had no joint-state or camera publishers, and no hardware commands were sent. The current release still requires on-site acceptance for complete pick and place, resumption after a pause, and stopping distance. [Replay conditions and evidence](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)

### Hardware test data flow

```mermaid
flowchart LR
    subgraph NUC["NUC / openarm-dev container / ROS 2 Humble domain 4"]
        Cameras["Chest and left-wrist cameras / domain 4"]
        Echo["Stock ROS 2 camera echo"]
        Driver["Manually started V10 controllers"]
        Cameras -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| Echo
    end
    subgraph THOR["Jetson Thor / isolated GPU container / SSH"]
        Temporal["temporal_pair.py --worker / Temporal MASt3R and voxel memory"]
        Rays["RGBHandRays / mask and bounded depth correction"]
        Voxel["Stage E / 3D hand classifier without box completion"]
        Temporal -->|"Stage C metric depth and confidence"| Rays
        Temporal -->|"3D decoder features"| Voxel
        Rays -->|"Hand rays and original MediaPipe regions"| Voxel
        Packet["scene_hand result"]
        Temporal -->|"Point maps, surfaces and class-2 cells"| Packet
        Voxel -->|"Positive cells, metric boxes and unresolved regions"| Packet
    end
    subgraph Station["Workstation host / ROS 2 Humble"]
        Test["grasp_test.py / adaptive trajectory and hand guard"]
        Hands["HandWatch / full-frame landmarks and background checks"]
        Planner["Private MoveIt containers / loopback domains 189 and 191"]
        Test -->|"request.json for planning / JSON over stdin for live checks"| Planner
        Planner -->|"Adaptive trajectory and validation results over stdout"| Test
        View["Wrist viewpoint search / pouch, shelf, and corridor visibility"]
        Return["Return precheck and post-withdrawal check / RRTConnectFine"]
        Test -->|"After lift"| View
        View -->|"Visibility-ranked left motion"| Planner
        ObjectTrack -->|"Recent tracked pose when available"| Return
        Test -->|"Placement precheck / planned withdrawal and predicted placed pouch"| Return
        Test -->|"Measured joints after withdrawal and registered release pose"| Return
        Return -->|"check_return / initial return paths for both unloaded arms"| Planner
        Return -->|"finish_seam / measured start and oriented pouch obstacle"| Planner
        Return -->|"connect / return_replan=true / RRTConnectFine from measured joints to original rest goal"| Planner
        Planner -->|"Checked right and left return paths"| Return
        Return -->|"return_wrist then natural_rest / original left return waypoints"| Test
        Wrist["Wrist registration / carton, deck holes, deck edge, mount bounds"]
        Boxes["WorkcellBoxes / projected pouch and hand boxes"]
        HeldPrint["Chest RGB + jaw FK / jaw-plane correction"]
        Release["Release gate / support geometry, bottom boxes, and hand clearance"]
        Pair["grasp_cloud.py / TemporalPair client and scene assembly"]
        Validate["validate_scene / six box faces supported by positive cells"]
        ObjectTrack["Pouch track / RGB, exposure FK, Thor points, and SKU size"]
        Stereo["Default viewer without hand checkpoint / local stereo landmarks"]
        Display["cod_grasp_rviz / RViz publisher"]
        RViz["RViz"]
        Display -->|"Current chest and wrist RGB"| Hands
        Display -->|"Current chest RGB"| HeldPrint
        HeldPrint -->|"Measured jaw-plane offset if supported"| Test
        Test -->|"/cod_grasp/held_pouch · grip and release seed"| ObjectTrack
        Pair -->|"Exposure FK, print, Thor points and available class-2 cells"| ObjectTrack
        ObjectTrack -->|"Fresh tracked_pouch and separate pouch_display state"| Hands
        ObjectTrack -->|"/cod_grasp/tracked_pouch · MarkerArray"| RViz
        Test -->|"Current joint pose and checked placement"| Release
        Release -->|"Verified seat pose and scene epoch"| Test
        Test -->|"release_on_shelf / measured arm pose and finger opening"| Planner
        Test -->|"natural_rest / validate the full left Profile with the measured right arm held"| Planner
        Display -->|"Monotonic RGB and current model geometry"| Boxes
        Boxes -->|"Projected shelf, held pouch and hand boxes"| Display
        Hands -->|"Wrist exposure and encoder pose"| Wrist
        Wrist -->|"Registered wrist camera pose"| Hands
        Display -->|"/cod_grasp/input/{camera1,fixed_left}"| Pair
        Display -->|"/cod_grasp/input/{camera1,fixed_left}"| Test
        Test -->|"/cod_grasp/hand_stop · std_msgs/msg/Bool"| Display
        Test -->|"hand-stop.jsonl and JPG ROIs / matching exposure and landmarks"| Log["Run record"]
        Test -->|"app.log / return requests, accepted waypoints and rejected profiles"| Log
        Hands -->|"/cod_grasp/detections · RGB landmarks, wrist pose, hand_voxels or hand_veto"| Test
        Hands -->|"Matched regions and stamps / prioritize a new hand during acquisition"| Pair
        Pair -->|"Original exposure stamps, boxes_m and unresolved regions"| Hands
        Hands -->|"Current landmarks and unique wrist registration"| Stereo
        Stereo -->|"Fresh stereo hand markers"| Display
        Hands -->|"Latest wrist RGB timestamp"| Display
        Display -->|"/cod_grasp/status · transient-local MarkerArray · sphere and text badge"| RViz
        Display -->|"/cod_grasp/tf and /cod_grasp/tf_static"| RViz
        Display -->|"/cod_grasp/rgb/{camera1,fixed_left} · projected boxes"| RViz
        Display -->|"/cod_grasp/cloud, /cod_grasp/fixture_cloud, /cod_grasp/pouch_cloud"| RViz
        Display -->|"/cod_grasp/recognition · shelf pouch and hand markers"| RViz
    end
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Pair
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Hands
    Echo -->|"Read-only RGB stream / SSH stdout"| Display
    Driver -->|"/joint_states / DDS"| Test
    Driver -->|"/joint_states / DDS"| Display
    Display -->|"Exposure-matched joint states"| Pair
    Pair -->|"Chest+wrist with FK, or consecutive fixed-chest JPEGs / SSH"| Temporal
    Temporal -->|"Default RGB scene or consecutive chest point map / SSH"| Pair
    Pair -->|"regions / request ID and both RGB stamps over SSH"| Rays
    Packet -->|"One result for both exposures over SSH"| Validate
    Validate -->|"Verified scene and hand evidence"| Pair
    Pair -->|"Paired scene / two distinct empty results to clear a hand box"| Display
    Test -->|"/{left,right}_joint_trajectory_controller/joint_trajectory / DDS"| Driver
    Test -->|"/right_gripper_controller/commands / DDS"| Driver
```

The test reads `/joint_states` and sends short trajectory segments to `/{left,right}_joint_trajectory_controller/joint_trajectory` and finger commands to `/right_gripper_controller/commands`. Control defaults to ROS domain 4 and can be set with `OPENARM_CONTROL_DOMAIN`. The cameras stay on domain 4 and use `/camera/{camera1,fixed_left}/color/image_raw/compressed` and `/camera/{camera1,fixed_left}/color/camera_info`, where `fixed_left` is the wrist camera.

Both device backends report measured finger position and publish zero for finger velocity and effort in `/joint_states`. The workstation uses the same `PositionGrip` check against measured finger opening. Isaac keeps the measured PhysX shaft effort in its local physics audit. [Pinned V10 driver and interface details](hardware/retail_grasp/sim3d/README.md#固定工位共用取放測試)

The [store profile](hardware/retail_grasp/sim3d/X9.md#data-flow) uses `scene_hand`. Before the first 3D box, the workstation prioritizes a recent unprocessed RGB pair with a hand detection. It sends Thor the original chest and wrist images and matches the MediaPipe regions by request ID and both timestamps. Thor preserves the original MediaPipe regions and limits depth corrections to ±30 mm on reliable metric rays. The workstation checks all six faces of each box against positive hand cells from the same result. RViz displays those cells in orange and labels the box `Hand-E-3D`.

After a 3D hand box appears, the viewer requires two later paired results with distinct timestamps and no 3D box before displaying an empty scene. A newer valid RGB detection can still suppress the second empty scene. Skipping a scene preserves the original cloud and marker timestamps. The marker expires 1.8 s after exposure or clears on a chest-only fallback. The guard processes RGB observations independently.

The workstation guard reads `/cod_grasp/detections`. Missing or invalid camera evidence and a detected hand awaiting localization both block motion. Fresh, associated 3D boxes are checked against the measured pose and remaining arm, gripper and payload sweep. Beyond 450 ms a matching box can only veto motion, up to one second from exposure. After a hand hold, the workstation checks standstill, sustained clearance and the remaining route with MoveIt. The guard consumes live data from the viewer node and never reads the rendered screen.

The [pouch tracker](hardware/retail_grasp/grasp_tracks.py) keeps one identity through pickup and release. It uses the package print, Thor surface points and right-gripper forward kinematics (FK). Class-2 cells can refine the displayed extent. HandWatch publishes a recent print-confirmed pose as `tracked_pouch` and a separate `pouch_display` state. A retained display pose cannot refresh a measurement.

During `release_on_shelf`, the motion controller clears the press correction, holds the verified measured arm pose, and changes only the finger command. A pose outside tolerance or an expired scene confirmation requires another placement check. The placement precheck and `finish_seam` use `RRTConnectFine` for both unloaded returns with the pouch in the collision scene. For the left `natural_rest` stage, the workstation uses current feedback from both arms and validates the full command profile through the planned waypoints with the right arm held. It sends only left-arm commands and clears per-waypoint trim for this stage. A rejected left profile triggers a replan after the held pose settles. A resumed return also uses the fine planner. The v4 revision passed 272 regression tests and all three Isaac qualification trials. [Release and return checks](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) · [Recorded replay results](research/field_reliability/ISAAC_HAND_TRIALS.md#moveit-放袋與回程修正)

The Isaac store launcher builds and caches the [Humble RViz view plugin](hardware/retail_grasp/shoulder_view/build.sh). The Isaac recording camera and the RViz 3D view share a [pose and lens ratio](hardware/retail_grasp/shoulder.py). RViz renders its ROS point cloud, robot and markers independently. The shoulder image goes only to the recording. The original [Orbit view](hardware/retail_grasp/grasp-test.rviz) remains available.

The Isaac viewer retains the last nonempty Thor scene from `/cod_grasp/cloud` with its exposure timestamp. An amber **STALE THOR** notice shows its age. **NO THOR SCENE** appears if inference is unavailable before the first scene. Dynamic layers use their normal expiry rules, and the hand guard uses current E/F evidence.

The shoulder view shows the hand guard’s state from `/cod_grasp/hand_stop` and the Isaac motion state from `/cod_grasp/experiment`. Amber labels identify tracking holds, dual-RGB holds, planning, and route rechecks. Green **CLEAR** describes the hand guard. The five-pane replay uses controller targets and joint feedback to show measured movement and to distinguish braking from standstill after a hand stop. [Motion signals and video evidence](research/field_reliability/ISAAC_HAND_TRIALS.md#影片狀態與運動證據)

In the [recorded store trial](hardware/retail_grasp/sim3d/X9.md#recorded-store-trial), the workstation requested a hold 116.3 ms after the first positive RGB exposure. The first 3D marker arrived after 597.1 ms. Its center error was 104.13 mm, compared with a 41.45 mm median across 27 boxes. The outline stayed visible in 124 of 124 audited RViz frames. The pouch settled at 20.77° from vertical and both arms returned to rest.

The hardware option uses the surveyed physical fixture and live domain 4 interfaces. The December 11 passive check found both CAN buses in `ERROR-PASSIVE`. The NUC did not expose `/joint_states` or the controller manager service during the check. Physical pick, stopping distance, restart and placement still need attended validation.

### Offline regression

Run from the repository root with the lab image `laiting-openarm-retail-offline:humble`. The container mounts the checkout read-only, has no network, and uses the OpenArm URDF from `/opt/right-curl`.

```bash
docker run --rm --network none \
  --mount "type=bind,src=$PWD,dst=/w,readonly" \
  -w /w/hardware/retail_grasp --entrypoint /bin/bash \
  laiting-openarm-retail-offline:humble -c '
    source /opt/ros/humble/setup.bash
    export AMENT_PREFIX_PATH=/opt/right-curl:$AMENT_PREFIX_PATH
    export PYTHONPATH=/w/.agents/skills/openarm-can-diagnostics/scripts:$PYTHONPATH
    export PYTHONDONTWRITEBYTECODE=1
    python3 -m pytest -p no:cacheprovider -q test_*.py single/test_*.py
  '
```

On December 10, **513 tests passed** in this isolated Humble setup. Adding the pinned Isaac study at `ca52181` and running `sim3d/test_*.py` brought the total to **723 passing tests**. The three-pouch Isaac run also requires the site assets. [Pinned study, dependencies, and rerun instructions](hardware/retail_grasp/sim3d/README.md#重跑)

## Research architecture

[![OpenArm motion architecture showing taught motion, IK, Temporal MASt3R, MoveIt, and the Isaac and hardware execution backends](results/motion_architecture/openarm-unified-motion.png)](results/motion_architecture/openarm-unified-motion.svg)

This historical diagram summarizes the broader research pipeline. Taught motion and IK provide candidate trajectories, Temporal MASt3R updates the scene, and MoveIt checks the remaining route from measured joints. The panels illustrate individual modules with examples from different runs. It does not replace the user-supplied A–F runtime reference below. End-to-end hardware validation remains pending.

[Editable draw.io source](results/motion_architecture/openarm-unified-motion.drawio) · [Figure notes and provenance](results/motion_architecture/README.md) · [Detailed model diagrams](results/motion_architecture/details/README.md) · [Bilingual captions and parameters](results/motion_architecture/details/captions.md)

| Research area | Where to start |
|---|---|
| Research index and next acceptance checks | [Experiments, data, and rerun instructions](research/README.md) · [Handoff](HANDOFF.md) |
| Stocking simulation and obstacle perception | [Isaac shelf simulation](hardware/retail_grasp/sim3d/README.md) · [Object fusion and stereo experiments](research/object_scene_fusion/README.md) · [RGB-only stocking research plan](research/rgb_only_restock/README.md) |
| Demonstrations, weights, and camera setup | [Dual RGB-D demonstrations](hardware/hand_guided/README.md) · [Three-pouch model and deformable-pouch scene](results/three_bag_imitation/README.md) · [Camera extrinsics study](research/camera_extrinsics/README.md) |
| Literature | [PDF versions, checksums, and BibTeX](參考資料/README.md) |

### Temporal MASt3R perception

The research pipeline combines chest and wrist RGB images with voxel memory to estimate 3D hand and pouch boxes in the robot base frame. For the current test setup, see the [hardware test data flow](#hardware-test-data-flow).

[![User-supplied A–F Temporal MASt3R runtime reference: dual-view geometry, voxel memory, hand and pouch evidence, and remaining-route swept-volume check](results/motion_architecture/details/temporal-mast3r-runtime-reference.png)](results/motion_architecture/details/temporal-mast3r-runtime-reference.png?raw=true)

This unchanged user-supplied image is the controlling reference for this runtime task, including the demo-matching RViz requirement. Stage F takes the 3D hand box from E and the MoveIt remaining arm/gripper/pouch sweep into a swept-volume check. The [provenance and image hash](results/motion_architecture/details/temporal-mast3r-runtime-reference.json) retain the original instruction. The [earlier perception illustration](results/motion_architecture/details/temporal-mast3r-perception.png) remains a historical artifact.

The original PNG is preserved unchanged and contains no editable draw.io payload. The [historical editable Temporal model diagram](results/motion_architecture/details/temporal-pointcloud-detail.drawio) is a different artifact, not an editable copy of this runtime reference. This revision does not redraw the user’s image.

## Build and earlier experiments

| Resource | Where to start |
|---|---|
| ROS 2 packages and Docker setup | [Docker, Compose, and sim-to-real](docs/DOCKER.md) · [System interfaces](docs/ARCHITECTURE.md) · [Code map](docs/CODE_MAP.md) |
| November 26, 2026 chest-camera hand intrusion experiment | [Isaac rerun guide](hardware/isaac_curl/README.md) · [Videos and measurements](results/isaac_chest_curl_2026-11-26/README.md) · [Hardware curl guide](hardware/right_curl/README.md) |
| Earlier Gazebo, Isaac LAN, Koch, and Tidybot work | [Historical host workflows](docs/history/2026-10-15-host-workflows.md) · [Previous deliverables](docs/DELIVERABLES.md) |

<details>
<summary>Docker Compose and sim-to-real architecture</summary>

![OpenArm Docker Compose, ROS 2 control, and sim-to-real interfaces](docs/architecture.svg)

</details>

<details>
<summary>November 26 chest-camera ROS 2 workflow</summary>

![English ROS 2 flow for the chest-camera curl experiment, with separate hardware and Isaac simulation deployments](docs/figures/2026-11-26-chest-curl-ros2.png)

[Original deployment diagram](docs/figures/chest-curl-architecture.svg)

</details>

## Git and contribution workflow

`main` is the integration branch. Keep revisions for the same task in its PR. After merging, verify remote `main`, the source SHA, and the recovery point before deleting the source branch. [Git workflow and historical branches](docs/BRANCHES_AND_PROGRESS.md) · [GitHub branches](https://github.com/Laiting20021202/social-safety-decision/branches) · [GitHub commit graph](https://github.com/Laiting20021202/social-safety-decision/network)

`research_scout` checks research methods and baselines. `project_steward` reviews documentation, data flow, and verification evidence before delivery. Run `python3 scripts/install_research_skills.py --install` to install the pinned research and Isaac Sim skills. Before committing, run `python3 scripts/check_delivery.py --staged`. [Agent configuration](.codex/agents/) · [Skill versions](.agents/skills/skill-sources.lock.json)
