# Social Safety Decision

OpenArm ROS 2 workspace for the thesis **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation**. Hardware testing uses ROS 2 Humble and MoveIt. The simulation environment uses Isaac Sim 4.5.0.

## Current test system

`grasp-test` performs single-pouch pick and place at the fixed workcell. The workstation plans an adaptive trajectory from reference waypoints, camera observations, and measured joint positions. The left arm raises the wrist camera into an observation pose. The right arm picks up the pouch, adjusts placement while gripping it, releases it and withdraws. MoveIt checks the return of both arms with the released pouch treated as a collision obstacle.

| Task | Where to start |
|---|---|
| Preview the route without sending motion commands | Run `./hardware/retail_grasp/openarm-cod-test grasp-test --preview` from the workstation with live cameras, joint feedback, and the taught reference data. [Test handbook](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Run the same test against Isaac | `./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start` uses live PhysX feedback and two RTX cameras on localhost domain 198, with the same Thor and RViz setup as hardware. Use `--hand inside` or `--hand outside` to select a visitor path and `--feed-offset-mm` to shift the initial pouch. [Hardware and Isaac architecture](hardware/retail_grasp/sim3d/grasp-parity.svg) · [Simulation commands and trial conditions](hardware/retail_grasp/sim3d/README.md#固定工位共用取放測試) · [Parity skill](.agents/skills/openarm-sim-parity/SKILL.md) |
| Run the convenience-store demo | `./hardware/retail_grasp/voxel-grasp-test --isaac --start --hand inside` loads the store and calibrated hand model, then opens RViz from the left-shoulder viewpoint. [Setup, recording and views](hardware/retail_grasp/sim3d/X9.md) · [Shoulder run measurements](results/shelf_restock/retail-shoulder-20261211.json) |
| Prepare an attended hardware test | [Startup and support requirements](hardware/retail_grasp/NOTES.md) · [Test procedure and ROS 2 interfaces](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Review the frozen 15-trial Isaac validation | [Measured outcomes, per-trial recordings, and workstation parity](results/shelf_restock/20261210-isaac-shared-grasp-validation/README.md) |
| Review the Isaac chest-only mapping and placement pilots | [Point clouds, closed-grip press, and open-finger seating](results/shelf_restock/20261210-isaac-chest-tracking/README.md) |
| Review the December 10 pre-fix Isaac comparison | [Trial protocol, individual recordings, and measured outcomes](results/shelf_restock/20261210-isaac-trials/README.md) |
| Review the December 9 evidence | [Existing controller connection](results/shelf_restock/20261209-manual-domain/README.md) · [Startup checks](results/shelf_restock/20261209-manual-start/README.md) · [Thor measurements](results/shelf_restock/20261209-manual-thor/README.md) · [Request validation and RViz screenshot](results/shelf_restock/20261209-request-box/README.md) |
| Find other test modes | [`shelf-auto` and `shelf-stop`](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [`single-pouch` viewpoint and route preview](hardware/retail_grasp/single/README.md) |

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
    subgraph NUC["NUC / openarm-dev"]
        Cameras["Chest and left-wrist cameras / domain 4"]
        Echo["Stock ROS 2 camera echo"]
        Driver["Manually started V10 controllers"]
        Cameras -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| Echo
    end
    subgraph THOR["Jetson Thor / GPU"]
        Temporal["Thor RGB / TemporalPair or consecutive chest frames"]
        Voxel["Calibrated hand readout / voxel-grasp-test"]
        Temporal -->|"Metric surfaces and 3D decoder features"| Voxel
    end
    subgraph Station["Workstation"]
        Test["grasp_test.py / adaptive trajectory and hand guard"]
        Hands["HandWatch / full-frame landmarks and background checks"]
        Planner["Private MoveIt / loopback domains 189 and 191"]
        Test -->|"Measured joints, held pouch, and carry trim"| Planner
        Planner -->|"Checked carry, closed-grip press, withdrawal and both return paths"| Test
        View["Wrist viewpoint search / pouch, shelf, and corridor visibility"]
        Return["Return check / released pouch as a collision obstacle"]
        Test -->|"After lift"| View
        View -->|"Visibility-ranked left motion"| Planner
        ObjectTrack -->|"Recent tracked pose when available"| Return
        Test -->|"Measured joints after withdrawal and registered release pose"| Return
        Return -->|"finish_seam / oriented pouch and right-then-left return"| Planner
        Wrist["Wrist registration / carton, deck holes, deck edge, mount bounds"]
        Boxes["WorkcellBoxes / projected pouch and hand boxes"]
        HeldPrint["Chest RGB + jaw FK / jaw-plane correction"]
        Release["Release gate / support geometry, bottom boxes, and hand clearance"]
        Pair["grasp_cloud.py / stereo or chest RGB with shelf scale check"]
        ObjectTrack["Pouch track / RGB, exposure FK, Thor points, and SKU size"]
        Stereo["Default viewer without hand checkpoint / local stereo landmarks"]
        Display["cod_grasp_rviz / RViz publisher"]
        RViz["RViz"]
        Display -->|"Current chest and wrist RGB"| Hands
        Display -->|"Current chest RGB"| HeldPrint
        HeldPrint -->|"Measured jaw-plane offset if supported"| Test
        Test -->|"/cod_grasp/held_pouch · grip and release seed"| ObjectTrack
        Pair -->|"Exposure-matched RGB, FK, Thor points, and paired pouch probabilities"| ObjectTrack
        ObjectTrack -->|"Fresh tracked_pouch and separate pouch_display state"| Hands
        ObjectTrack -->|"/cod_grasp/tracked_pouch · MarkerArray"| RViz
        Test -->|"Current joint pose and checked placement"| Release
        Release -->|"Verified release criteria"| Test
        Display -->|"Monotonic RGB and current model geometry"| Boxes
        Boxes -->|"Projected shelf, held pouch and hand boxes"| Display
        Hands -->|"Wrist exposure and encoder pose"| Wrist
        Wrist -->|"Registered wrist camera pose"| Hands
        Display -->|"/cod_grasp/input/{camera1,fixed_left}"| Pair
        Test -->|"/cod_grasp/hand_stop · std_msgs/msg/Bool"| Display
        Test -->|"hand-stop.jsonl and JPG ROIs / matching exposure and landmarks"| Log["Run record"]
        Hands -->|"/cod_grasp/detections · RGB landmarks, wrist pose, hand_voxels or hand_veto"| Test
        Hands -->|"Matched hand regions and exposure timestamps"| Pair
        Pair -->|"Timestamped 3D hand estimates"| Hands
        Hands -->|"Current landmarks and unique wrist registration"| Stereo
        Stereo -->|"Fresh stereo hand markers"| Display
        Hands -->|"Latest wrist RGB timestamp"| Display
        Display -->|"/cod_grasp/status · transient-local MarkerArray · sphere and text badge"| RViz
        Display -->|"/cod_grasp/tf and /cod_grasp/tf_static"| RViz
        Display -->|"/cod_grasp/rgb/{camera1,fixed_left} · projected boxes"| RViz
        Display -->|"/cod_grasp/cloud, /cod_grasp/fixture_cloud, /cod_grasp/pouch_cloud"| RViz
        Display -->|"/cod_grasp/recognition · shelf pouch and hand markers"| RViz
        Test -->|"/cod_grasp/held_pouch · right-tool FK and measured offset"| RViz
    end
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Pair
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Hands
    Echo -->|"Read-only RGB stream / SSH stdout"| Display
    Driver -->|"/joint_states / DDS"| Test
    Driver -->|"/joint_states / DDS"| Display
    Display -->|"Exposure-matched joint states"| Pair
    Pair -->|"Chest+wrist with FK, or consecutive fixed-chest JPEGs / SSH"| Temporal
    Temporal -->|"Full scene points and voxel probabilities, or relative chest pointmap / SSH"| Pair
    Pair -->|"Same-pair regions and request ID / SSH"| Voxel
    Voxel -->|"Base-frame boxes and unresolved regions / SSH"| Pair
    Pair -->|"Last scene and shelf pouch surface clipped to reference bounds"| Display
    Test -->|"/{left,right}_joint_trajectory_controller/joint_trajectory / DDS"| Driver
    Test -->|"/right_gripper_controller/commands / DDS"| Driver
```

The test reads `/joint_states` and sends short trajectory segments to `/{left,right}_joint_trajectory_controller/joint_trajectory` and finger commands to `/right_gripper_controller/commands`. Control defaults to ROS domain 4 and can be set with `OPENARM_CONTROL_DOMAIN`. The cameras stay on domain 4 and use `/camera/{camera1,fixed_left}/color/image_raw/compressed` and `/camera/{camera1,fixed_left}/color/camera_info`, where `fixed_left` is the wrist camera.

Both device backends report measured finger position and publish zero for finger velocity and effort in `/joint_states`. The workstation uses the same `PositionGrip` check against measured finger opening. Isaac keeps the measured PhysX shaft effort in its local physics audit. [Pinned V10 driver and interface details](hardware/retail_grasp/sim3d/README.md#固定工位共用取放測試)

The green held-pouch marker follows the right gripper after confirmed closure. Its label changes from FK to RGB-corrected FK after successful print registration. [Observed behavior in Isaac and hardware replay](results/shelf_restock/20261210-isaac-parity/observations.json)

HandWatch publishes hand evidence, fresh `tracked_pouch` measurements, and separate `pouch_display` status in `/cod_grasp/detections`. RViz displays the last confirmed placed-pouch box during occlusion or a stream gap. The marker retains the original measurement time, and a confirmed held pouch follows right-gripper FK. Same-exposure pouch probabilities can support local display bounds during partial occlusion. Reacquisition uses the print, position, and current Thor point support. The recent print-confirmed measurement and the independent `/cod_grasp/hand_stop` signal continue to govern control.

The [store demo](hardware/retail_grasp/sim3d/X9.md) uses the same `grasp-test` application with a pinned hand model. When a hand appears, the workstation holds motion while localization is unresolved. It tests metric hand boxes against the measured pose and remaining swept volume of the robot and pouch. Delayed observations can only veto motion. After a hand hold, fresh empty observations must persist for 1.8 seconds at rest before the remaining route can be checked again. The RViz edge and RGB estimates serve only the display.

The Isaac store launcher builds and caches the [Humble RViz view plugin](hardware/retail_grasp/shoulder_view/build.sh). The Isaac recording camera and the RViz 3D view share a [pose and lens ratio](hardware/retail_grasp/shoulder.py). RViz renders its ROS point cloud, robot and markers independently. The shoulder image goes only to the recording. The original [Orbit view](hardware/retail_grasp/grasp-test.rviz), chest and wrist sensors and motion controller are unchanged.

The shoulder view shows a native RViz sphere and badge from `/cod_grasp/status`. The viewer combines the controller’s `/cod_grasp/hand_stop` signal with the freshness of the latest wrist RGB observation. Gray **WAIT**, green **CLEAR** and red **STOP** describe guard status. A camera interruption can also trigger a protective hold. Use the detection log to count hands and the joint feedback to establish standstill.

In the [December 11 shoulder recording](hardware/retail_grasp/sim3d/X9.md#shoulder-view-checks), the hand outline stayed visible for all 135 audited RViz frames. The maximum box center error was 347.98 mm. The pouch stayed supported after withdrawal and finished 33.55° from vertical.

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

The diagram summarizes the research pipeline. Taught motion and IK provide candidate trajectories, Temporal MASt3R updates the scene, and MoveIt checks the remaining route from measured joints. The panels illustrate individual modules with examples from different runs. End-to-end hardware validation of the Temporal route is pending.

[Editable draw.io source](results/motion_architecture/openarm-unified-motion.drawio) · [Figure notes and provenance](results/motion_architecture/README.md) · [Detailed model diagrams](results/motion_architecture/details/README.md) · [Bilingual captions and parameters](results/motion_architecture/details/captions.md)

| Research area | Where to start |
|---|---|
| Research index and next acceptance checks | [Experiments, data, and rerun instructions](research/README.md) · [Handoff](HANDOFF.md) |
| Stocking simulation and obstacle perception | [Isaac shelf simulation](hardware/retail_grasp/sim3d/README.md) · [Object fusion and stereo experiments](research/object_scene_fusion/README.md) · [RGB-only stocking research plan](research/rgb_only_restock/README.md) |
| Demonstrations, weights, and camera setup | [Dual RGB-D demonstrations](hardware/hand_guided/README.md) · [Three-pouch model and deformable-pouch scene](results/three_bag_imitation/README.md) · [Camera extrinsics study](research/camera_extrinsics/README.md) |
| Literature | [PDF versions, checksums, and BibTeX](參考資料/README.md) |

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
