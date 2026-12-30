# Social Safety Decision

OpenArm ROS 2 workspace for the thesis **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation**. Hardware testing uses ROS 2 Humble and MoveIt. The simulation environment uses Isaac Sim 4.5.0.

## Seven-step cod snack placement · offline soft-pouch replay

The [seven-stage plan](research/cod_seven/FIELD.md) keeps the bottle routine’s left-arm observation pose. The right gripper enters from the side and pinches the filled part of the unfolded pouch. Two stops hold it upright on the original shelf, facing the aisle. All four simulated pouches ended upright. Only seed 230, shown in the [Isaac Sim 4.5 replay](research/cod_seven/README.md), [passed every check](results/cod_seven/README.md). The other samples failed checks for bending, drift or release. The previous cod-pouch hardware launcher has been withdrawn. No motors ran.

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
zero bus errors. Physical left/right mapping, motor health and motion remain
unverified. Existing experiment launchers still target their previous host and
container; new-robot calibration has not been accepted.
[Archive scope, environment versions, comparison and hardware acceptance](hardware/openarm_dev/README.md).
[Enter `openarm-dev-lab` and start both arms on the new NUC](hardware/openarm_dev/README.md#open-the-container-and-start-both-arms).

## Current test system

The December 9, 2026 release adds `grasp-test` for single-pouch pick and place at the fixed workcell. The workstation checks the taught route from measured joint positions. The left arm raises the wrist camera into an observation pose. The right arm then picks up the pouch, transfers it to the shelf, releases it, and withdraws. Both arms return to rest.

| Task | Where to start |
|---|---|
| Preview the route without sending motion commands | Run `./hardware/retail_grasp/openarm-cod-test grasp-test --preview` from the workstation with live cameras, joint feedback, and the taught reference data. [Test handbook](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Prepare an attended hardware test | [Startup and support requirements](hardware/retail_grasp/NOTES.md) · [Test procedure and ROS 2 interfaces](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Review the December 9 evidence | [Existing controller connection](results/shelf_restock/20261209-manual-domain/README.md) · [Startup checks](results/shelf_restock/20261209-manual-start/README.md) · [Thor measurements](results/shelf_restock/20261209-manual-thor/README.md) · [Request validation and RViz screenshot](results/shelf_restock/20261209-request-box/README.md) |
| Find other test modes | [`shelf-auto` and `shelf-stop`](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [`single-pouch` viewpoint and route preview](hardware/retail_grasp/single/README.md) |

### Single-pouch test workflow

The attended route includes any required startup correction, left-arm observation, pickup, transfer, placement, and return to rest. The hand guard withholds further trajectory segments when the hand interferes with the route. After standstill and fresh clearance, the workstation checks the remaining route from measured joints before resuming.

The offline transfer replay retained all 22 taught transfer waypoints. Peak clearance between the bottom of the pouch and the shelf dropped from 165.19 mm to 59.00 mm, and 5,835 sampled states passed from transfer to return to rest. An earlier hardware run lifted the pouch and stopped during transfer. The current release still requires on-site acceptance for complete pick and place, resumption after a pause, and stopping distance. [Replay conditions and evidence](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)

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
        Temporal["Dual-view Temporal MASt3R / rgb / mast3r_joint_rgb.pt"]
    end
    subgraph Station["Workstation"]
        Test["grasp_test.py / taught motion and hand guard"]
        Hands["HandWatch / fast landmarks and exposed print check"]
        Planner["Private MoveIt / loopback domains 189 and 191"]
        Test -->|"Measured joints, held pouch, and carry trim"| Planner
        Planner -->|"Checked carry height, compensated rejoin, and placement"| Test
        Wrist["Wrist registration / carton, deck holes, deck edge, mount bounds"]
        SAM["SAM3 on chest and wrist RGB / display only"]
        Pair["grasp_cloud.py / exposure pairing and shelf print mask"]
        Stereo["Local stereo / current 21-point hand landmarks"]
        Display["cod_grasp_rviz / RViz publisher"]
        RViz["RViz"]
        Display -->|"Current chest and wrist RGB"| Hands
        Display -->|"Chest and wrist RGB"| SAM
        SAM -->|"Exposure-matched hand and bag overlays"| Display
        Hands -->|"Wrist exposure and encoder pose"| Wrist
        Wrist -->|"Registered wrist camera pose"| Hands
        Display -->|"/cod_grasp/input/{camera1,fixed_left}"| Pair
        Test -->|"/cod_grasp/hand_stop · std_msgs/msg/Bool"| Display
        Test -->|"hand-stop.jsonl and JPG ROIs / matching exposure and landmarks"| Log["Run record"]
        Hands -->|"/cod_grasp/detections · boxes, landmarks and wrist pose"| Test
        Hands -->|"Current landmarks and unique wrist registration"| Stereo
        Stereo -->|"Fresh stereo hand markers"| Display
        Display -->|"/cod_grasp/status · transient-local MarkerArray"| RViz
        Display -->|"/cod_grasp/tf and /cod_grasp/tf_static"| RViz
        Display -->|"/cod_grasp/rgb/{camera1,fixed_left} · SAM3 overlays"| RViz
        Display -->|"/cod_grasp/cloud, /cod_grasp/fixture_cloud, /cod_grasp/pouch_cloud"| RViz
        Display -->|"/cod_grasp/recognition · shelf pouch and stereo hands"| RViz
        Test -->|"/cod_grasp/held_pouch · right-tool FK and measured offset"| RViz
    end
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Pair
    Cameras -->|"/camera/{camera1,fixed_left}/color/camera_info"| Hands
    Echo -->|"Read-only RGB stream / SSH stdout"| Display
    Driver -->|"/joint_states / DDS"| Test
    Driver -->|"/joint_states / DDS"| Display
    Display -->|"Exposure-matched joint states"| Pair
    Pair -->|"JPEG pair, intrinsics, camera poses and joints / SSH"| Temporal
    Temporal -->|"Current surface and image-aligned points / SSH stdout"| Pair
    Pair -->|"Last scene and shelf pouch surface clipped to reference bounds"| Display
    Test -->|"/{left,right}_joint_trajectory_controller/joint_trajectory / DDS"| Driver
    Test -->|"/right_gripper_controller/commands / DDS"| Driver
```

The test reads `/joint_states` and sends short trajectory segments to `/{left,right}_joint_trajectory_controller/joint_trajectory` and finger commands to `/right_gripper_controller/commands`. Control defaults to ROS domain 4 and can be set with `OPENARM_CONTROL_DOMAIN`. The cameras stay on domain 4 and use `/camera/{camera1,fixed_left}/color/image_raw/compressed` and `/camera/{camera1,fixed_left}/color/camera_info`, where `fixed_left` is the wrist camera.

HandWatch publishes `/cod_grasp/detections` for the guard. The workstation displays `/cod_grasp/hand_stop`, `/cod_grasp/held_pouch`, and `/cod_grasp/recognition` alongside the Thor cloud layers in RViz. [Full data flow and exact topic names](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) · [System interfaces](docs/ARCHITECTURE.md#固定工位單包取放測試)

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
| Thesis and defense review | [Advisor review at the start of each project conversation](.agents/skills/openarm-advisor-review/SKILL.md) · [Slides and speaker notes](.agents/skills/openarm-advisor-review/references/slides.md) · [Thesis chapters](.agents/skills/openarm-advisor-review/references/thesis.md) · [Evidence and limits of the December 2026 trials](.agents/skills/openarm-advisor-review/references/evidence.md) |
| Temporal MASt3R memory under occlusion | [Replay the same shelf recordings with and without memory](research/temporal_ablation/README.md) · [Pouch coverage, hand localization and sensitivity checks](results/temporal_ablation/README.md) |
| Fixed and moving pouches in the same recordings | [Compare per-update MASt3R, OctoMap, grid-based BGK and Temporal MASt3R](research/temporal_ablation/map_comparison/README.md) · [Offline map results](results/temporal_map_comparison/README.md) · [Coverage of both pouches at the same update](results/temporal_map_comparison/joint_summary.csv) |
| Two hands behind an opaque panel | [Isaac visibility test and paired replay](research/temporal_ablation/hand_occlusion/README.md) · [Shelf evidence, missed hands and observed stops](results/temporal_hand_occlusion/README.md). Only memory ON controlled the simulated arm. |
| Stocking simulation and obstacle perception | [Isaac shelf simulation](hardware/retail_grasp/sim3d/README.md) · [Object fusion and stereo experiments](research/object_scene_fusion/README.md) · [RGB-only stocking research plan](research/rgb_only_restock/README.md) |
| Demonstrations, weights, and camera setup | [Dual RGB-D demonstrations](hardware/hand_guided/README.md) · [Three-pouch model and deformable-pouch scene](results/three_bag_imitation/README.md) · [Camera extrinsics study](research/camera_extrinsics/README.md) |
| Literature | [PDF versions, checksums, and BibTeX](參考資料/README.md) |

Keep the original slide theme and match section titles to the outline from **Introduction** onward. Use black Times New Roman at 20 pt or larger in new figures and write one spoken sentence per line.

### Dual-view perception and motion checks

**Defense slide (16:9)** · [Editable draw.io](results/motion_architecture/details/dual-view-defense.drawio) · [4K PNG](results/motion_architecture/details/dual-view-defense.png) · [PDF](results/motion_architecture/details/dual-view-defense.pdf)

The slide keeps A–C above D–F and uses larger labels. E groups localization into three blocks (2D hand detection and pouch matching, 2D–3D fusion and 3D voxel feature extraction), and F shows the hand and pouch bounding boxes in a single panel for tracking and motion checks.

On page 1 of the [four-page draw.io diagram](results/motion_architecture/details/dual-view-perception.drawio), A sends the same paired chest and left-wrist RGB images to B for cross-view feature extraction and to E for 2D hand detection and pouch print matching. E combines the recognition results with 3D points from C. F checks the 3D hand box against the remaining swept volume of the arm, gripper and carried pouch.

The diagram highlights two contributions. **Teal (1)** marks reconstruction with temporal voxel memory, including the memory update in D and the 3D encoder and decoder that use it in E. **Orange (2)** marks the steps that combine 2D detections with 3D geometry to estimate hand and pouch bounding boxes. The underlying 2D detectors and the motion check remain gray.

[![A–F data flow with temporal reconstruction in teal and 3D hand and pouch box estimation from 2D detections in orange](results/motion_architecture/details/dual-view-perception.png)](results/motion_architecture/details/dual-view-perception.png?raw=true)

Page 2 shows the five main functions and two separate hand entries. Page 3 lists the models and tools. Page 4, **Voxel network details**, collects the grid dimensions, channel counts and layer settings previously shown on page 1.

Panels A–F align in three columns on page 1, where all labels are at least 40 draw.io units. Editable text on all four pages uses Times New Roman. Make the font available to draw.io before exporting to prevent font substitution.

Simulation trials tested the **Swept-Volume Check** shown in F. In the December 13 hardware test, RGB hand detection triggered the stop. The RViz view in F shows the hand box in red and the pouch box in blue (full screenshot on page 3).

Use the [architecture review checklist](.agents/skills/system-architecture-review/SKILL.md) for every new or revised system diagram. [Hardware test data flow](#hardware-test-data-flow) · [Earlier diagram](results/motion_architecture/details/temporal-mast3r-perception.png)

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
