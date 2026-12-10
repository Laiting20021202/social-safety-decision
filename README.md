# Social Safety Decision

OpenArm ROS 2 workspace for the thesis **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation**. Hardware testing uses ROS 2 Humble and MoveIt. The simulation environment uses Isaac Sim 4.5.0.

## Current test system

The December 9, 2026 release adds `grasp-test` for single-pouch pick and place at the fixed workcell. The workstation checks the taught route from measured joint positions. The left arm raises the wrist camera into an observation pose. The right arm then picks up the pouch, transfers it to the shelf, releases it, and withdraws. Both arms return to rest.

| Task | Where to start |
|---|---|
| Preview the route without sending motion commands | Run `./hardware/retail_grasp/openarm-cod-test grasp-test --preview` from the workstation with live cameras, joint feedback, and the taught reference data. [Test handbook](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Prepare an attended hardware test | [Startup and support requirements](hardware/retail_grasp/NOTES.md) · [Test procedure and ROS 2 interfaces](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| Review the December 9 evidence | [Existing controller connection](results/shelf_restock/20261209-manual-domain/README.md) · [Startup checks](results/shelf_restock/20261209-manual-start/README.md) · [Thor measurements](results/shelf_restock/20261209-manual-thor/README.md) · [Request validation and RViz screenshot](results/shelf_restock/20261209-request-box/README.md) |
| Find other test modes | [`shelf-auto` and `shelf-stop`](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [`single-pouch` viewpoint and route preview](hardware/retail_grasp/single/README.md) |

### Single-pouch test workflow

```mermaid
%%{init: {'flowchart': {'rankSpacing': 28, 'nodeSpacing': 34}}}%%
flowchart TD
    Start["Read joint feedback and check the taught route"] --> Mode{"Test mode"}
    Mode -->|Preview| Preview["Report preflight and observation checks"]
    Mode -->|Attended run| Check{"Can the next segment proceed?"}
    Check -->|Clear| Segment["Send the next checked segment"]
    Check -->|Hand interferes or vision is unavailable| Pause["Withhold further trajectory segments"]
    Pause --> Clear{"Standstill and fresh clearance confirmed?"}
    Clear -->|Waiting| Pause
    Clear -->|Confirmed| Recheck["Recheck the remaining route from measured joints"]
    Recheck -->|Route passes| Check
    Recheck -->|Route rejected| End["End the test"]
    Segment --> Done{"Taught route complete?"}
    Done -->|Continue| Check
    Done -->|Complete| Rest["Both arms at rest"]
```

The attended route includes any required startup correction, left-arm observation, pickup, transfer, placement, and return to rest. Each stage uses the hand guard.

The offline transfer replay retained all 22 taught transfer waypoints. Peak clearance between the bottom of the pouch and the shelf dropped from 165.19 mm to 59.00 mm, and 5,835 sampled states passed from transfer to return to rest. An earlier hardware run lifted the pouch and stopped during transfer. The current release still requires on-site acceptance for complete pick and place, resumption after a pause, and stopping distance. [Replay conditions and evidence](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)

### Hardware test architecture

```mermaid
flowchart TB
    NUC["OpenArm NUC · openarm-dev<br/>Chest and left-wrist cameras, V10 controllers"]
    subgraph WS["Workstation"]
        Vision["HandWatch and cod_grasp_rviz"]
        Test["grasp_test.py and private MoveIt"]
        RViz["RViz"]
        Vision -->|"Hand detections"| Test
        Test -->|"Hand-stop status and held pouch"| RViz
        Vision -->|"Scene clouds and recognition markers"| RViz
    end
    Thor["Jetson Thor · GPU<br/>Dual-view Temporal MASt3R"]
    NUC -->|"RGB via SSH · CameraInfo via DDS"| Vision
    NUC <-->|"Joint feedback and checked commands · DDS"| Test
    Vision <-->|"Paired RGB and reconstructed surfaces · SSH"| Thor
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
<summary>November 26 chest-camera ROS 2 workflow</summary>

![English ROS 2 flow for the chest-camera curl experiment, with separate hardware and Isaac simulation deployments](docs/figures/2026-11-26-chest-curl-ros2.png)

</details>

## Git and contribution workflow

`main` is the integration branch. Keep revisions for the same task in its PR. After merging, verify remote `main`, the source SHA, and the recovery point before deleting the source branch. [Git workflow and historical branches](docs/BRANCHES_AND_PROGRESS.md) · [GitHub branches](https://github.com/Laiting20021202/social-safety-decision/branches) · [GitHub commit graph](https://github.com/Laiting20021202/social-safety-decision/network)

`research_scout` checks research methods and baselines. `project_steward` reviews documentation, data flow, and verification evidence before delivery. Run `python3 scripts/install_research_skills.py --install` to install the pinned research and Isaac Sim skills. Before committing, run `python3 scripts/check_delivery.py --staged`. [Agent configuration](.codex/agents/) · [Skill versions](.agents/skills/skill-sources.lock.json)
