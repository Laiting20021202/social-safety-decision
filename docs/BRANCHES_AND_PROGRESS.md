# 版本控制與歷史分支

`main` 是整合主線。每項可獨立驗收的變更使用一個短期工作分支與一個 PR。修正同一問題、補測試或回應審查時，繼續推送到原 PR。開始前先查目前的工作樹、遠端分支及開啟中的 PR。

```mermaid
flowchart LR
    Baseline["Current main"] --> Scope["Find the matching task PR"]
    Scope --> Work["Reuse or create one task branch"]
    Work --> Update["Update code and README"]
    Update --> Verify["Run tests and review the diff"]
    Verify --> PR["Review the current PR head"]
    PR -->|"Changes requested"| Work
    PR -->|"Checks and review satisfied"| Merge["Squash merge to main"]
    Merge --> Confirm["Verify the merge commit on main"]
    Confirm --> Clean["Remove the verified task branch"]
```

- **開發。** 分支以模組與目的命名，例如 `fix/retail-grasp-feedback`、`docs/camera-contract`。功能、修正、文件與維護可使用對應類型前綴。提交標題寫出子系統和行為，例如 `retail_grasp: reject stale joint feedback`。
- **文件隨提交更新。** 每個改動程式、設定或其他檔案的提交，都要在同一提交實質更新根目錄 `README.md`，寫明變更行為、使用入口或驗證結果。模組指令有變時同步修訂模組文件。部署、主題或跨主機資料流有變時，同步修訂英文流程圖。提交前用 `python3 scripts/check_delivery.py --staged` 檢查暫存內容。CI 檢查 PR 的整體差異，並逐一檢查規則生效後的非合併提交。
- **主線保護。** `main` 的保護規格適用所有協作者，包括管理員。每次更新都須經過 PR，合併前必須通過 `documentation-and-recovery`。必要核准數設為 0，單人維護可在檢查通過且其餘合併條件滿足時完成合併。檢查由 [Research delivery 工作流程](../.github/workflows/research-delivery.yml)提供，是否已啟用強制執行以 GitHub 的 `main` 分支保護設定為準。
- **驗證。** PR 記錄測試過的提交、重現方式、觀察結果及復原方法。分開標明離線測試、模擬、實機量測與待驗項目。補提交後重新確認最新 head、必要檢查、必要審查、可合併狀態及目標 `main`。工作中的程式或未驗收的開發版留在原草稿 PR。
- **合併與清理。** 用已驗證的 head SHA 正常 squash merge。在 GitHub 核對該 PR 已合併、merge commit 已進入遠端 `main`、工作分支仍指向該 PR 最後的 head，才清理該任務分支。若 head 移動，先查新增的提交。保有未提交資料或其他工作的本機 worktree 繼續保留。共用主線透過 revert 復原。
- **交付版本。** 在驗收紀錄記下 `main` 的完整 commit SHA。重跑會受環境影響時，一併記錄容器 image digest、ROS 發行版，以及適用的機型、驅動或校正版本。正式發行的 tag 指向通過該版驗收的提交。
- **歷史基線。** `2d_version`、`3d_version` 和三條 `layer/*` 是研究比對用的歷史名稱。新增開發從目前整合線開始，已發佈實驗從證據所記錄的 commit 重現。版本與文件可從[歷史交付索引](DELIVERABLES.md)回查。

## 查目前的遠端 Git 圖

```bash
git fetch --prune origin
git log --graph --oneline --decorate=short --topo-order --remotes=origin
```

以 [GitHub 分支列表](https://github.com/Laiting20021202/social-safety-decision/branches) 和 [開啟中的 PR](https://github.com/Laiting20021202/social-safety-decision/pulls) 核對仍在進行的工作。[GitHub 提交圖](https://github.com/Laiting20021202/social-safety-decision/network) 可查看提交與分支關係。已清理的任務分支可從各自的合併 PR 回查，原始分支尖端的復原資料保存在工作站的 `~/.local/state/openarm-recovery/`。

## 2026-09-22 交接紀錄

以下保留 9 月交接時的驗收範圍、目錄與架構分層。目前工作入口見[根 README](../README.md)與[研究索引](../research/README.md)。

### Isaac Sim migration

The September handoff added the Isaac LAN viewer work and a
[step-by-step Isaac migration checklist](ISAAC_SIM_HANDOFF.md). The full
Isaac perception-to-avoidance loop was pending acceptance at handoff. The team used Gazebo as the earlier integration baseline and selected Isaac Sim for the migration.
The LAN viewer used RGB with unverified metric scale. Its experimental joint jog stayed disabled by default following the September 17 report of unexpected movement. On September 22 the root tests recorded 310 passes and one skip, and the simulation tests recorded 105 passes. See the [verification report](../results/repo_handoff_2026-09-22.md).

At handoff the team used a cumulative progression from perception, through avoidance control, to simulation validation. The sections below describe those historical branch contents.

### Layer 1 — Perception & Detection

Primary paths:

```text
realtime_safety/pipeline/       RGB-D, masks, tracking and 3D obstacles
realtime_safety/edgetam_tracker EdgeTAM point-cloud tracking
realtime_safety/ros2_bridge/    ROS 2 image/cloud/control adapters
realtime_safety/gui/            8080 Viser dashboard
config/ and configs/            ROS and application profiles
launch/                         perception launch descriptions
tests/                          deterministic perception/interface tests
```

Implemented:

- Generic ROS 2 RGB-D input; no RealSense-specific dependency.
- Current-frame metric depth back-projection and environment PointCloud2.
- Selectable legacy YOLO/MediaPipe and EdgeTAM hand pipelines.
- Robot self-filter, dynamic-obstacle cloud, temporal tracking and ROS cloud
  source mux.
- Live 8080 RGB, point cloud, OpenArm state and pipeline diagnostics.

Known limitations:

- The checked-in COCO YOLO weights do not contain a human-hand class;
  MediaPipe supplies hand semantics in the retained path.
- Model weights and third-party model repositories must be installed with the
  provided scripts.
- Simulated performance is not a hardware safety certification.

### Layer 2 — Dynamic Avoidance & Control

Added on `layer/dynamic-avoidance-control` under
`openarm_isaac_sim_test/ros2_ws/src/`:

```text
openarm_dynamic_avoidance/  obstacle motion, safety commands and replanning
openarm_safety_bridge/      perception/ground-truth isolation and safety FSM
openarm_sorting_task/       MoveIt pose goals and hold/evade/restore behavior
```

The interface is:

```text
environment/dynamic obstacle clouds + /joint_states + target
  -> dynamic safety and MoveIt planning
  -> trajectory_msgs/JointTrajectory / FollowJointTrajectory
  -> OpenArm controller
```

MoveIt/OMPL remains the planning baseline.  It is not labelled as a trained
MπNets or motion-policy-network model.

### Layer 3 — Simulation & Validation

`layer/simulation-validation` adds the complete, source-only
`openarm_isaac_sim_test/` tree.  Generated USD, ROS build products, result
directories and vendored repositories remain ignored.

Previous integrated runtime: Gazebo Classic + RViz + MoveIt + ROS 2 Humble.
The September development target was Isaac Sim. On September 22 both local
GUI services were inactive; no live demo is asserted by this document.
The Gazebo one-click launcher and dynamic-hand test remain regression tools.
The migration plan is in [the September Isaac handoff](ISAAC_SIM_HANDOFF.md). The September checkout used `openarm_isaac_sim_test/README.md` for runtime commands.
