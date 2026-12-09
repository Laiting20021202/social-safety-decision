# 系統架構

Isaac Sim、相機驅動與 OpenArm 驅動提供 ROS 2 I/O。控制容器依相同的關節名稱、座標框架、時間戳與動作介面執行風險評估及規劃。切換後端時，場景、感測器與關節驅動換成實體來源。

![OpenArm Docker、ROS 2 節點與 Sim-to-Real 介面](architecture.svg)

## 示教與 Temporal 場景更新的共用運動流程

[OpenArm 運動架構圖](../results/motion_architecture/README.md)將動作參考、胸鏡場景更新與 MoveIt 規劃畫成共用邏輯，最後分為 Isaac／PhysX 關節位置目標與原生 JointTrajectoryController 短段軌跡。t0 使用一次 RGB-D 定尺度，後續以 RGB 更新場景；路線受阻時須從當前量測關節重新規劃並驗碰。

這份圖稿依開發中研究版本整理，並非下方 ROS 2 套件介面已全部部署的宣告。圖片來自不同時間的紀錄，原生 Temporal 端到端實機驗收仍待完成；固定提交來源、圖稿重生方式與驗證範圍見[研究說明](../research/motion_architecture/README.md)。

[模組詳細架構](../results/motion_architecture/details/README.md)進一步分解兩部分：[RBF、IK 與 MoveIt](../research/motion_architecture/details/motion.md)區分示教擬合、數值求解與碰撞規劃；[Temporal 模型](../research/motion_architecture/details/temporal.md)區分預訓練 pointmap 幾何、適配特徵、因果體素記憶與三尺度 3D CNN。記憶不回饋至 MASt3R Transformer，體素類別須與幾何支持共同形成碰撞盒。訓練參數、資料分割與來源快照見[詳細文件索引](../research/motion_architecture/details/README.md)。

## ROS 2 套件分工

| 套件 | 職責 |
|---|---|
| `realtime_3d_safety_decision` | 感測、點雲跟蹤、EdgeTAM 節點及 `TrackedObstacleArray` 訊息。 |
| `openarm_perception_adapter` | 將同幀 RGB-D 與遮罩轉成公尺制點雲，或轉發外部量測點雲。 |
| `openarm_safety_bridge` | 依量測時刻轉換 TF，算機器人間距、發布安全狀態及規劃場景障礙物。 |
| `openarm_dynamic_avoidance` | 依安全結果暫停或調整軌跡，必要時請求重新規劃。 |
| `openarm_sorting_task` | `pose_goal` 管理上層目標、MoveIt 規劃和 trajectory action。保留舊的顏色分揀節點。 |
| `openarm_control_bringup` | 選擇 Isaac 或硬體後端、時間基準、感知來源與任務節點。 |
| `openarm_sim` | 場景、影像與深度相機設定、模型、手部路徑及模擬工具。 |
| `openarm_isaac_bridge` | 用 ROS 2 發布 Isaac 感測與關節回饋，把 action 目標送入 PhysX articulation。 |
| `openarm_sim_bringup` | Isaac 專用 MoveIt 模型及規劃場景、既有 Isaac 和 Gazebo launch 與 Gazebo 轉接。 |
| `hand_obstacle_controller` | 舊場景的假手命令、服務及鍵盤。 |
| `openarm_sim_evaluator` | 記錄模擬真值、感知／控制事件與評估結果。 |

## Sim-to-Real 介面

| 訊號 | ROS 2 合約 |
|---|---|
| RGB、CameraInfo、對齊深度 | `/rgbd/color/image_raw`、`/rgbd/color/camera_info`、`/rgbd/aligned_depth_to_color/image_raw`。深度為 `32FC1` 公尺，與 RGB 對時並共用光學座標。點雲模式可直接接 RGB 重建的輸出。 |
| 障礙 | `/perception/obstacles`，型別為 `sensor_msgs/msg/PointCloud2`。保留量測時間、已校正的 `frame_id` 和以公尺為單位的 xyz。即使只有空雲，也須來自有效的觀測。 |
| 關節回饋 | `/joint_states`，型別為 `sensor_msgs/msg/JointState`。關節名稱與驅動、URDF、MoveIt、任務設定一致。 |
| 目標 | `/openarm/target_pose`，型別為 `geometry_msgs/msg/PoseStamped`，配合 `/openarm/task/command`。目前共用入口的 `move_target` 對應左臂。 |
| 手臂與夾爪 | 每臂 `FollowJointTrajectory` 與 `GripperCommand` action 之名稱見 [openarm.yaml](../src/openarm_sim/config/openarm.yaml)。 |
| 時間 | Isaac 使用 `/clock`，硬體使用實機時間。影像、點雲、TF 與關節皆使用同一時間基準。 |

共用控制以已量測的感知資料為障礙來源，啟動先等待有效觀測，拒絕過期與重複時間戳的障礙輸入。模擬真值走 `/sim/ground_truth/*` 到評估工具。

## Isaac 場景模組

`src/openarm_sim/config/scene.yaml` 描述環境與物件，`camera.yaml` 描述相機，`openarm.yaml` 描述機器人與控制介面，`hand_scenarios.yaml` 描述入侵位置與時序。場景由 `isaac_scene.py` 組裝，`hand_runtime.py` 以與 Isaac 無關的方式處理腳本及手動命令，`openarm_isaac_bridge` 專責感測與控制 I/O。硬體接入步驟見 [Docker 與 Sim-to-Real](DOCKER.md)。

## 實機雙機視覺放置

兩台 D415 由 NUC 的常駐容器提供 RGB-D。`visual` 在工作站使用白盒標記校正，NUC 以 domain 4 的袋面與指尖觀測修正示教動作。`auto-visual` 在底座固定後，以示教架面紋理與兩機實測深度建立貨架座標，再以原生運動學及獨立指尖深度確認底座位置。工作站用同時刻胸口與固定左側影像執行 `thin-pair`。Thor 的 `thin-chest` 預覽使用胸口連續影格。[自動對位與重播](../hardware/retail_grasp/NOTES.md#雙機融合預覽與自動對位) · [白盒校正流程](../hardware/retail_grasp/NOTES.md#雙機校正與視覺上架)

```mermaid
flowchart TB
    subgraph NUC["OpenArm NUC · openarm-dev · ROS domain 4"]
        Chest["Chest D415 · 319522065801"]
        Left["Fixed left D415 · 241222061342"]
        Native["Native ros2_control and gripper controllers"]
        Cycle["Visual and auto-visual routes · taught path and shelf correction"]
        FCL["FCL · robot, fixture and measured pouches"]
        Native -->|"/joint_states · joints, finger position and effort"| Cycle
        Cycle -->|"Adjusted shelf and facing paths"| FCL
        FCL -->|"Checked geometry"| Cycle
        Cycle -->|"/{left,right}_joint_trajectory_controller/joint_trajectory"| Native
        Cycle -->|"/right_gripper_controller/commands"| Native
    end
    subgraph Station["Workstation · ROS domain 4"]
        Survey["calibrate-camera both · 25h9 ID 0"]
        Config["openarm/retail/chest.json and left.json"]
        Survey -->|"4 fit and 3 independent validation positions"| Config
        subgraph Observers["openarm-retail-rgbd-observer"]
            Guard["retail_rgbd_observer · hand and backboard"]
            Film["retail_pouch_vision · printed faces and lower edges"]
        end
        Config -->|"Chest transform"| Guard
        Config -->|"Both camera transforms"| Film
        Check["check-visual · streams or stationary shelf inspection"]
        Pair["CUDA thin-pair · two RGB-D views"]
        Dock["Shelf registration · texture and depth, wrist and held-out fingers"]
        Auto["Auto-visual observer · per-run token"]
        FusedRViz["Fused RViz · retail_observed_shelf"]
        Pair -->|"Measured surface, fixture and pouch candidates"| Auto
        Dock -->|"Shelf frame and verified base transform"| Auto
        Auto -->|"/cod_grasp/fused/* · preview"| FusedRViz
        Auto -->|"/cod_grasp/fused/run_{token12}/* · active run"| FusedRViz
    end
    Chest -->|"/camera/camera1 · color, aligned depth and CameraInfo"| Inputs["Two RGB-D streams"]
    Left -->|"/camera/fixed_left · color, aligned depth and CameraInfo"| Inputs
    Inputs --> Survey
    Inputs --> Guard
    Inputs --> Film
    Inputs --> Pair
    Inputs --> Dock
    Cycle -->|"/cod_grasp/encoders"| Dock
    Auto -->|"/cod_grasp/auto_{token}/{guard,pouches}"| Cycle
    Guard -->|"/cod_grasp/observations"| Cycle
    Film -->|"/cod_grasp/pouch_poses"| Cycle
    Guard -->|"/cod_grasp/observations"| Check
    Film -->|"/cod_grasp/pouch_poses"| Check
```

`rviz-fused --replay` 將示教錄下的 RGB-D、內參及關節樣本送入本機 ROS domain 187。即時預覽使用 domain 4。執行 `run --route auto-visual` 時，RViz 以當輪 token 的前 12 碼選取自己的融合圖層，NUC 的取放節點則訂閱以完整 token 命名的 `guard` 與 `pouches` 話題。

## 三包上架的模擬規劃

在工作站執行 `run_planned.sh` 時，Isaac 與 Humble MoveIt 各使用停用網路的容器，透過工作站掛載目錄交付帶識別碼的請求及結果。MoveIt 關閉軌跡執行，只回傳通過碰撞檢查的關節路徑。胸口時序重建和雙視角人手觀測在工作站處理。`run_visual.sh` 將這些程序一起啟動。持袋時，它還將底座座標中的袋子點雲送到 Isaac 的雙機估姿程序，無法確認淨空的格子保存在 MoveIt 搬運場景。[持袋視覺伺服與工作站指令](../research/three_bag_imitation/MULTIMODAL.md#夾住後的視覺伺服)

```mermaid
flowchart TB
    subgraph Host["Workstation processes"]
        Temporal["CUDA Python · temporal MASt3R"]
        Watch["CPU · dual RGB-D hand observer"]
    end
    subgraph Isaac["Isaac Sim 4.5 Docker · network disabled"]
        Plant["PhysX · dual RGB-D, arm and pouch contacts"]
        Policy["ACT or multimodal RBF"]
        Propose["Bounded arm proposal and scene hold"]
        Plant -->|"Two RGB views, joints and drive feedback"| Policy
        Policy -->|"Eight samples at 10 Hz"| Propose
        Plant -->|"Per-finger normal force when contact refinement is enabled"| Propose
        Plant -->|"Registered dual RGB-D and measured joints"| Film["Visual servo · pouch pose relative to tool"]
        Plant -->|"Jaw-to-pouch and pouch-to-pouch contacts, 30 Hz pose and final shelf support"| Audit["Shelf audit · falls and final row alignment reported separately"]
        Film -->|"Measured payload pose and visible seal edges"| Propose
        Film -->|"Shelf alignment and seating targets from IK"| Action
        Film -->|"Observed standing pouch and measured shelf centers"| Refill["Admit next pouch when receiving table clears"]
        Plant -->|"Tool position from measured joints"| Refill
        Refill -->|"Next single-pouch supply"| Plant
        Action["Simulated arm and contact-controlled gripper"] --> Plant
    end
    subgraph Planner["ROS 2 Humble MoveIt Docker · domain 189 · network disabled"]
        Scene["Stocking scene · moving arm, stationary arm and payload"]
        MoveGroup["move_group · OMPL RRTConnect"]
        Scene -->|"/apply_planning_scene and /check_state_validity"| MoveGroup
        Scene -->|"/plan_kinematic_path if obstructed"| MoveGroup
        MoveGroup -->|"State validity or RRT trajectory"| Scene
    end
    Plant -->|"Chest RGB-D and previous RGB · *.request.npz"| Temporal
    Temporal -->|"Pouch and fixture grids · *.response.npz"| Policy
    Temporal -->|"Base-frame pouch_xyz_m · *.response.npz"| Film
    Plant -->|"Both RGB-D views · *.images"| Watch
    Watch -->|"Observed hand bounds and unresolved boxes · *.detection"| Propose
    Propose -->|"Carrying knots, pouch collision envelope and unresolved boxes · *.request"| Scene
    Film -->|"Optional observation pose · straight joint path check"| Scene
    Propose -->|"Visual servo empty return · *.request with empty_grip"| Scene
    Propose -->|"Baseline bounded empty return"| Action
    Scene -->|"Approved path or hold · *.reply"| Action
```
