# 系統架構

Isaac Sim、相機驅動與 OpenArm 驅動提供 ROS 2 I/O。控制容器依相同的關節名稱、座標框架、時間戳與動作介面執行風險評估及規劃。切換後端時，場景、感測器與關節驅動換成實體來源。

![OpenArm Docker、ROS 2 節點與 Sim-to-Real 介面](architecture.svg)

## 舊實驗環境快照與新 NUC

12 月 13 日的環境遷移將舊 NUC `tidybot_openarm` 的 `openarm-dev` 檔案系統和獨立工作區過濾後發布至 GitHub Release，以 SHA-256 固定產物及離線 Docker 建置還原至 `tidybot_openarm_new`。146,584 個檔案 hash、15,137 個符號連結目標零差異，隔離的 ROS／原生函式庫檢查通過。使用者選定的胸口 D435（SDK `243522070379`）與手臂 D415（SDK `327322062928`）各通過十組 RGB-D 擷取；兩鏡是順序測試，尚未驗證同步或新校正。胸鏡五秒暖機後偏青減輕，使用者要求的自動曝光／白平衡測試已完成，未做絕對色彩校正。

現用容器 `openarm-dev-lab`（`7a3845b1b2c4`）沿用映像 `laiting-openarm-dev:lab` 的相同 image ID，依本 lab 需求改為 host network，具 `NET_RAW`、無 `NET_ADMIN`／privileged／裝置或 bind mounts，仍只執行 `sleep infinity`。ROS 設為 `ROS_DOMAIN_ID=92`、`ROS_LOCALHOST_ONLY=1`；CAN 介面設定留在 host，容器內不需設定。原 `/tmp` 與 shell history 已保留驗證，主機／容器 CAN 設定與計數一致，切換未改 CAN 或發送 frame，其他 37 個容器狀態未變。通用 `restore.py` 預設仍為 `network=none`；日期命名的 JSON ID 指原驗收實例，release 與資產 SHA 保持原樣。

主機 CAN 驗收與另行開放指定 USB 的相機測試分開：供電恢復及操作者授權後，PCAN `can1`／`can2` 各做一次保留 FD 1M／5M 的 down/up，再各送八筆狀態讀取。十六筆回覆皆為未啟用狀態 `0`，各 bus TX／RX 增八且錯誤為零；未動 `can0`，未送馬達啟停、動作或參數寫入。整體馬達健康、動作與左右臂接線仍未驗證。不同環境的原 `openarm-dev` 仍停止，舊實驗 launcher 預設 host／container 未重指，新機也未沿用舊校正完成驗收。[環境版本、兩鏡角色與英文部署圖](../hardware/openarm_dev/README.md#snapshot-and-deployment-flow)說明此還原入口。

## 示教與 Temporal 場景更新的共用運動流程

[OpenArm 運動架構圖](../results/motion_architecture/README.md)將動作參考、胸鏡場景更新與 MoveIt 規劃畫成共用邏輯，最後分為 Isaac／PhysX 關節位置目標與原生 JointTrajectoryController 短段軌跡。t0 使用一次 RGB-D 定尺度，後續以 RGB 更新場景；路線受阻時須從當前量測關節重新規劃並驗碰。

這份圖稿依開發中研究版本整理，並非下方 ROS 2 套件介面已全部部署的宣告。圖片來自不同時間的紀錄，原生 Temporal 端到端實機驗收仍待完成；固定提交來源、圖稿重生方式與驗證範圍見[研究說明](../research/motion_architecture/README.md)。

此歷史共用運動圖不取代下節使用者指定的 A–F runtime 原圖；本次停止判斷與資料方向以該原圖為準。

[模組詳細架構](../results/motion_architecture/details/README.md)進一步分解兩部分：[RBF、IK 與 MoveIt](../research/motion_architecture/details/motion.md)區分示教擬合、數值求解與碰撞規劃；[Temporal 模型](../research/motion_architecture/details/temporal.md)區分預訓練 pointmap 幾何、適配特徵、因果體素記憶與三尺度 3D CNN。記憶不回饋至 MASt3R Transformer，體素類別須與幾何支持共同形成碰撞盒。訓練參數、資料分割與來源快照見[詳細文件索引](../research/motion_architecture/details/README.md)。

## 新 NUC 實際接線與架構驗收

本次 runtime 唯一指定依據是使用者早上提供、要求「系統要與此圖完全對齊，rviz也要跟demo video一樣」的 [A–F 原圖](../results/motion_architecture/details/temporal-mast3r-runtime-reference.png)。[來源指令、thread 與 SHA](../results/motion_architecture/details/temporal-mast3r-runtime-reference.json)已保存；原圖沒有改動。上方運動總圖和歷史模型圖可作背景，不能取代這張指定圖或增加它未定義的必要流程。

| 圖中階段 | 應核對的實際資料 |
|---|---|
| A · Calibrated RGB pair | 胸鏡與左腕鏡同曝光、內參、校正身分；腕鏡位姿來自曝光時刻 FK。圖示兩張胸鏡影格可作深度 fallback，不能直接代替陽性手部的合格 3D。 |
| B · MASt3R backbone | 共享 ViT、雙 decoder 與 cross-attention；original tail 提供幾何、adapted tail 提供特徵。 |
| C · Geometry and features | Pointmap／confidence 與 stereo baseline 定公制深度，K／T 投影到 base；特徵經 projector 和 voxel lift。新增雙鏡留出點稽核屬 A／C 品質檢查。 |
| D · Voxel memory | 當前幾何／影像特徵與前一時刻 H／G 融合；保留曝光、順序、記憶 reuse／reset 身分。 |
| E · Recognition and 3D U-Net | 同曝光 MediaPipe regions、C 點位的兩張 support maps 與 12 通道 decoder features 供 hand voxel head；pouch print、C 表面與可選 pouch probability 供袋體證據。 |
| F · 3D boxes and checks | E 的 hand voxels 形成 base-frame 3D hand box，與 **MoveIt 的剩餘 arm／gripper／pouch sweep** 一起進 swept-volume check。手框、袋框及 FK 追蹤在 RViz 呈現並對齊指定 demo。 |

先前把 F 解讀為「整張 Temporal 場景必須送進 MoveIt」，以及因此要求「新鮮雙 RGB 無手仍須等新 Thor 場景」，均超出原圖，已更正。完整而新鮮的雙 RGB 無手證據可以清場；陽性手的 3D 未定位、過期或不一致時仍須停止。

真正的新 NUC 缺口是 `WorkspaceStop` 以整個 workspace AABB 判交集，沒有使用當前剩餘路線的掃掠；`fixed-test reach` 直接以任一鏡看見手就停，繞過 E–F。現成 [Guard.assess_voxel_hands](../hardware/retail_grasp/active/hand_stop.py) 與 [RouteSweep.metric_hit(remaining=True)](../hardware/retail_grasp/active/sweep.py)可作 F 接線入口，尚未完成該新 NUC 路線的驗收。每輪記錄 E box／voxel 身分、曝光／校正／FK、剩餘 route 版本、sweep 判定及實際停止／續跑原因。[方法與驗收](../research/field_reliability/README.md)

```mermaid
flowchart LR
    subgraph NUC["New NUC / openarm-dev-lab and camera container"]
        Cameras["A / chest D435 and wrist D415 / profile camera domain"]
        Relay["fixed_camera.py / serial and CameraInfo verification"]
        Driver["V10 ros2_control / domain 4 / openarm_dev_lab"]
        Cameras -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed and color/camera_info"| Relay
    end
    subgraph Thor["Jetson Thor / isolated inference container"]
        Model["B-C-D / Temporal MASt3R / metric points, features and causal memory"]
        Hand["E / same-exposure supported hand voxels and pouch evidence"]
        Model -->|"C points, confidence and decoder features"| Hand
    end
    subgraph Station["Workstation / ROS 2 Humble"]
        Pair["A-C / grasp_cloud.py / matched RGB, K, T, FK and stereo audit"]
        Boxes["F input / base-frame 3D hand boxes"]
        Guard["Current WorkspaceStop / whole workspace AABB"]
        Missing["PENDING F / remaining-route swept-volume check"]
        Motion["fixed_motion.py / measured fixed-route playback"]
        RViz["RViz / hand and pouch boxes / demo-matching view"]
        Pair -->|"Accepted E voxels and original exposure identity"| Boxes
        Boxes -->|"Current AABB hand check"| Guard
        Guard -->|"/cod_grasp/hand_stop and /cod_grasp/fixed_guard"| Motion
        Boxes -.->|"Required E-to-F hand-box connection"| Missing
        Missing -.->|"Required route-specific stop or clear"| Motion
        Boxes -->|"/cod_grasp/recognition / hand markers"| RViz
        Pair -->|"/cod_grasp/cloud and pouch evidence with gripper FK"| RViz
    end
    subgraph Planner["Workstation / private MoveIt container / loopback domain 191"]
        MoveIt["MoveIt / checked remaining arm, gripper and pouch route"]
    end
    Relay -->|"SSH / original JPEG and CameraInfo"| Pair
    Driver -->|"/openarm_dev_lab/joint_states"| Pair
    Driver -->|"Joint and controller feedback"| Motion
    Pair -->|"SSH / paired RGB, K, T and same-exposure q"| Model
    Model -->|"Metric pointmaps and features / SSH"| Pair
    Hand -->|"Same-exposure E cells, boxes and unresolved detections / SSH"| Pair
    Motion -->|"JSON stdin / fixed_validate / measured remaining waypoints"| MoveIt
    MoveIt -->|"JSON stdout / state-validity result"| Motion
    MoveIt -.->|"Required remaining arm, gripper and pouch sweep"| Missing
    Motion -->|"/openarm_dev_lab/{left,right}_joint_trajectory_controller/joint_trajectory"| Driver
    Motion -->|"/openarm_dev_lab/right_gripper_controller/commands"| Driver
```

虛線標記新 NUC 尚待接妥的 F 資料方向，並非修改使用者原圖。此圖不要求將整張 Temporal scene 傳進 MoveIt。新機在本次查核時 SSH 不可達，沒有部署候選或動臂；實體外參、F 接線、RViz 對齊、停距及恢復仍須實機驗收。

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

## 固定工位單包取放測試

12 月 9 日的 `grasp-test` 在工作站驗路並控制固定工位的一包示教路線。NUC `openarm-dev` 維持既有驅動，控制與回授共用同一 DDS domain（預設 4）。相機仍在 domain 4。工作站把配對 RGB、內參與同時刻關節回授送到 Thor 重建，再把顯示結果送至 RViz。

工作站的私有 MoveIt 驗證起姿、持袋路徑與放置。工作站讀取 `/cod_grasp/detections`，計算 `/cod_grasp/hand_stop` 並依實測回授決定是否續送。RViz 的 `/cod_grasp/recognition`、`/cod_grasp/held_pouch` 顯示環境中的辨識目標和右爪當前所持的袋體。主機、容器與完整英文資料流見[單包測試手冊](../hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)。

## 單包觀察位預覽與隔離顯示

[single-pouch 的終端入口與英文資料流](../hardware/retail_grasp/single/README.md)提供胸鏡與編碼器的 `--lift-only`。它先求 Isaac D415 觀察位的左臂路徑，輸出 `left_view`、`observe_again` 兩階段，無腕鏡或雙鏡共同視野也能預覽。完整右臂預覽在左臂候選終點下計算，真正抬起後仍須新觀測與 FK。`survey --encoders` 用 CHECK 記錄起姿、VIEW 取得使用者支撐示教後的觀測，工具沒有實機抬臂或放袋命令。

NUC `openarm-dev` domain 4 的現場 RGB 經唯讀 SSH 接入工作站。4060 Ti 容器生成的單次 t0 地圖與綠色候選軌跡在 localhost domain 187 顯示，topic 為 `/single_pouch/t0/{surface,fixtures,pouches}`、`/single_pouch/rgb/{camera1,fixed_left}` 與 `/single_pouch/preview`。`fixed_left` 在此現場接左腕。即時 RGB 不更新 t0 點雲，顯示入口沒有安全停機功能。

MoveIt 及 `rehearse-left.sh` 分別使用 network-none、localhost domain 189 的工作站容器。前者關閉軌跡執行，後者以 GenericSystem 和左側 JTC 測試假硬體，移除右臂控制元件。安裝外參、支架與線束仍待實機驗證，mock 的 4 倍時程不代表實體手臂驗收。

## Isaac 場景模組

`src/openarm_sim/config/scene.yaml` 描述環境與物件，`camera.yaml` 描述相機，`openarm.yaml` 描述機器人與控制介面，`hand_scenarios.yaml` 描述入侵位置與時序。場景由 `isaac_scene.py` 組裝，`hand_runtime.py` 以與 Isaac 無關的方式處理腳本及手動命令，`openarm_isaac_bridge` 專責感測與控制 I/O。硬體接入步驟見 [Docker 與 Sim-to-Real](DOCKER.md)。
