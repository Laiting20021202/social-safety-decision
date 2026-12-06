# Temporal MASt3R 單包模擬控制

此入口在 Isaac Sim 4.5 中測試單包取放，將 t0 後的胸鏡 RGB 點圖接到既有 `active.worker` 做障礙檢查。[active 入口](../active/README.md)另有可選的原生 `--temporal-3d` 接線，維持正常速度，實體端到端驗收尚未完成。場景一開始已擺好左臂，沒有動態腕鏡觀察、實體手臂或 sim2real 驗收。

## 重跑

從使用者工作區根目錄執行，需 Docker、NVIDIA GPU、既有 `social-safety-decision-isaac:4.5.0`、`openarm-single-temporal:local` 和 `laiting-openarm-test:humble` 映像。以下指令會執行 GPU 與物理模擬。

```bash
export OPENARM_SIM_SITE="$HOME/Desktop/laiting/碩論"
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 withdraw
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 4 83911 clear
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 detour
```

`OPENARM_SIM_SITE` 指向既有素材及場景工作區，使用 `ca52181e93832fe5a5ef59cc50954202ccb74f7e` 對應的研究版本。需要該處 `research/three_bag_imitation/isaac_trial.py`、`src/openarm_sim`、`hardware/isaac_curl`、`results/three_bag_imitation` 的模型及場景輸入。入口將 `isaac_trial.py` SHA-256 固定為 `3fe2c2f8876ddd4b989ce9c39a7afb1df25ecb8b53426fc07fe2b25d280ff6d9`，隔離 PR checkout 本身沒有這份場景研究檔。這是帶有本機素材依賴的重跑入口。

既存 USD 預設取 `$OPENARM_SIM_SITE/outputs/isaac_retail/usd/*/openarm_v10_bimanual.usd`，多份時以 `ISAAC_ROBOT_USD` 指定。示範運動學使用 `DEMO_URDF`，預設為 `$HOME/openarm-demos/20261201-201708-tubt5d21/robot.urdf`。MoveIt 使用 `SIM_URDF`，預設為歷史 18:53 回合 `$HOME/.local/state/openarm-cod-grasp/20261206-185316-ky6OQHgG/active-data/native.urdf`，並讀取同目錄的 `request.json`、`robot.srdf`。模型資產、示範 URDF、場景與歷史回合保持唯讀，規劃使用輸出目錄中的副本。

Temporal 權重、固定版本 runtime 與 V10 mesh 的依賴沿用[單包本機設定](../single/README.md#本機依賴與證據)。`OPENARM_DESCRIPTION_ROOT` 與 `MAST3R_WEIGHTS` 可覆寫其預設素材位置。需要重播實機誤差時另設 `SIM_TRACKING` 指向已有的 `tracking.jsonl`，只把量測 `q-q_ref` 作為模擬關節目標擾動，沒有馬達輸出。

第一個參數僅接受 1、3、4，用於 `approach` 和 `carry` 的名義指令時間。有固定障礙時，放後空手整理袋底與返回的兩段新連接也以 `Profile` 套用此倍率。夾持、下降、釋放、其餘回程和感知等待不隨此參數一起縮短，整個週期沒有三倍或四倍加速結論。`withdraw` 在未來搬運路段插入物體再移走，`clear` 保持空景，`detour` 要求改道並另外通過物理計分。實驗失敗時保留輸出並以非零狀態退出。

## 介面與判定

```mermaid
flowchart LR
  subgraph WS["Workstation / private outputs/temporal-control"]
    RUN["sim3d/run.sh / OPENARM_SIM_SITE"]
    HOST["sim3d/bridge.py / capture hash + simulation clock"]
    WORLD["active.metric.World / FK self-filter + static support registration"]
    CONTROL["active.temporal_control.evaluate / proceed, hold, reroute"]
    HAND["interaction.py / existing MediaPipe on host CPU / optional"]
    HOI["Archived HOI-DETR JSON / input SHA / processed frames only"]
    VETO["hand_evidence / hand vs projected gripper and pouch route / HOLD veto"]
    OUT["summary.json / seed report / bridge.log / world and sample records"]
    subgraph ISAAC["Isaac Sim 4.5 container / network none"]
      SCENE["Pinned study scene / existing USD + demo URDF"]
      RIG["visitor.py / LibHand skin + 15 finger joints / capsule proxies"]
      RIG -->|"Scripted pose on physics ticks / render and independent contacts"| SCENE
      GATE["sim3d.sensor.Gate / measured q + remaining checked profile"]
      PHYS["PhysX / contacts + support + stability scoring"]
      SCENE --> GATE
      SCENE --> PHYS
    end
    subgraph GPU["Temporal GPU container / network none / RTX 4060 Ti"]
      NET["temporal_stream.py / thin chest decoder + frozen MASt3R"]
    end
    subgraph PLAN["Humble planning container / network none / localhost domain 191"]
      SERVICE["sim3d/plan_service.py / active.client"]
      WORKER["active.worker / execution disabled"]
      MOVEIT["MoveIt move_group"]
      SERVICE <-->|"JSON request_id / temporal_scene + validate, refine, connect"| WORKER
      WORKER -->|"/apply_planning_scene / temporal_workspace"| MOVEIT
      WORKER <-->|"/check_state_validity / /plan_kinematic_path"| MOVEIT
    end
    RUN -->|"Read-only assets / separate output folder"| SCENE
    GATE -->|"anchor.npz / t0 RGB-D + camera pose + K"| HOST
    GATE -->|"sample-NNN.npz / RGB only + q + tick + remaining path"| HOST
    HOST -->|"t0 anchor / then stamped adjacent chest JPEGs"| NET
    NET -->|"TEMPORAL_REFERENCE / TEMPORAL_LIVE / optical Z + temporal labels"| HOST
    HOST -->|"Exposure-aligned joints / base-frame pointmap"| WORLD
    HOST -->|"Same RGB + sequence / hand mode only"| HAND
    HAND -->|"2D hand boxes / no depth"| VETO
    HOI -->|"Optional same-image hand boxes and relations"| VETO
    WORLD -->|"Registered metric boxes"| VETO
    HOST -->|"Camera calibration + q + remaining route projections"| VETO
    VETO -->|"Semantic HOLD only / never synthesize collision depth"| CONTROL
    WORLD -->|"temporal_scene / boxes_mm + covered + clear_count"| CONTROL
    CONTROL <-->|"JSON / same capture + current q + complete candidate curve"| SERVICE
    CONTROL -->|"sample-NNN.json / same seq and tick"| GATE
    GATE -->|"Checked replacement curve or held target / simulation only"| PHYS
    PHYS -->|"Independent contact and placement score"| OUT
    HOST -->|"World estimates / decisions / timing"| OUT
  end
```

只有初始化讀一次單胸深度，後續使用同一固定胸鏡的相鄰 RGB。t0 深度錨定初始尺度，後續點圖再對 t0 靜態支撐區求尺度一致性，沒有重新取深度。使用曝光配對關節的 FK 與 V10 凸碰撞包絡剔除本體點，保留 6 mm 模型帶。新分組區分手臂、已夾袋、已登記放好袋與遮蔽，這些點不建立前景障礙，遮住先前障礙時保留未知。袋體仍保留在 MoveIt 的攜袋或已放袋碰撞模型，點圖顯示也可保留已知袋表面，這是幾何分組。這份自訂實作的概念參考 [MoveIt Humble self-filter 教學](https://moveit.picknik.ai/humble/doc/examples/perception_pipeline/perception_pipeline_tutorial.html)，本入口透過 JSON 幾何更新 MoveIt。

`World` 以 12.5 mm 格點聚合點圖前景，Temporal 類別只輔助有幾何支持的稀疏格點，類別本身不能建立或清除障礙。本輪以局部低頻偏差補償選擇前景，保持原點圖座標。同批 60 張靜止實拍保存點圖的路線重疊由 60／60 降至 0／60，這項背景修正沒有提供人手正樣本召回證據。觀測不足、尺度不穩、已知障礙被遮住或資料來源不符時保持停止。空景須三筆不同時戳重建，模型中的 t0 靜態小物保留。新 `temporal_workspace` 只替換本組幾何，既有貨架、袋體及碰撞矩陣保留。

Temporal 感知與重規劃接在 `carry`，有固定障礙時也檢查放後空手整理袋底與返回。`approach` 採預設肩部弧線並加速，取料與下放沿用場景既有控制。t0 沒有可靠支撐的未知影格區，不具完整新物偵測保證。

`evaluate` 先驗當下實測姿態及完整候選曲線。持袋時用 `refine`，空手時用 `connect` 求同一終點的新連接，替代曲線須再次 `validate` 密檢。放袋後先沿退爪方向離開袋面再轉腕，有固定障礙時再檢查空手整理袋底與返回，避免沿用持袋曲線。終點仍受阻或找不到完整路徑時保持停止。Isaac 控制門在兩次連續改道結果且右臂停穩後才接續，最多三次換路，清場也有觀察上限。

規劃容器沿用 `active.client` 與 `active.worker`，實際 ROS graph 為 localhost domain 191。MoveIt server 的 `allow_trajectory_execution=false`，並停用 MoveGroupMoveAction、MoveGroupExecuteTrajectoryAction，沒有 CAN、硬體控制器或實機指令。物理模擬靠本地目標函式前進。

`Gate.observe` 等 GPU 與 MoveIt 回覆時不推進 Isaac 物理步數，觀測新鮮度的 450 ms 上限使用同一模擬 tick 時鐘。命令倍率、模擬耗時及牆鐘推論延遲必須分開閱讀。這項同步實驗沒有量測真實運行中的停止距離或人手即時避讓。

## 活動人手試驗

先沿用前述 `OPENARM_SIM_SITE`，準備骨架快取後執行。準備腳本可能下載 LibHand 壓縮檔及本機轉換工具，使用既有工作區的 `fetch_libhand_asset.py`，不需要啟動實機。

```bash
SIM_HAND_RIG=$(./hardware/retail_grasp/sim3d/prepare-hand.sh)
SIM_HAND_RIG="$SIM_HAND_RIG" SIM_HAND_SEMANTICS=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 hand
```

動畫使用 Marin Šarić 的 LibHand 0.9，CC-BY-3.0，保留既有素材授權及來源紀錄。壓縮檔 SHA-256 固定為 `dad21d2cf170652368bacd584422fe5b4d52f349c6f411d2b546904bfd25d671`，由原始骨架的 15 個指關節與 skin 生成九組姿態並插值。碰撞採逐指膠囊代理，沒有真實手部力學或受傷風險模型。手的真值姿態及伸入時程只供動畫與獨立計分。

`SIM_HAND_SEMANTICS=1` 在模擬 bridge 共用既有 CPU MediaPipe，與 Temporal 推論處理同一張 RGB。若手框與剩餘夾爪／持袋路線的投影重疊，結果改為 HOLD。2D 框只提供保守判停證據，不轉成碰撞深度，3D 禁區仍由點圖建立。這個語意閘尚未接入原生 `ControlFeed`。

HOI-DETR 即時 checkpoint 未執行。`SIM_HOI_RESULTS` 可指定官方格式 JSON，另需同名 `.rgb-sha256.json` 核對輸入 JPEG。adapter 保留 hand／firstobject／secondobject 及關聯，`processed=false` 跳幀不算新的 HOI 觀測，原本的新鮮 Temporal RGB 與它分開處理。

本輪只能報告指定取樣時刻的系統判停，部分 HOLD 來自尺度或未知狀態，不能當作手部辨識召回率。`hand-film` 三次伸入後曾恢復搬運，最後仍停住，未完成取放。私有示範為 `~/.local/state/openarm-readiness/hand-study-20261206/demo/OpenArm-活動人手.mp4`，已核對 31.134 秒、15 fps、1200×600，播放時間不等於推論牆鐘時間。

下一步先比較可遮擋視角增益及手／手中物／已放物的角色特化，候選見 [2606.17384](https://arxiv.org/abs/2606.17384)、[2611.31705](https://arxiv.org/abs/2611.31705)、[BAVO-Bench](https://hcplab-sysu.github.io/BAVO-Bench/) 與 [VoxWAM](https://yanty123.github.io/voxwam/)。後續延遲評估必須讓物理步進持續，量測從曝光、判停到停止距離的整段反應。

## 原生路由的選用介面

原生模擬演練使用同一 `MetricLane` 與 worker，命令如下。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route active --payload package --temporal-3d
```

硬體恢復後的實機候選為 `run --route active --payload package --verify-led --temporal-3d`，完整現場順序見 [active 操作](../active/README.md#終端指令與現場順序)。此模式維持 CPU 主迴圈及正常速度，原有腕鏡、袋面註冊、夾持、test pause 與人工碼保留。尚未在實體驗證。

原生 `temporal_context` 將 capture、目前袋框及已放袋框送回工作站的 `ControlFeed`。本機 active RViz service 以同一推論結果產生 `control-scene.json`，由既有 operator stdin 經 SSH、host Docker 傳送 `TEMPORAL` JSON，原生檢查 context、capture、曝光時鐘及不超過 450 ms 的資料年齡。地圖封包不續傳人員 heartbeat。推論服務關閉或重啟造成資料中斷時會停止續發，三筆新清場及停穩、重規劃通過後才能接續，終點仍被擋住便持續停止。完整主機與介面圖在 active 文件。

原生 GenericSystem 合成盒注入與 Isaac 的 GPU 影像閉環各自驗證，現有證據尚未串起實拍影像、完整 SSH 傳輸及實體控制。模型袋框可能遮住同位置的其他物體，單胸未知區及尺度誤差仍存在，不能據此承諾人員防護。

## 袋模型與物理計分

`film-prior.json` 是另一次 1 倍、seed 83911 校準取得的七段袋形範本。正式測試以實測關節 FK 和已知取料位套用範本，放開後沿用固定參照。這段放置估計尚未由 RGB 重建袋體形變，也沒有把評分時的即時物體真值送給控制器。`teach` 模式使用真值收集離線範本，需與測試結果分開。

PhysX 另用袋體真值檢查提袋、夾持、朝向、底緣、架面及背板承重、穩定性、意外接觸與回位。`summary.json.physics_passed` 是單包適用條件的總判定，原 `seed-83911.json` 保留研究原本的三包供料條件。即使袋子擺正，與測試物碰撞仍會令整體失敗。範本校準與主要成功案例使用相同 seed，換初始條件的失敗必須一起看。

## 已完成證據

私有索引位於 `~/.local/state/openarm-readiness/temporal-control-20261206-1900`。各模擬 log 第一行的 `Isaac output` 指向完整輸出目錄，該處的 `summary.json`、`seed-*.json`、逐幀決策與 `bridge.log` 可交叉核對。下列只列已完成結果。

| 紀錄 | 結果與範圍 |
|---|---|
| `native-metric-2.log`、`native-metric-workspace.log` | 隔離版 226 項、使用者工作區版 273 項測試通過，GenericSystem 完成原生單包取放與回位並記錄 `cycle_complete`。合成盒注入 lease 觸發 HOLD、清除後重算續行，沒有 GPU→SSH→實體控制證據 |
| `hand-demo1.log` | 純 Temporal 在七個腳本伸入取樣中有兩次 PROCEED，顯示單靠幾何仍會漏判，回合未完成 |
| `hand-film.log` | 加 MediaPipe 的三次伸入共七個指定取樣全 HOLD。全程 62 張觀測有 25 HOLD／37 PROCEED，未記錄人手代理接觸，手退後恢復搬運，後續袋旁未知再停止。`physics_passed=false`、`placement_completed=false` |
| `bias-final-3.log`、`bias-final-4.log` | 前景偏差修正後，同 seed 83911 的 3 倍撤物及 4 倍空景各以 34、22 張觀測通過物理計分，屬固定案例 |
| `matched-real-rgb.log`、`matched-real-registered.log` | 同批 60 張靜止實拍點圖，修正前 60 筆與路線重疊，修正後 0 筆，未新增實機動作或手部召回驗證 |
| `mask-final-3.log` | 新幾何分組版，seed 83911、3 倍撤物場景，34 張觀測，7 次 hold、27 次 proceed，物理計分通過，未記錄意外接觸 |
| `mask-final-detour.log` | 同 seed、3 倍固定障礙，17 張觀測，1 次 hold、6 次 reroute 決策及 10 次 proceed，完整放袋及回位，物理計分通過 |
| `work-clear4.log` | 同 seed、4 倍空景，22 張觀測完成，物理計分通過。成功範圍仍限此初始條件 |
| `finalBlock.log` | seed 83912、3 倍障礙場景，36 張觀測，9 次 hold 後可清場續行，但排位、傾角及背板承重未過，物理計分失敗 |
| `arc-moving.log` | seed 83911、3 倍進場及搬運，34 張觀測，27 次 proceed、7 次 hold。終點受阻時無法改道，物體移走並取得清場證據後自動接續，物理計分通過，沒有 reroute |
| `arc-clear.log` | 同 seed、4 倍空景，22 張觀測，前兩筆等待三張清場條件，之後續行，物理計分通過 |
| `arc3.log`、`arc4.log` | 3 倍及 4 倍加入歷史實機關節誤差後物理計分通過，進場／搬運擾動峰值 0.0442／0.0763 rad。這兩筆沒有 Temporal 觀測紀錄，屬獨立動態擾動測試 |
| `arc-other.log`、`arc-other3.log` | seed 83912 在 4 倍與 3 倍皆失敗，朝向、排位、傾角、背板承重等條件未過，尚無跨初始條件成功結論 |
| `detourA.log` | 動態小物的點圖定位與包絡仍擋住終點，持續 HOLD，未完成輸出 summary。沒有改道成功證據 |
| `detourFast.log` | 前版 13 張觀測、兩次 reroute，但 PhysX 記到右手與 VisitorCube 接觸，`physics_passed=false`。模型檢查通過尚不足以保證物理不接觸 |
| `detourReach.log` | 修正放後退爪及空手重接，seed 83911、3 倍通過物理計分，16 張觀測含 6 次 reroute、1 次 hold、9 次 proceed，沒有記錄手臂或意外袋體接觸。成功範圍是這個固定小物與初始條件 |
| `unit-revised.log` | 226 項測試通過，包含來源／時戳、FK 本體剔除、遮蔽未知、空景門檻、改道再檢與終點受阻拒絕 |

輸出存至 `$OPENARM_SIM_SITE/outputs/temporal-control/SEED-RATEx-*`。素材、影像與逐幀原始紀錄留在既有忽略目錄，不納入 Git。現有成功案例不構成實機取放、深度精度、動態人員防護或 sim2real 認證。
