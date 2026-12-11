# Temporal MASt3R 模擬觀察與取放

此入口在 Isaac Sim 4.5 中測試單包取放，將 t0 後的胸鏡 RGB 點圖接到既有 `active.worker` 做障礙檢查。[active 入口](../active/README.md)另有可選的原生 `--temporal-3d` 接線，維持正常速度，實體端到端驗收尚未完成。既有單包場景一開始已擺好左臂，`integrated` 新版保留選中的抬腕視角，在右臂各段移動前複驗或重選。兩者都沒有實體手臂或 sim2real 驗收。

新 `dual-audit` 是[雙鏡感知診斷](../../../research/object_scene_fusion/README.md#雙鏡感知診斷批次)，維持 MONITOR，三包與避障閉環尚未驗收。其失敗與進行中回合見下方[目前雙鏡診斷](#目前雙鏡診斷)。

## 固定工位共用取放測試

`grasp-test --isaac` 以 Isaac 裝置替換實機，從 localhost ROS 2 domain 198 接入同一工作站程式、Humble 控制器、MoveIt、Thor Temporal MASt3R 與 RViz。胸鏡與左腕鏡即時渲染 RGB。安裝及工位素材見[固定工位入口](../README.md#isaac-裝置重跑)。[實機與模擬比較圖](grasp-parity.svg)

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --preview
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --hand inside --feed-offset-mm 3
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --hand outside --feed-offset-mm -3
```

`--preview` 驗證取像、起姿與路徑。執行 `--start` 時可選無訪客、`--hand inside` 或 `--hand outside`。兩個 LibHand 條件分別瞄準預設的路徑內與路徑外位置，`--hand` 未指定值時沿用 `inside`。手是否威脅實際路徑仍交給共用工作站從當下雙鏡畫面判定。`--feed-offset-mm` 的範圍為 ±10 mm，沿袋面長向調整模擬供料位置，預設為 0。

實機 V10 驅動的 `v10_simple_hardware.cpp` 第 417–421 行把馬達角度換成手指位置，手指速度與力矩欄位固定輸出 0。Isaac 以 PhysX 量測的手指位置及相同的零值欄位供應 `/joint_states`，兩者走同一個 `PositionGrip` 夾持確認，使用實測開度及閉合命令之間的差與穩定時間。PhysX 夾爪軸力、袋體姿勢與接觸另外保存在裝置輸出目錄的 `physics.jsonl`，供離線評分。實機來源 SHA-256 為 `d02455ef5cd6ef026afaf27e220582dddfdbbbc78f93df73ec3741b485583585`，可用[原生驅動鎖定檔](../image/native-lock.json)核對。

新版共用流程以胸鏡 RGB 的單尺度印花和實測右爪 FK 估計夾持平面內的偏移，袋上半部有足夠印花時即可更新持袋姿勢。沒有底部相交的工位障礙框時記為未見卡底。張爪仍須有新鮮雙鏡、停穩、有效夾持、人手淨空和已核對的層板支撐區及間隙。

### 舊版開指推袋底試跑

同一 Thor 程序在雙鏡可用時走 `TemporalPair`。腕鏡朝地面時可用相鄰胸鏡 RGB 單獨更新點圖，並以重見的固定層板特徵核對公尺尺度。工作站以 RGB、曝光 FK、Thor 點及包裝尺寸追蹤從持袋到放袋的同一袋，以 `/cod_grasp/tracked_pouch` 顯示距離與姿勢。前測的持袋加深以張爪前的袋心位移評分，門檻為實測向內至少 3 mm 且達命令位移的一半。−3 mm 無手前測在張爪前量到袋心向內 13.92 mm，規劃值為 14.07 mm，手部停送 0 次，退爪後直立支撐。[張爪前的前測量測](../../../results/shelf_restock/20261210-isaac-chest-tracking/README.md)

舊版流程在抬袋後與放袋退爪後各評估一次左腕角度，用可見目標評分並驗路，再依已放袋位置與貨架幾何，以右爪開指重新進場推袋底。P3 無手、0 mm 工程試跑（`direct-grasp-5rp2rl24`）的兩次取景預測覆蓋分別由 17/20 增至 20/20、16/20 增至 20/20。物理紀錄顯示右爪在轉腕及開始下探時先接觸袋上緣，推入階段因追蹤誤差中止，完整推入未通過。原始 `app.log`、`physics.jsonl` 及 `episode.json` 位於工作站 `/dev/shm/openarm-formal-iiu1ouqs/pilot-seam-views-g_titzp6/trials/01-clear/`。

P5 發生 Vulkan 顯示記憶體不足，連續黑幀使工作站暫停送出，該回合由操作員中斷並排除。P6 將雙鏡各設為 640 × 360，每秒排程 15 對，關閉 headless viewport，袋體網格只在變形超過閾值時更新。該輪無 GPU 中止。物理紀錄在轉腕、下探階段沒有右爪與袋體的接觸，進入 `seat_lower_seam` 後右臂左指接觸 Band2。底帶 X 由 258.3 增至 311.1 mm，袋體偏擺由 −54.7° 變為 −28.4°。終點精度微調被 `openarm_right_right_finger/reference_pouch` 碰撞檢查攔下，尚未驗到退爪後直立支撐。P6 原始資料位於工作站 `/dev/shm/openarm-formal-iiu1ouqs/pilot-seam-renderer-6pf968uw/trials/01-clear/`。

P7 沿用同一取放程式。開指在低位先移到列中心減 18 mm，再主要沿 +X 推袋底，最後沿原入路退爪，取消額外的終點精度追蹤指令。P7 退爪並回垂姿後仍有層板支撐，底帶與底縫分別保留 +31.70 與 +29.51 mm 位移，袋體末段漂移 0 mm，手停 0 次。距後支撐 71.18 mm、偏擺 −11.81°，未達靠背對齊門檻。另一條 P8 路線側向位移更大且將袋推出，未納入正式試驗。P7 版離線套件通過 739 項，紀錄在工作站 `~/.local/state/openarm-guarded-grasp-artifacts/formal-isaac-1210-ltwlb54h/optimization/suite-normal-open-seam.log`。

正式版 `formal-shared-openarm-stereo-4aq7n_o_` 已在 domain 198 啟動。三種手部條件各五次，採 P7 推法與 ±12 mm 列向配準。沿用原訪客軌跡，Isaac 只在獨立記錄的 `visitor_enter` 至 `visitor_exit` 期間顯示訪客。共用程式遇腕鏡視覺配準不足，使用符合曝光時間的實測關節 FK、校正安裝姿勢與既有 40 mm 投影裕量。放手後若袋體框需大幅重定位，胸鏡 RGB 印花配準要有腕鏡 Thor 的獨立近面支持，排除後袋投影，並連續兩次確認。上一區塊保留工程樣本。實機唯讀核對顯示已安裝的控制 YAML 與 Isaac SHA-256 相同，domain 4 當時沒有關節與雙鏡發布，未送實機指令。[前測樣本與正式試驗範圍](../../../results/shelf_restock/20261210-isaac-chest-tracking/README.md#開指推袋底工程試跑)

使用位置回授的初次預跑通過 9,476 次 MoveIt 預檢並進入抬袋，因開度不再符合持袋條件而停送。初次預跑證據在本機 `~/.local/state/openarm-guarded-grasp-artifacts/formal-isaac-1210-ltwlb54h/pilot-01.log`。三種手部條件各五次的[修正前對照](../../../results/shelf_restock/20261210-isaac-trials/README.md)已封存。新版的誤判、顯示連續性、速度與袋底判定由本輪正式試驗驗收，結果待彙整。

## ROS 2 上架與手部追蹤

[可編輯整合架構圖](tracking-reconstruction.drawio) · [V2 影片 · Isaac 上架與 RViz 點雲回放](https://drive.google.com/file/d/1K8Mj6KuU8I5ajZEE2jka3BjP5chMi68j/view)

V2 影片長 110.533 秒，共 1,658 幀。上架動作取自舊版 `full/83911-3x-RmZAv9pp`，控制器為 500 Hz，依模擬時間完成單包上架，按實際經過時間判定則 90／90 筆都要 HOLD。RViz 以新版顯示流程從另一側回放，右臂採關節回授，左臂前段依當時保存的尋景計畫重建。自 91.1 秒起，畫面標示沿用最後一筆貨架觀測。RViz 三維紅框為可見手部，藍框為袋子。

**預設時效模式**　[AsyncGate](hand_async.py) 每筆都用 [MediaPipe Hands 與 Relations](hand_landmarks.py) 處理胸鏡 `camera1` 與左腕鏡 `fixed_left`。Isaac 與實機 [hand_watch](../single/hand_watch.py) 共用 [ImageTracks 與 SemanticSlot](../single/hand_stream.py)。前者按鏡頭追蹤關節點框，以位移估計未來 1.15 秒的二維範圍，[NativeProjection](native_projection.py) 交給 `RouteSweep` 與 `Guard.assess` 檢查投影。可立體配對時，另用手框和速度預測未來 0.48 秒與兩臂、夾爪及所持袋子的重疊。

背景每次只處理一組 SAM3 關鍵幀。手部遮罩進入路徑視錐、推論超過 2 秒、投影衝突或影像讀取至快速決策超過 450 ms 都會停等。遇到原生鎖定條件時結束回合。恢復前需停穩，[Clearance](../active/hand_pause.py) 要求至少 6 組新影像與 2 筆獨立清場語意結果，最新語意曝光須在 2 秒內。嚴格模式支援停等與恢復。背景 `SceneMonitor` 只將同曝光的 SAM3 遮罩與 Thor 雙鏡 Temporal MASt3R 點圖合併存檔，幾何更新不延長動作許可。

**離線繞行測試**　`SIM_HAND_REQUIRE_LIVE_TIMING=0` 使用同步 [HandPipeline](hand_pipeline.py)。[HandPolicy](hand_motion.py) 以雙鏡遮罩和點圖估計三維手框，特徵網格無法定位時再查原始 RGB 遮罩，邊界截斷或未配對輪廓仍保留視錐檢查。連續三筆清場才允許恢復。嘗試 MoveIt 繞行前，持袋臂須停穩，SAM3 幾何與立體關節點都須確認衝突，投影檢查須放行且路徑無未解輪廓。[Guard.track_conflict](../active/hand_stop.py) 要求單手、速度不超過 0.05 m/s、中心漂移不超過 2 cm、觀測間隔不超過 350 ms，持續穩定滿 450 ms。

```mermaid
flowchart TB
    subgraph Sim["Workstation · Isaac Sim 4.5 container · localhost domain 197"]
        Plant["PhysX · OpenArm + articulated hand"]
        Sensors["isaacsim.ros2.bridge / rclpy · isaac_hand_sensors"]
        Gate["HandGate / Drive · arm_window · 120 Hz ticks · 240 Hz PhysX"]
        Plant -->|"chest and wrist RGB · K · q"| Sensors
        Plant -->|"measured q and velocity"| Gate
        Gate -->|"apply_action"| Plant
    end
    subgraph NUC["OpenArm NUC · openarm-dev · ROS domain 4"]
        Real["D415 pair + joint publisher"]
        Source["hand_camera_source · NUC clock"]
        Guard["Active Guard / motion.Player · arm_window"]
        HW["ros2_control · CAN-FD · physical arms"]
        Real -->|"/camera/{camera1,fixed_left}/color/{image_raw/compressed,camera_info} + /joint_states"| Source
        Guard -->|"/{left,right}_joint_trajectory_controller/joint_trajectory + /{left,right}_gripper_controller/commands"| HW
    end
    Temporal["Thor GPU container · Temporal MASt3R"]
    subgraph Host["Workstation · shared perception and environment model"]
        Adapter["openarm_hand_policy · hand_bridge"]
        Live["observe-hands / active hand_watch"]
        Input["Paired frames · RGB / K / q / calibrated poses"]
        SAM["Local GPU container · SemanticSlot / SAM3 · hand and pouch"]
        Fusion["SceneMonitor · same-exposure masks and 3D points"]
        Landmarks["MediaPipe Hands / ImageTracks / Relations"]
        Check["RouteSweep / Guard.assess · stereo forecast · 0.48 s"]
        Fast["AsyncGate · 450 ms / Clearance · hold or proceed"]
        Offline["Offline only · HandPolicy + stable stereo hand · detour test"]
        Planner["MoveIt / FCL · Humble container · domain 191"]
        Control["ros2_control_node · domain 197 · V10 YAML · 100 Hz · TopicBasedSystem"]
        Adapter --> Input
        Live -->|"RGB / K · verified mounts and q for 3D"| Input
        Input -->|"one active keyframe"| SAM
        Input -->|"dual RGB + poses"| Temporal
        SAM -->|"concept masks"| Fusion
        Temporal -->|"point map + image_uv"| Fusion
        Fusion -->|"recent pouch points + q"| Search["Reproject print search mask · 1 s max"]
        Search -->|"current RGB fit required"| Fit["ShelfPrint · SIFT / PnP"]
        Fit -->|"stationary pose only"| Adapter
        Input -->|"each exposure"| Landmarks
        Landmarks -->|"both views · observed and predicted shapes + stereo velocity"| Check
        Check --> Fast
        SAM -->|"veto / clear evidence"| Fast
        Fast -->|"strict decision"| Adapter
        Landmarks -->|"stereo evidence"| Live
        SAM -.->|"synchronous masks"| Offline
        Temporal -.->|"synchronous geometry"| Offline
        Offline <-->|"JSON · connect / validate / refine"| Planner
        Offline -.->|"offline action"| Adapter
        Adapter <-->|"JSON · view / validate"| Planner
    end
    Sensors -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| Adapter
    Sensors -->|"/camera/{camera1,fixed_left}/color/camera_info + /joint_states"| Adapter
    Gate <-->|"sample-*.npz / JSON · route and phase"| Adapter
    Adapter -->|"/openarm_sim/hand_decision · JSON"| Gate
    Gate -->|"/{left,right}_joint_trajectory_controller/joint_trajectory"| Control
    Gate -->|"/{left,right}_gripper_controller/commands + /robot_joint_states + /clock"| Control
    Control -->|"/robot_joint_commands"| Gate
    Source -->|"SSH · paired JPEG / JSON"| Live
    Live -->|"active relay · hand_shapes / wrist / hand3d JSON"| Guard
    subgraph Monitor["Workstation · read-only RViz monitoring"]
        Reference["t0 RGB-D reference"]
        Recorder["bridge.py · --record --latest"]
        Chest["Thor GPU by default · chest Temporal MASt3R --stream"]
        Boxes["HandScene / display_map · exposure-matched pouch and hand boxes"]
        Viewer["rviz_view · Isaac domains 198–203"]
        RViz["RViz · surface / boxes / route / status"]
        Reference --> Viewer
        Recorder -->|"latest completed semantic exposure · JPEG"| Chest
        Chest -->|"sample-*-map.json · source_uv"| Boxes
        Chest -->|"live surface · last-map"| Viewer
        Boxes --> Viewer
        Viewer -->|"/single_pouch/t0/surface + /single_pouch/live/surface + /single_pouch/preview"| RViz
        Viewer -->|"/openarm_sim/{camera,wrist,routes,status,executed}"| RViz
        NativeView["single/map_viewer.py · active.rviz"]
        NativeView -->|"/single_pouch/t0/surface + /single_pouch/live/{surface,fixtures,pouches}"| RViz
        NativeView -->|"/single_pouch/{preview,swept} + /single_pouch/rgb/{camera1,fixed_left}"| RViz
    end
    Plant -->|"anchor.npz"| Reference
    Plant -->|"chest RGB"| Recorder
    SAM -->|"completed keyframe"| Recorder
    Fusion -->|"sample-*-rgbd.npz · matched hand surface"| Boxes
    Adapter -->|"sample-*.json / *-semantic.npz"| Boxes
    Plant -->|"sample-*.npz / telemetry.jsonl"| Viewer
    Source -->|"camera and joint records"| NativeView
```

圖中大括號代表同一組介面的不同名稱。模擬開啟 `SIM_HAND_ROS=1` 時，[hand_ros](hand_ros.py) 經 ROS 2 傳雙鏡、內參、關節與決策，取樣同步、外參及路徑仍經共享目錄。[hand_controllers](hand_controllers.py) 由本機離線映像 `laiting-openarm-test:humble` 取出 `openarm_v10_bimanual_controllers.yaml`，與 [native-lock.json](../image/native-lock.json) 的 SHA-256 比對後，直接以該設定的 100 Hz 啟動 Humble 的雙臂 JointTrajectoryController（JTC）與夾爪 ForwardCommandController，用 `topic_based_ros2_control/TopicBasedSystem` 接 PhysX。[Drive](hand_drive.py) 發布 `/clock`，控制器採用 `use_sim_time`，120 Hz 控制取樣每六步沿用一次上次的 100 Hz 控制輸出。搬運階段與實機 [motion.Player](../motion.py) 共用 [Profile.window 與 arm_window](../trajectory_profile.py) 建構雙臂軌跡訊息。模擬將左臂固定於已選觀察姿態，非 Profile 的接觸及取景步驟送 10 ms 兩點命令。實機另有 NUC 的發布前 Guard、CAN 回授、任務階段與觀察流程，這些差異尚未完成端到端比對。

自動上架與 `hand-route` 共用 [shelf_observer](../active/vision.py)。V10 名義姿勢的左肘 J4 從 1.5028 提至 1.6928 rad，再次取景時不疊加偏移。實體相機安裝外參維持不變。先走原本已檢查的提臂路徑，再從名義位置檢查直達新目標的連接；兩端均拒絕間接連接，模擬不再來回掃描三個候選，略過會壓低左指的 J5 正向偏移。實機程式尚未部署或驅動。鎖定後模擬繼續觀察制動與訪客退場，最長 4 秒，雙手場景涵蓋第二隻手的 3.9 秒動作。

### 唯讀點雲顯示

實機 [map_viewer](../single/map_viewer.py) 與 Isaac [HandScene](hand_scene.py) 共用 `reference_surface` 和 [display_map](../single/live_view.py)。兩者都投影 t0 RGB-D 背景，依曝光時的關節回授過濾機械臂，將胸鏡 Temporal 更新面配準到參考場景。取袋後會移除背景中的取料區域。模擬端依 `source_uv` 對齊胸鏡遮罩，有同曝光雙鏡手部點圖時，再將胸鏡手部範圍替換成雙鏡可見表面。這些顯示框只供 RViz 監看，控制器使用獨立的碰撞與時效判斷。

每次 `hand-route` 都啟動 [bridge.py](bridge.py) 的 `--record --latest`。胸鏡 `--stream` 預設在 Thor 執行，預設嚴格模式下，設定 `SIM_TEMPORAL_BACKEND=local` 改用工作站胸鏡點雲並停用需連接 Thor 的雙鏡點圖存檔，模式寫入 `display-backend.txt`。雙鏡 RGB 地標、SAM3 與碰撞決策照常執行。舊版模擬時間模式仍使用 Thor 雙鏡幾何。GPU 忙碌時跳過中間影像，只處理最新一組已有語意結果的曝光。點圖晚於影像抵達時，[RViz 監看程式](rviz_view.py) 依 `last-map` 補發更新面並記錄 `RVIZ_MAP`，不重送動作決策。背景推論與監看紀錄分別在 `display.log` 和 `rviz.log`。

`hand-route` 的隔離 RViz domain 沿用[實機顯示](../single/active.rviz)的 `/single_pouch/t0/surface`、`/single_pouch/live/surface`、`/single_pouch/preview`，依序顯示背景、更新面及紅色手框與藍色袋框。其餘影像、路線和狀態沿用 `/openarm_sim/*`。預設視角為 yaw 1.84 rad、pitch 0.71 rad、距離 1.18 m。

### 啟動與監看

從專案根目錄執行。`hand-route` 預設開啟 ROS 2 與曝光時效檢查，`SIM_HAND_ROS=0` 可重跑舊檔案傳輸。需有支援 `mp.solutions.hands` 的 MediaPipe、本機 ROS 2 Humble、`topic_based_ros2_control`、JTC、ForwardCommandController、RViz、Isaac 4.5 映像與既有 SAM3／Thor 權重。分離工作樹可將 `OPENARM_SIM_SITE` 指向含 USD、模型及研究資料的主工作區。`ISAAC_ROBOT_USD`、`DEMO_URDF`、`SIM_URDF` 可覆寫 [run.sh](run.sh) 的站點預設，最後一項旁須有 `robot.srdf` 與 `request.json`。

```bash
SIM_HAND_RIG=$(./hardware/retail_grasp/sim3d/prepare-hand.sh)
export SIM_HAND_RIG
SIM_HAND_ROS=1 SIM_HAND_AUDIT=1 SIM_RVIZ=1 SIM_HAND_SCENARIO=shelf-reach \
  SIM_HAND_REQUIRE_LIVE_TIMING=1 ACCEPT_EULA=Y \
  ./hardware/retail_grasp/sim3d/run.sh 3 83911 hand-route
```

[visitor](visitor.py) 以最小躍度曲線驅動伸手、轉腕與手指屈伸，收手時循較高弧線離開。`single-reach` 是一般單手，`shelf-reach` 伸向貨架，`deep-reach` 重現深伸，預設 `reach` 加入第二隻手，`clear` 為空場對照。新版會將 ROS、時效與場景設定存入 `hand-mode.txt`。`SIM_HAND_AUDIT=1` 將 Isaac 實例標籤另存 `audit/sample-NNN.npz`，只供事後比對。RViz 跟讀啟動時印出的輸出目錄，橘色影像框標示 SAM3 手部偵測，青色輪廓為袋子。當該筆尚無語意結果時，顯示當前 `Landmarks` 框，有近期 SAM 影像匹配時標示 `RGB` 與追蹤編號。[追蹤編號](hand_view.py) 各鏡獨立，漏檢時不外推框。將該目錄指定為 `run` 後，可執行 `./hardware/retail_grasp/sim3d/rviz.sh "$run" --sample 15` 檢視單筆。

### 短暫遮擋、相機偏差與三包接觸

- 嚴格 `hand-route` 可將 [Temporal 點圖與 SAM3 袋區交集](shared_semantics.py) 投到當前影像，提供第二次袋面搜尋。只用較早且相距一秒內的曝光，雙臂關節位置差限 0.005 rad、右夾爪半開度差限 5 mm，點須落在當前袋姿附近。任一鏡有人手遮罩時不補。每次仍由當前 RGB 的印花特徵求姿，歷史點不能增加淨空計數或更新放行時間。工作站單胸鏡備援沒有這組雙鏡資料。
- [重播](check_print_memory.py)在每次檢查獨立保留當前袋遮罩依列排序前 10% 的像素，維持完整 RGB 和先前曝光。執行 `python3 hardware/retail_grasp/sim3d/check_print_memory.py "$run"`。空場 `clear` 有四筆符合條件。原判定成功 3／4，重新搜尋成功 4／4。第 713 筆兩鏡均透過補搜取得印花姿勢，重投影誤差為 0.57 px。詳見 `clear-memory10.json` 的 `search_views` 欄。這是遮罩缺損測試，沒有模擬袋面完全不可見。此變更在 `recover` 啟動後加入，該輪沒有使用這個搜尋。
- 加上 `--occlude-rgb` 時，兩鏡當前 RGB 在袋罩水平範圍內，從遮罩像素的中位列到底部覆上灰色矩形，仍只保留原遮罩前 10%。`clear` 和 `stroke` 各四筆，未補搜合計 6／8，啟用記憶後 8／8。第 713、899 筆恢復，後者在相距 0.333 秒時重投影 RMS 0.459 px。這是兩段模擬錄影的人工遮擋重播，非八次獨立上架。原始 `stroke` 沒有實際採用補搜解，無法把整輪成功歸因於記憶。
- [實機袋面](../active/vision.py)在同次靜止觀察內允許一次缺圖，450 ms 內仍須三張不同曝光取得一致估計。機械手移動、場景改變或矛盾量測會丟棄舊結果。胸鏡起始校正與持續背景比對見[實機說明](../README.md#胸鏡遮擋與-isaac-驗證範圍)。已確認停穩後才出現的投影重疊可保持停等、重新觀察。除了下述腕鏡印花歧義，右臂或袋體在運動中出現當前重疊仍會鎖定。停穩後速度再次超標或關節漂移逾 0.005 rad 也中止。
- 離線呼叫 `active.shelf_stop.measure_shelf(folder, data, auto=True)` 讀取 12 月 8 日的 26 組 `active-data/data.npz`。21 組含胸鏡深度的資料全部配準成功，其中 11 組修正 0.6121°–0.7548°，均未使用平移。其餘 5 組只有 RGB，無法驗證深度。5 mm 平移通過和 10 mm 被拒絕只在合成測試確認。結果在 `calib.json`。
- 三包 `dual-audit` 將一秒內最後的持袋印花姿態依當前工具位姿重投影，短暫遮擋先原位重拍，再試已驗路的觀察角度。放開或換包不沿用持袋先驗。第二、三包可貼靠上一包。重評 `self-filter-20261207/left-raised-replay/seed-24.json`，第二包接觸第一包，第三包接觸第二包，三包均穩定且排列合格，橫向散布 9.73 mm。舊資料未量得獨立碰觸峰值，不能由此推定接觸力。三包模式仍和單包 ROS 2 手部測試分開。

### 單包鱈魚香絲驗證（12 月 9 日）

實機和 Isaac 的 [RouteSweep](../active/sweep.py) 先以工具座標包圍盒檢查持袋。當下的持袋投影命中時，再將 40 × 150 × 200 mm 袋體的八個角依夾持姿勢轉到同一相機座標，逐平面保留原有像素、標定及取樣餘量。若有分離平面，外框空角仍觸發停等。若無法分離，運動中原則上鎖定。唯一的持袋例外是觀察臂靜止、胸鏡無手框且非退化地標的單一腕鏡框命中持袋投影，右臂其餘命中僅限手掌與夾指，整個當前與預測框都在曝光時袋身中面投影內縮 8 px 的範圍內。這時先制動，重疊持續時禁止放行，仍要求新雙鏡和語意淨空。若事先已停穩且僅有二維投影重疊，維持停等並重新觀察。所有後續路段仍查完整外框。這是根據關節回授與夾持模型推算的幾何，無法直接量到人手與袋面的距離。胸鏡與腕鏡地標在畫面邊界截斷時，當前矩形與預測矩形各自計算。朝被截斷的邊保持開放，避免將未知區當成空間淨空。缺少地標時仍保留完整矩形檢查。

[HandGate](hand_gate.py) 從讀圖前計時。回覆在傳輸途中過期或出現語意否決，下一次取樣清除舊的清場計數。恢復前須雙臂停穩、制動尾段完成，再累積六組影像及兩次新語意。雙鏡樣本及稽核標籤直接寫入未壓縮的 NPZ。嚴格模式下，恢復後若剩餘關節路徑比最近一次確認的最短路徑縮短逾 0.012 rad，重新計算停滯次數。連續三次未達進度就中止，已鎖定的停止不能重建。搬運時共用 [夾爪位移條件](../grip.py)，實機仍須檢查馬達軸扭矩。JTC 發送時再次檢查時效，若兩臂都尚未送出則制動重查，若已送一臂或末段失效則中止。兩端的接觸動作、放袋核對與裝置回授仍有差異。

工作站紀錄在 `~/.local/state/openarm-readiness/isaac-hand-1208/cod-1209/`。`final19.log` 記錄 Humble 下 648 項測試通過、兩項警告。以下均使用 seed 83911、1×、100 Hz 控制器、ROS 2 及 450 ms 時效限制。1× 表示命令速度，等待影像回覆時模擬時間可暫停。

- 修改前空場 `clear/83911-1x-rZYF1cdb` 完成上架，11 項物理檢查全過。713 筆快速回覆中位 110.9 ms、最大 177.6 ms。抬袋初次袋面估姿未成功，沿用 FK 先驗，後續落座及放袋前辨識成功。右臂回位，左臂留在觀察位。139 筆已存檔的胸鏡背景更新全部配準，兩個顯示入口的點雲欄位及點資料相同。[126.87 秒完整空場影片](https://drive.google.com/file/d/1SMYrsZrljAckx4a3UsXl93tr4d5KoArD/view)包含原始 1,903 幀與同步 RViz 回放，左臂最初約 5.3 秒依計畫重建，後續用關節回授。107.4 秒後標示末次點雲時間，沒有新增曝光。
- 更新後 `deep/83911-1x-kM7dC1QG` 深伸時第 138 筆停等，tick 5103 停穩。第 148 筆持袋投影無法分離，雙鏡地標估計也報告 `conflict_s=0`。保持鎖定至 tick 5454 訪客退場，沒有新軌跡或接觸，未放袋。148 筆快回覆中位 155.7 ms，最大 446.0 ms。第 127 筆的恢復發生在取袋後的檢查階段，早於深伸。實例標籤檢查胸鏡 5／6、腕鏡 1／3 張可見影像達 IoU 0.5，腕鏡另有一張背景誤報。
- `single/83911-1x-IlARdFzn` 一般伸手，第 47 筆有地標超出畫面上緣。舊判定把預測矩形當作當下觀測，鎖定第七軸。該筆重播修正後為暫停，當下觀測與預測均受檢。
- `rejoin/83911-1x-188n4AST` 一般伸手在第 53 筆停等，第 101 筆恢復，期間軌跡視窗計數維持 1,189。463 筆中有 6 筆超時，均未放行。之後因累計第四次重建達到舊版固定上限，未完成上架。
- `carry/83911-1x-AwII1WEo` 在第 75 筆停止，撤手後回授速度仍反覆超過 0.045 rad/s，30 秒等待超時，未完成。
- `solver/83911-1x-P9BsHNKN` 將 PhysX 速度求解迭代由 12 提到 48，抬袋檢查仍超時，已還原為 12。NUC 兩台 640 × 360 相機的 CameraInfo 各取 60 筆，中位週期對應 14.88 Hz。後續靜止袋姿檢查由每個物理步一張改為每 1／15 秒一張，保留停穩門檻與 30 秒時限。
- `period/83911-1x-P1uE2kru` 抬袋後 Thor SSH 無法連線，點雲程序失敗，ROS 回覆超時。此回合沒有完成，測試中未變更 NUC。
- `local/83911-1x-Uq9ShsoF` 本地胸鏡備援完成 49 筆影像回覆，送出控制器命令前許可失效，未完成上架。新版在兩臂均未收到新命令時保留制動，下一幀清除過期證據再等候。部分送出及最後一步失效均中止。
- `verified/83911-1x-VnAGmmIB` 第 58 筆腕鏡鎖定右夾爪，58 筆回覆中一筆過期，未放行。重播第 48–58 筆，加入腕鏡地標與預測平移後，第 58 筆只在預測範圍命中，改判停等。未取得立體手位，該筆仍不可放行。
- `repeat/83911-1x-gkbG8nq5` 更新腕鏡後，抬袋檢查第 21–92 筆雙臂各關節的角度變動範圍最大 4.52 × 10⁻⁶ rad，卻有 23 筆右臂瞬時速度逾 0.045 rad/s，30 秒內未通過清場。第 79 筆另有語意否決。沒有進入伸手階段。
- 從 `substep` 起，`hand-route` 每個 120 Hz 控制週期用兩個 1／240 秒的 PhysX 子步，沿用同一命令、累加該週期的接觸衝量。其餘場景保持 120 Hz。保留 100 Hz JTC、相機取樣、停穩速度及等待上限。
- `substep/83911-1x-KtBKH0ZO` 第 32 筆停等、80 筆恢復，第 513 筆後僅看第一指而判斷夾持遺失。空場原始雙指紀錄顯示，搬運開始兩指為 17.12、4.74 mm，末段反向為 4.73、17.14 mm。已同步改為半開度，保留兩指原始值供核對。
- `aperture/83911-1x-9JOv8Ndj` 第 40 筆停等、87 筆恢復。第 559 筆過期，停穩後第 572 筆胸鏡邊緣誤報，舊邏輯鎖定。獨立標籤無手。用已記錄的停穩時間重播第 562–572 筆，新判定為停等。
- `recover/83911-1x-s0JTAbNN` 伸手時第 38 筆停等，軌跡視窗維持 1,189，第 82 筆恢復。632 筆快速回覆中位 158.3 ms，最大 458.6 ms。3 筆過期均未放行。右臂回位，無人手或雙臂碰撞。袋子站穩，袋面偏 11.75°、背板未承重，物理檢查 9／11。胸鏡背景 134／141 筆配準成功，兩個顯示入口對同一輸入的 141 筆輸出相同。沒有成功算出立體手位，這次由雙鏡投影停等。
- 這次推正袋面後兩鏡看不到足夠印花。新版 [Film](film.py) 在 `hand-route` 先等夾爪卸力再取樣。若失敗，沿已走過的抬升路徑降回原觀察高度再量一次。成功才回到原位並依新量測修正，兩次都失敗就不再用推袋前的姿勢橫推。這條放袋後的路徑尚未在實機執行。
- [手框回放](hand_view.py) 在 SAM 影格之間要求單一當前地標框與 250 ms 內的 SAM 影像區塊吻合，僅更新顯示。用 `python3 hardware/retail_grasp/sim3d/hand_audit.py "$run"` 重播 `recover`，腕鏡 IoU ≥ 0.5 從 8／26 提升到 20／26，中位 0.847。胸鏡 29／34，中位 0.609。兩鏡無手影格皆無顯示誤報。實例標籤只用於離線評分。
- `reveal/83911-1x-TbOdRMaJ` 第 40 筆停等、86 筆恢復，604 筆中 3 筆超時，無超時放行。另一顯示程序在搬運中重新啟動，之後語意多次超時，未放袋。
- `retry/83911-1x-4HYbcxna` 第 39 筆停等、87 筆恢復。第 634 筆腕鏡將包裝圖案判成人手，投影命中右手掌而鎖定。實例標籤沒有手。修正後重播第 611–634 筆，第 634 筆同時命中持袋、右掌及雙指，觸發制動等待，沒有直接通過。見 `634-recheck.log`。
- `print/83911-1x-NKZlBvAZ` 在右掌優先的舊判定下，第 413 筆又鎖定。該筆同時投影到兩指和持袋，實例標籤無手。新版明確檢查所有同時命中的部件，任一其他右臂連桿都優先於持袋。若缺地標或輪廓退化，也不適用印花複核。重播第 392–413 筆，最後一筆改為停等，見 `413-recheck.log`。
- `gripper/83911-1x-DA3keKMN` 第 40 筆停等、87 筆恢復，通過搬運與落座。第 761 筆即時 SAM3 的雙鏡遮罩為 tuple，補搜只支援 NPZ 陣列，工作程序例外後 ROS 逾時，未放袋。改為複製成布林陣列。用第 756 筆點圖與第 761 筆當前影像重播，兩種格式的搜尋區域完全相同，當前遮罩已可估姿，RMS 0.552 px，沒有使用第二次搜尋。見 `pair-proof.json`。
- `paired/83911-1x-OeZr59iN` 伸手後停等、恢復並放袋，712 筆中 3 筆逾時，均未放行，無人手接觸。撤爪後印花中心 y = −131.5 mm，空場成功回合為 −155.0 mm。固定推點整袋後包裝翻倒，換角度後第 712 筆胸鏡看見背面，未再橫推。新 `hand-route` 在撤爪後以實測印花中心與袋面法向預估前方 25 mm 的工具中心，將空爪推點的橫移限制在既有放袋命令中心 ±25 mm。下緣推完後恢復該命令中心。第一包的命令中心比計分用的貨架列中心低 10 mm，原始計分沒有變動。這項控制只在 Isaac 試驗。
- [伸手干擾與上架全程影片](https://drive.google.com/file/d/172rfX7Wysuh256Qb7fTmhrAQmqED2Hwl/view) 共 2,299 幀、153.27 秒。42.56 秒制動，45.86 秒續走。RViz 以 5 Hz 回放，左臂初始抬升由規劃重建，隨後使用關節回授。最後的點雲在 137.87 秒，之後保留並標示時間。Drive 與本機檔案 MD5 均為 `3d74a67742f21dc37a7a8e3d27ae2460`。
- **`stroke/83911-1x-qQ4IiRHv`** 使用 `SIM_HAND_SCENARIO=single-reach`，單包上架 11／11 通過。第 33 筆停等至第 77 筆恢復，視窗計數維持 1,189，12 組影像和兩筆語意清場，半開度 10.936–10.940 mm。整輪共 8 次制動恢復，並非只為伸手停止。899 筆快速回覆中位 156.9 ms、最大 552.5 ms，6 筆逾時均未放行，無鎖定，沒有機械臂互撞、人手或其他非預期接觸。胸鏡手框 IoU ≥ 0.5 為 29／34，腕鏡 20／26，未得到可靠立體手位，靠影像停等。182 筆顯示點雲輸出一致，174 筆配準成功。
- 撤爪後袋心 y = −135.4 mm，推點從 −145.0 改到 −125.35 mm。初次抬袋沒有印花解，使用 FK；落座、兩次開爪前檢查、撤爪和推正後均有新印花解。最終偏角 0.024°、後傾 14.05°，袋底與背板各承重 120／120，靜置位移 0 mm。右臂回位最大誤差 0.000045 rad，左臂留在觀察位。這是單次成功，尚未驗證穩定重複率、手部繞行或實機放袋。
- `row/24-1x-Vyctl725` 三包雙鏡 `dual-audit` 第一包背靠間隙估計 6.03 mm，高於 3 mm。第 53 筆的靠背微調在 MoveIt 檢查出右第七軸與持袋模型重疊，未開爪。這和相鄰已上架袋的支撐接觸分開處理。
- `stock/24-1x-5sGtzI2q` 無視覺的三包物理參考。第二包接觸第一包時可繼續開爪、撤爪與整理，之後第二包未站正，無背靠支撐，未放第三包。
- `reference/23-1x-DCOwcvao` 使用文件原列的 seed 23 重跑 [三包物理參考影片](https://drive.google.com/file/d/1wMdxgGlNZscOtckrbUugINGPt2IYtTOc/view)，共 2,501 幀、166.73 秒。三包全過，橫向展差 0.808 mm，第 2 包靠第 1 包，第 3 包靠第 2 包。此 `stock` 測試沒有雙鏡決策或 RViz，不代表三包感知閉環通過。
- `native-print.log` 記錄 `OPENARM_ROUTE=active ./hardware/retail_grasp/rehearse.sh package` 在無網路及 CAN 的原生 ROS 2 假硬體完成一次夾取、放袋和回位。此演練沒有實體接觸及現場的雙鏡放袋核對。
- `controller.log` 與 Isaac 目錄中的 `model/openarm_v10_bimanual_controllers.yaml` 原始設定 SHA-256 相同。NUC 的兩路 CAN 在唯讀取樣期間均無新收發，未取得關節發布或控制器服務，核心紀錄無讀取權限。未部署、啟動控制器或移動實機。

### 驗證範圍

12 月 8–9 日的私有紀錄位於 `~/.local/state/openarm-readiness/isaac-hand-1208/`。以下使用單手、種子 83911，未另註時速度參數為 3。前兩場在接入 JTC 前執行，第 3–5 場使用試驗版 500 Hz 控制器與模擬時間，第 5 場起加入 MediaPipe。第 6 場改用鎖定的 100 Hz 設定。前六場均早於 NativeProjection 接入。第七場起使用非同步流程與 100 Hz 控制器。

| 紀錄 | 曝光時效與實際決策 |
|---|---|
| `native_time/83911-3x-IvptBkRC` | 30 筆曝光年齡 1,013–11,264 ms，全部超過 450 ms，30／30 次 HOLD。 |
| `motion/83911-3x-Hg3ctvgP` | `SIM_HAND_REQUIRE_LIVE_TIMING=0` 只測模擬時間的動作。第 12–25 筆 HOLD，第 26 筆恢復。相同紀錄的 `live_action` 仍為 91／91 次 HOLD。 |
| `controller/83911-3x-K314TKsl` | 早期深伸動作仍記為 `single-reach`，後來命名為 `deep-reach`。8 筆均 PROCEED，訪客手碰到靜止的左夾爪 `openarm_left_right_finger`，PhysX 判定失敗，未完成上架。8／8 筆 `live_action` 為 HOLD。 |
| `full/83911-3x-RmZAv9pp` | 一般單手。第 12–23 筆有未解輪廓進入路徑，第 24–26 筆連續清場，第 26 筆恢復。完成單包上架，PhysX 通過且無人手接觸。最後一筆 `controller_steps` 為 10,852。90 筆都沒有 3D 手框，曝光年齡 955–12,957 ms，90／90 筆 `live_action` 為 HOLD。 |
| `shelf/83911-3x-RFygesgr` | `shelf-reach` 82 筆。胸鏡 24／25、腕鏡 20／20 張可見手影像達 IoU ≥ 0.5。第 10–27 筆有 SAM3 與點圖支持的 3D 手框，17 筆估出速度。胸鏡第 31 筆分裂成 3 框，最佳 IoU 0.273。MediaPipe 立體配對 0 筆。第 7 筆停等、34 筆恢復。其後無人手時腕鏡關節點誤報使路線多次重建，達到重建次數上限，無接觸但未完成。82 筆實際時效全超時。 |
| `native_controllers/83911-3x-RMWojVba` | 100 Hz 雙臂與夾爪控制器。第 30 筆已累積 5,327 步。曝光至決策 1,025–14,058 ms，中位數 1,051 ms。30 筆皆 HOLD，未開始搬運，未測到伸手。 |
| `windows/83911-3x-FFJ5an7C` | 非同步追蹤與軌跡視窗測試。30 筆讀圖至決策耗時 93–138 ms，決策回到 Isaac 時均在 450 ms 內，但袋姿檢查仍為 30／30 次 HOLD，未進入搬運。 |
| `raised/83911-3x-rwNH0aQQ` | `shelf-reach` 嚴格模式。60 筆讀圖至回覆中位 109.5 ms，最大 178.8 ms，全部在 450 ms 內。19 筆 PROCEED、41 筆 HOLD。第 53 筆胸鏡首次出現模擬人手（22 像素），第 56 筆投影檢查觸發停等，第 60 筆因當下持袋投影與手重疊而鎖定。右臂峰值關節速度從 0.387 降至 0.048 rad/s，仍高於 0.045 rad/s 停穩門檻。PhysX 無人手接觸，未完成上架。 |
| `deep_cloud/83911-3x-wuYJp7xc`、`deep_thor/83911-3x-J3zQnYy6` | 兩場均為 3 倍速參數的 `deep-reach` 嚴格測試。袋姿檢查分別 112／112、90／90 筆 HOLD，`hand_cycles=0`，兩場皆未進入深伸，無法評估深伸避讓。 |
| `native_deep/83911-1x-k8PfBst8` | 1× 深伸、Thor 胸鏡更新。58 筆影像回傳中位 110.5 ms，最大 228.7 ms，19 次 PROCEED。第 55 筆進入預計路徑而暫停，第 58 筆與當前持袋投影重疊並鎖定。該時點無接觸，未完成上架。 |
| `latched_deep/83911-1x-KpOq1BTS` | 1× 深伸。延長鎖定後的 PhysX 觀察，第 52 筆停等、第 55 筆鎖定，之後無新增軌跡。人手繼續移動，在 tick 7950 碰到靜止左掌，未完成上架。 |
| `raised_deep/83911-1x-D5lzYALv` | 抬高 J4 的三候選實驗。1× 深伸 71 筆中位 115.1 ms、最大 229.4 ms。第 67 筆停等，第 71 筆投影與持袋重疊鎖定，鎖定後 18 個物理步確認停穩，未再送軌跡，訪客退場且全程無接觸。未完成上架。 |
| `fixed_deep/83911-1x-mUmBST8e` | 固定取景 1× 深伸。62 筆快速回覆中位 108.7 ms、最大 196.7 ms，19 次 PROCEED。第 59 筆停等，第 62 筆因持袋投影重疊鎖定。tick 5069 確認停穩，至 5366 退場，鎖定後無新軌跡、無人手接觸，未完成上架，整體判定失敗。 |

`complete/fixed_deep-parity.json` 比對背景執行緒實際寫出的 11 筆胸鏡更新，11 筆一致、10 筆成功配準。第 62 筆合入同曝光手部後顯示 6,262 點，手框 104 × 170 × 102 mm。快速回覆時間不包含等待背景重建完成的時間。

**點雲比對**　兩次獨立輸出的 `complete/parity-a.json`、`complete/parity-b.json` 使用相同輸入比較兩個顯示入口。實機 RGB-D 存檔產生 37,389 個參考點，兩入口的 `PointCloud2` 宣告欄位及原始點資料完全相同（排除 CDR 填補位元組）。Isaac 的 t0 參考面為 29,424 點。以 `full` 的 90 組胸鏡資料重播，在加入雙鏡手部點之前，兩入口的胸鏡更新面 90／90 筆欄位及點資料一致，其中 73 筆配準成功、17 筆為空。這項比對驗證同一資料的顯示處理，實機與模擬各自的場景與量測仍有差異。

合併同曝光雙鏡資料後，18 筆有手框、11 筆有袋框。第 15 筆胸鏡未配準，雙鏡補入 822 個手部點，顯示框約 59 × 165 × 91 mm。尺寸僅涵蓋當時可見表面。`complete/monitor.log` 記錄 11 次 `RVIZ_MAP` 補發。此處 90 筆逐筆比對採用存檔重播，即時模式會跳過積壓的曝光。

載入 Humble，將 `OPENARM_DESCRIPTION_ROOT` 指向 V10 描述套件，將 `active` 指向實機的 `active-data` 存檔。可用 [check_hand_scene.py](check_hand_scene.py) 比對同一來源經兩個入口輸出的 PointCloud2。計算只涵蓋已寫入的胸鏡點圖，另列出成功配準數量。若要重算歷史回合所有曝光，先在回合副本執行第一行。這會重建副本中的參考檔和點圖。

```bash
python3 hardware/retail_grasp/sim3d/bridge.py "$run" --record --backend thor
python3 hardware/retail_grasp/sim3d/check_hand_scene.py "$run" "$active"
```

用 `python3 hardware/retail_grasp/sim3d/hand_audit.py "$run"` 比對單手回合的實例標籤與實際顯示的 2D 框。每張可見影像計算最高 IoU，漏檢計 0，背景另計誤報。這個指標無法證明三維框的位置誤差。Guard 投影以 `shelf` 影像離線重播時，舊紀錄缺左臂速度與目標欄位，無法證明靜止，第 7 筆左臂投影重疊即鎖定。工作站 `OPENARM_ROUTE=active ./hardware/retail_grasp/rehearse.sh package` 在無網路的假硬體完成單袋取放及回位，僅覆蓋原生流程，未接 Isaac 或實機。

`full` 的停等與恢復由模擬時間驅動，沒有產生繞行路徑。舊批次未通過實際曝光時限驗證。新版 `stroke` 單次伸手停等後上架的結果見上方單包驗證，主動繞行與實機上架仍未驗證。工作站 `complete/verified-suite.log` 記錄 620 項通過、2 項警告，包含[非同步語意、顯示及軌跡訊息測試](test_hand_stream.py)。[離線回歸測試](test_hand_view.py) 5 項通過，涵蓋原生投影鎖定、漏檢時的框與編號、左指掃掠範圍、立體配對穩定條件及影像邊界的未解輪廓。

每筆 `sample-NNN.json` 的 `exposure_age_ms` 新版從模擬讀圖開始量到決策送出前（舊紀錄從讀圖完成起算），物理暫停仍計時。嚴格模式在 Isaac 收到回覆後重查，`summary.json` 的 `observations[].receipt_age_ms` 包含回送時間。搬運軌跡視窗發布前還會再檢查時效及語意否決。控制器動作與停距需另行量測。

## 手部資料與時序路線

`hand-capture` 產生固定雙鏡的 80 組訓練／留出資料。新版 `hand-route` 先由 `observer_paths` 產生 MoveIt 檢查過的左腕候選，再用 `Stock` 搜尋印花視角並抬左臂，才執行單包。腕鏡以剛性安裝及 FK 跟隨左手。SAM3 同曝光的 `human hand`／`snack bag` 提示與 Temporal 幾何接至手部速度、時間掃掠及三筆清場後恢復，作用於近端 carry 與袋姿檢查點。一般移動前景不會直接變成動態障礙。資料切分與 precision／recall 見[研究紀錄](../../../research/object_scene_fusion/README.md#手部角色與時序路線)，表內紅黑袋提示屬前版評分。以下沿用既有私有模型、素材及 Docker，只執行模擬。

```bash
SIM_HAND_RIG=$(./hardware/retail_grasp/sim3d/prepare-hand.sh)
SIM_HAND_RIG="$SIM_HAND_RIG" ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 1 24 hand-capture
SIM_HAND_RIG="$SIM_HAND_RIG" SIM_HAND_SCENARIO=single-reach ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 hand-route
```

首輪 seed 83911 單包 PhysX 通過，105 筆觀察含 40 HOLD／65 PROCEED，第 46 筆恢復，無成功 reroute、無紀錄手／手臂接觸。兩隻模擬手最多同時定位一隻，完整回合壁鐘回覆中位 674.6 ms。推論等待會暫停物理步進，未驗證實機停止延遲。舊 clear 回合的重複 stamp 已改為先實際前進一個 tick 再取像。精簡資料通道的 `83911-3x-4SZnG5c7` 也通過單包、未記錄手部或手臂接觸。第 34 筆 MoveIt 拒絕目標仍撞手的改道，第 46 筆恢復。兩次袋姿平移修正為 4.02、4.35 mm。暖機後處理時間中位 642.3 ms。

可選 `SIM_WRIST_MOUNT` 指向原有 `wrist-mount.json` 的 4×4 hand-to-optical JSON，入口保存原矩陣副本，驗證剛體格式並以 FK 更新相機，不會把名義安裝當作實機標定。本次沿用既有左腕觀察試驗的名義 mount。胸鏡的 4×4 矩陣與 `chest-survey.json` 一致，例子指向左腕矩陣的本機封存副本。

```bash
SIM_WRIST_MOUNT="$HOME/.local/state/openarm-readiness/hand-hardware-20261207/isaac-wrist/83911-3x-cJOalPI0/wrist-mount-input.json" SIM_HAND_RIG="$SIM_HAND_RIG" SIM_HAND_SCENARIO=single-reach ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 hand-route
```

新版 `summary.json.stops` 保存 `hold_tick`、停前 `initial_rad_s`、`settled_tick` 與 `resume_tick`。每 0.1 模擬秒檢查一個窗，停穩要求最後至少 0.05 秒的速度持續不超過 0.045 rad/s，`(settled_tick-hold_tick)/120` 是取樣停臂時間。`single-reach` 只放一隻介入手驗收右腕搬運停臂。`reach` 保留第二隻介入手。兩種介入情境的通過條件均要求停前速度大於門檻、實測停穩後再恢復的完整事件，不能只靠 HOLD 數量判定。這仍是物理模擬時間，不涵蓋壁鐘推論等待。

共用 `HandPipeline` 更新後，固定視角 `83911-3x-sFqUb8QH` 單包 PhysX 通過，105 筆為 40 HOLD／65 PROCEED，全部 105 筆的 `live_action` 在 450 ms 門檻下皆為 HOLD。它沒有新版 `stops` 證據。同一外參的雙手 `reach` 回合 `83911-3x-cJOalPI0` 完成單包，右臂由 0.298 降至 0.041 rad/s 後恢復。但第二隻手碰到左手掌及左指，回合判定失敗。88 筆 `live_action` 均為 HOLD。

單手介入 `83911-3x-h9T9Bc4Z` 通過單包 PhysX 檢查，無手部或手臂接觸。右臂峰值速度由 0.06365 rad/s 降到恢復前的 0.04035 rad/s。第 5324 tick 的人手遮罩與路徑投影重疊且距離未定，觸發停等，5336 tick 通過低速檢查，5432 tick 恢復。物理時間共停等 0.90 秒。全部 75 筆套用實機時限均為 HOLD，這輪無法驗證實機即時停臂。

已保存特徵及獨立 audit 的 CPU 評分可重跑如下，需 NumPy、SciPy、OpenCV，輸出請另取新目錄。`features72`、`separate-sam3` 及 capture 為私有原始資料，本 Git 僅保留[精選數字與 SHA](../../../results/object_scene_fusion/hand-route-study.json)。

```bash
CAPTURE=/run/user/1004/openarm-hands/24-1x-zZuPBumu
EVIDENCE="$HOME/.local/state/openarm-readiness/hand-route-20261207"
PYTHONPATH=hardware/retail_grasp python3 research/object_scene_fusion/shared_feature_study.py score "$CAPTURE" "$HOME/.local/state/openarm-readiness/shared-feature-score-NEW" --features "$EVIDENCE/features72" --teacher "$EVIDENCE/separate-sam3"
```

## 實機雙 RGB 唯讀觀測

從工作區執行以下入口，只訂閱 NUC `openarm-dev`、ROS domain 4 的相機及關節，透過 SSH 別名 `tidybot_openarm` 傳回本機。這項入口不使能、抬臂或送出軌跡。

```bash
./hardware/retail_grasp/openarm-cod-test observe-hands --pairs 8
```

[hand_camera_source](../single/hand_camera_source.py) 在 NUC 時鐘配對胸鏡 `camera1` 與左夾爪後方 D415，後者沿用 `fixed_left` topic 名。訂閱兩路 `/color/image_raw/compressed`、`/color/camera_info` 及 `/joint_states`，不取 RealSense depth。雙鏡允許差 45 ms，曝光與關節配對須差不超過 25 ms。相機序號／publisher 會核對，等待新影像而不累積推論佇列。

[hand_observe](../single/hand_observe.py) 與 Isaac `hand_bridge` 共用 [HandPipeline](hand_pipeline.py)。SAM3 處理同組 RGB，Temporal 的 `features="rgbd"` 是 RGB 推論的點圖介面，需經驗證的光學外參及曝光對齊 q 才會啟動。`--mount FILE --urdf FILE` 須一併提供並通過相機序號、URDF SHA 及標定誤差查核。照片 `10ba233` 已確認實體 D415 固定於左夾爪後方，本次未找到數值 optical mount，`/tf_static` 只有相機內部變換。`observe-hands` 本身仍是唯讀入口，不提供 phase 或 actuator adapter。另一路 active `--hand-stop` 已接下述資格前測及 NUC guard，未通過不能啟動。

12 月 7 日的私有 `~/.local/state/openarm-readiness/hand-hardware-20261207/real-shared`／`observe-final.log` 已取得 8／8 組，雙鏡差 32.51–34.88 ms，暖機後 SAM3 中位 603.4 ms。改用共用的 `snack bag` 提示後，胸鏡 4／8 組有袋遮罩，像素數 28,454–28,502，其餘四組未檢出，沒有完整召回結論。腕鏡朝向空白板，袋遮罩皆零，兩鏡手遮罩皆零。八組無外參與合格的曝光對齊關節，Temporal 未執行，且 age upper bound 834.7–1,255.9 ms 超過 native 450 ms，因此全部 HOLD。前版 `real-shadow-v2` 雖兩種 mask 全零，胸鏡實際有可見袋子，不能解讀成沒有袋或證明淨空。原 JPEG、SHA、overlay 及 `pair-*/decision.json` 留在本機，未加入 Git。

目前 active `--hand-stop` 先用已核實外參綁定的四組實錄做一組暖機、三組計時前測，未處理或任一前測 >450 ms 就在驅動啟動前退出。有合格 q 才共用 `HandPipeline.infer(views, q)`、`update_tracks` 與 `active.hand_forecast.forecast`，3D 手部資料由既有 relay 的 `hand3d` 傳入，右臂取料前開啟 `require_3d`，原投影 veto 持續有效。

本批 `~/.local/state/openarm-readiness/dual1524` 的八組唯讀實拍胸鏡皆見袋、腕鏡朝桌，均無關節資料，SAM 暖機後中位約 1,398 ms。暫停純顯示 GPU 的 A/B 另八組降至約 805 ms，仍超時，隨後恢復顯示，合計十六次胸鏡見袋、未檢出人手且無關節資料；80 對二維 guard 無手，十一組歷史實錄的 GPU 回放亦不合時限。75／290／37 項對應套件測試通過，尚無 3D 實機啟動資格、動作或停距驗收。完整證據與操作限制見[實機偵手資格前測](../README.md#實驗性雙鏡偵手鎖定)。

## 重跑

從使用者工作區根目錄執行，需本機 Docker、NVIDIA GPU、既有 `social-safety-decision-isaac:4.5.0` 和 `laiting-openarm-test:humble` 映像。預設 `local` 推論另使用本機 `openarm-single-temporal:local`，也可選下節的 Thor 後端。以下指令會執行 GPU 與物理模擬。

```bash
export OPENARM_SIM_SITE="$HOME/Desktop/laiting/碩論"
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 withdraw
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 4 83911 clear
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 detour
```

`OPENARM_SIM_SITE` 指向既有素材及場景工作區，使用 `ca52181e93832fe5a5ef59cc50954202ccb74f7e` 對應的研究版本。需要該處 `research/three_bag_imitation/isaac_trial.py`、`src/openarm_sim`、`hardware/isaac_curl`、`results/three_bag_imitation` 的模型及場景輸入。入口將 `isaac_trial.py` SHA-256 固定為 `3fe2c2f8876ddd4b989ce9c39a7afb1df25ecb8b53426fc07fe2b25d280ff6d9`，隔離 PR checkout 本身沒有這份場景研究檔。這是帶有本機素材依賴的重跑入口。

既存 USD 預設取 `$OPENARM_SIM_SITE/outputs/isaac_retail/usd/*/openarm_v10_bimanual.usd`，多份時以 `ISAAC_ROBOT_USD` 指定。示範運動學使用 `DEMO_URDF`，預設為 `$HOME/openarm-demos/20261201-201708-tubt5d21/robot.urdf`。MoveIt 使用 `SIM_URDF`，預設為歷史 18:53 回合 `$HOME/.local/state/openarm-cod-grasp/20261206-185316-ky6OQHgG/active-data/native.urdf`，並讀取同目錄的 `request.json`、`robot.srdf`。模型資產、示範 URDF、場景與歷史回合保持唯讀，規劃使用輸出目錄中的副本。

Temporal 權重、固定版本 runtime 與 V10 mesh 的依賴沿用[單包本機設定](../single/README.md#本機依賴與證據)。`OPENARM_DESCRIPTION_ROOT` 與 `MAST3R_WEIGHTS` 可覆寫其預設素材位置。需要重播實機誤差時另設 `SIM_TRACKING` 指向已有的 `tracking.jsonl`。在 `hand-route` 的 ROS 模式，先接收 JTC 命令，再將封存的 `q-q_ref` 誤差施加到 PhysX 致動器目標。煞車期間凍結擾動的進度，同一搬運的替代路徑沿用已走過的擾動時間。報告分別保存輸入峰值 `replay_error_rad` 和實際施加峰值 `applied_error_rad`。即時搬運與實機共用 [TransitLag](../tracking.py) 和 [Profile](../trajectory_profile.py) 的時序調整，保留原路點及視窗制動。降速事件記在 `tracking_retiming`。完整影像回合使用上一版 [11／11 實驗紀錄](#單包鱈魚香絲驗證12-月-9-日)。

第一個參數僅接受 1、3、4，用於 `approach` 和 `carry` 的名義指令時間。有固定障礙時，放後空手整理袋底與返回的兩段新連接也以 `Profile` 套用此倍率。夾持、下降、釋放、其餘回程和感知等待不隨此參數一起縮短，整個週期沒有三倍或四倍加速結論。`withdraw` 在未來搬運路段插入物體再移走，`clear` 保持空景，`detour` 要求改道並另外通過物理計分。實驗失敗時保留輸出並以非零狀態退出。

## 本機 Isaac 與可選 Thor 推論

`SIM_TEMPORAL_BACKEND` 接受 `local` 或 `thor`，預設 `local`。選 Thor 時，Isaac、MoveIt、視角選擇、幾何場景處理及 RViz 全留在本機，只把 Temporal 模型推論送到 SSH 別名 `thor`。本機照常執行 Isaac 並負責渲染。

```bash
SIM_TEMPORAL_BACKEND=thor SIM_RVIZ=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 1 24 integrated
```

本機先核對固定版本的 MASt3R 原始碼與 runtime。每次啟動建立一個 `/tmp/openarm-temporal-XXXXXXXX` 暫存目錄，一次傳送程式／runtime、相機校準及 t0 `scan.npz` 資料包。後續只經同一 SSH stdin 傳帶曝光時戳的胸鏡 JPEG，回傳點圖及 Temporal 類別。關節、MoveIt 場景與獨立 audit 深度不送入遠端模型。

Thor 使用既有 `openarm-temporal-mast3r:thin-chest` 映像、`--runtime nvidia`、`--network none` 及唯讀掛載。啟動前核對其既有 `MAST3R_WEIGHTS` 與本機 manifest 的 backbone SHA，結束後清理這次暫存目錄。SSH 使用 `-T -x -o BatchMode=yes`，不連接實機或 ROS 馬達 graph。

已完成七筆相同封存 Isaac 曝光的 smoke，證據在本批私有索引的 `thor/thor-vase-evidence.json`。t0 深度、內外參及曝光時戳一致，含 SSH 的逐幀往返中位數 307.1 ms，範圍 283.0–322.4 ms，模型推論中位數 297.4 ms。計時從每張 RGB 送出開始。七筆點圖送本機 MoveIt 後，前兩筆 reroute、後五筆 proceed，每筆保留相同兩個碰撞盒。

本機用同七張圖重測，逐幀送出到回傳中位數 356.3 ms。兩次測量分開執行，均不含 MoveIt 或動作執行。另以本機與 Thor 分別跑相同的 seed 83911、3 倍 `clear` 單包閉環。兩次均完成抬起與部分搬運，之後估計占用和手爪／持袋相交，無可行連接而 HOLD。Seed 24 的三包 PhysX 通過，Temporal 權限為 MONITOR。

## 三包與連續腕鏡顯示

```bash
SIM_RVIZ=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 1 24 integrated
```

已保存一次 seed 24 的完整 RViz 重播，可用以下指令查看同時間的兩個 RGB 影像、點雲、路線及機器人姿勢。

```bash
./hardware/retail_grasp/sim3d/rviz.sh "$HOME/.local/state/openarm-readiness/integrated-stock-20261207-1110/seed24-rviz-replay"
```

同一個 Isaac process 先抬左腕觀察，再執行繼承的三包研究流程。`active.worker` 初始化最多三條左腕候選，至少兩條可行才執行。逐一走候選及返回，以印花配對分數選視角，最後留在選中的抬腕位。每 120 個模擬 tick 重算印花分數。各包的 `approach`、`carry`、`return_wrist` 前先停穩右臂，以其實測起姿複驗整條即將執行的右臂曲線。當前視角可用就保留，幾何不通或印花分數低於 `max(8, selected_score×0.5)` 時重找左腕候選，無候選即停止。

觀察臂使用另一個 `--network none` Humble／MoveIt 容器，只載入機體、貨架等既有幾何與持袋模型，與累積 Temporal 占用的監看規劃器分開。每個候選都固定左臂驗即將執行的完整右臂樣本，再驗左臂到該候選的連接。右臂曲線由 401 個樣本起逐次加密，限制相鄰樣本每軸不超過 0.010 rad，最多 15,000 個，超限拒絕。這項檢查可排除取樣曲線中的兩臂幾何衝突，沒有賦予三包流程 Temporal 障礙控制權限。

`wrist-mount.json` 保存模擬名義姿勢建立的剛性相機安裝變換，之後以 `T_BC(q)=T_BH(q)T_HC` 隨左腕更新相機。鏡頭不會獨立飛到另一處，這個模擬 mount 並非本次實體標定結果。

每 24 個 120 Hz 模擬 tick 保存一次胸鏡／腕鏡 JPEG、`wrist_pose` 與同 tick 關節回授至 `frames/` 和 `telemetry.jsonl`，相當於每 0.2 模擬秒。RViz 發布最新可用影像與機器人姿態，牆鐘頻率受渲染及負載影響。這條影像流與較稀疏的 `sample-NNN` 模型探測分開，探測最多一筆待處理。

**`integrated` 的 Temporal 決策僅為 MONITOR。** 模型判定 HOLD 不會停止三包研究流程，三包放置部分仍使用模擬袋姿，尚未完成 RGB-only 或避障控制整合。一般監看非同步進行，各段觀察臂預檢則等待前筆推論完成及新規劃回覆，模擬物理步進會暫停，沒有牆鐘即時控制結論。印花分數只評估模板特徵可見性，尚未識別物件類別、完整三維速度或物件關係。認知融合的實測與提案見[物件場景融合稽核](../../../research/object_scene_fusion/README.md)。

```mermaid
flowchart LR
  subgraph ISAAC["Local Isaac Sim 4.5 process / network none"]
    WRIST["stock_scene.Stock / rigid hand camera mount / print-score view selection"]
    TRIAL["Inherited three-pouch study / retain raised wrist / simulation-pose placement inputs"]
    STREAM["frames/*.npz + telemetry.jsonl / chest and wrist JPEG + same-tick joints"]
    WRIST -->|"Print-score selection / retain selected raised view"| TRIAL
    TRIAL -->|"Every 24 simulation ticks"| STREAM
  end
  subgraph WS["Local workstation"]
    BRIDGE["sim3d/bridge.py / local scene processing / MONITOR only"]
    PLAN["Humble container / active.worker + MoveIt / domain 191 / execution disabled"]
    OBS["Independent Humble container / active.worker + MoveIt / loopback domain 191 / fixture-only observer geometry"]
    LOCAL["Default local Temporal GPU container"]
    VIEW["rviz_view.py / locked loopback domain 198-203"]
    RV["Local RViz / chest + wrist + cloud + routes + boxes + telemetry / URDF + TF"]
    BRIDGE <-->|"JSON request_id / view, connect, validate, refine"| PLAN
    BRIDGE <-->|"Observer JSON request_id / sampled full right path / validate + left connect"| OBS
    BRIDGE -->|"left-views.json / collision-checked candidates"| WRIST
    TRIAL -->|"Sparse asynchronous sample probes / no actuation authority"| BRIDGE
    TRIAL -->|"Before approach, carry, return_wrist / measured q + dense right path + observer_request"| BRIDGE
    BRIDGE <-->|"local backend / t0 then stamped chest JPEGs / pointmap + labels"| LOCAL
    BRIDGE -->|"Archived pointmap and MONITOR result"| VIEW
    STREAM -->|"Latest same-tick images and pose / separate from planning exposures"| VIEW
    VIEW -->|"ROS 2 visualization only / no controller topics"| RV
  end
  subgraph THOR["Optional SSH alias thor / ARM64 GPU"]
    STAGE["One temporary vendor + runtime + calibration + t0 bundle / cleanup on exit"]
    REMOTE["openarm-temporal-mast3r:thin-chest / runtime nvidia / network none / backbone SHA check"]
    STAGE -->|"Read-only mounts / no live depth"| REMOTE
  end
  BRIDGE -->|"thor backend / one bootstrap bundle"| STAGE
  BRIDGE <-->|"SSH stdin/stdout / stamped chest JPEGs and pointmap + labels"| REMOTE
```

## 新情境與三包參考

`handoff` 是腳本人手搬杯干擾，先取下 LibHand rig。它依序伸手、合指、抬杯、穿過工作走廊、放低、張手及離開。手與杯都由運動學腳本定位，杯是碰撞啟用的固定圓柱代理，沒有以指力真正夾起物體。`human_actions`、指定取樣時刻及接觸紀錄獨立計分，不提供給控制器當輸入。

```bash
SIM_HAND_RIG=$(./hardware/retail_grasp/sim3d/prepare-hand.sh)
SIM_HAND_RIG="$SIM_HAND_RIG" SIM_HAND_SEMANTICS=1 SIM_RVIZ=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 handoff
SIM_RVIZ=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 vase
ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 1 23 stock
```

目前 `vase` 把固定圓柱瓶身與瓶頸放在跨出走廊的側架上，先呈現在 t0 感知中，將靜態場景納入後續規劃。通過條件另要求至少一次持袋改道及獨立 PhysX 計分。新的搬杯、花瓶情境尚未全部通過，重跑按序執行，避免多個 Isaac 與模型容器同時占滿 GPU。

`stock` 以 1 倍執行固定版本的原三包 PhysX 參考，使用 `seam`／`adaptive` 策略及原物理計分。它直接跑三包原場景，不接單包 RGB-only、Temporal 障礙控制或其 RViz bridge。原始 seed 23 參考與新 wrapper 都有各自的 3／3 通過紀錄，結果仍限該條獨立參考。

輸出預設在 `$OPENARM_SIM_SITE/outputs/temporal-control`，可用 `SIM_OUTPUT_ROOT` 改位置。`SIM_RVIZ=1` 為有 Temporal bridge 的情境開啟下節查看器，包含 `integrated`，獨立 `stock` 不會自動開這條顯示。

## 運動架構

單包 Isaac 路由採用 `three-bag-bc.npz` 的 indexed 示教策略。高斯 RBF 以動作相位輸出七軸關節參考，並以取料和貨架端點修正。接觸階段用受限 IK，進場與搬運用 `trajectory_profile.Profile` 做五次多項式時間化。搬運期間把 Temporal MASt3R 的場景送 MoveIt，候選路線被擋時從當下量測角度嘗試 RRTConnect 後重新驗碰。Isaac 最後以關節位置目標交由 PhysX 執行。原生 `active` 由示教路點、IK、MoveIt 與 ROS 2 JointTrajectoryController 短段回授執行。

## 介面與判定

```mermaid
flowchart LR
  subgraph WS["Workstation / private outputs/temporal-control"]
    RUN["sim3d/run.sh / OPENARM_SIM_SITE"]
    HOST["sim3d/bridge.py / capture hash + simulation clock"]
    WORLD["active.metric.World / supported rays + retained local boxes / three clear observations"]
    SNAP["world-NNN.json / save valid scene before evaluation"]
    REPLAY["hand_demo.py + safety_replay.py / archived geometry renderer"]
    MP4["Offline replay MP4 / no RViz runtime"]
    VIEW["rviz.sh + rviz_view.py / ROS 2 Humble / loopback domain 198-203 / flock"]
    RVIZ["decision.rviz / RViz runtime / file-follow or replay"]
    CONTROL["active.temporal_control.evaluate / proceed, hold, reroute"]
    HAND["interaction.HandDetector / host CPU / search_all=True / full image + 3 crops"]
    HOI["Archived HOI-DETR JSON / input SHA / processed frames only"]
    VETO["hand_evidence / hand vs projected gripper and pouch route / HOLD veto"]
    OUT["summary.json / seed report / bridge.log / world and sample records"]
    subgraph ISAAC["Isaac Sim 4.5 container / network none"]
      SCENE["Pinned single-pouch scene / existing USD + demo URDF / optional static vase"]
      STOCK["Pinned three-pouch PhysX reference / 1x seam + adaptive / no Temporal"]
      RIG["visitor.py / LibHand skin + finger proxies / optional scripted cup"]
      RIG -->|"Scripted pose on physics ticks / render and independent contacts"| SCENE
      GATE["sim3d.sensor.Gate / measured q + remaining checked profile"]
      PHYS["PhysX / independent contacts + support + stability scoring"]
      PRINT["pouch_rgb.ShelfPrint / SIFT + PnP / calibrated band template"]
      FILM["film.py / accepted RGB pose or template fallback"]
      SCENE -->|"Postrelease settled chest + fixed side RGB / render only"| PRINT
      PRINT -->|"Pose estimate or rejection / placement_inspections"| FILM
      FILM -->|"Estimated film geometry / no scoring truth"| SCENE
      SCENE --> GATE
      SCENE --> PHYS
    end
    subgraph GPU["Default local Temporal GPU container / network none / RTX 4060 Ti"]
      NET["temporal_stream.py / thin chest decoder + frozen MASt3R"]
    end
    subgraph PLAN["Humble planning container / network none / localhost domain 191"]
      SERVICE["sim3d/plan_service.py / active.client"]
      WORKER["sim3d.plan_worker / active.worker.route / planning only"]
      MOVEIT["MoveIt move_group"]
      SERVICE <-->|"JSON request_id / temporal_scene + validate, refine, connect"| WORKER
      WORKER -->|"/apply_planning_scene / temporal_workspace"| MOVEIT
      WORKER <-->|"/check_state_validity / /plan_kinematic_path"| MOVEIT
    end
    RUN -->|"Single-pouch modes / read-only assets / separate output"| SCENE
    RUN -->|"stock mode / original three-pouch reference"| STOCK
    STOCK -->|"Independent 3-bag report / row_y_spread_m"| OUT
    GATE -->|"anchor.npz / t0 RGB-D + camera pose + K"| HOST
    GATE -->|"sample-NNN.npz / RGB only + q + tick + remaining path"| HOST
    HOST -->|"Default local backend / t0 anchor then stamped chest JPEGs"| NET
    NET -->|"TEMPORAL_REFERENCE / TEMPORAL_LIVE / optical Z + temporal labels"| HOST
    HOST -->|"Exposure-aligned joints / base-frame pointmap"| WORLD
    HOST -->|"Same chest RGB + sequence / --hand only / no side-camera input"| HAND
    HAND -->|"Union of overlapping 2D boxes / no cross-crop NMS / no depth"| VETO
    HOI -->|"Optional same-image hand boxes and relations"| VETO
    WORLD -->|"Registered metric boxes"| VETO
    HOST -->|"Camera calibration + q + remaining route projections"| VETO
    VETO -->|"Semantic HOLD only / never synthesize collision depth"| CONTROL
    WORLD -->|"temporal_scene / boxes_mm + retained_box_count + clear_count"| SNAP
    SNAP -->|"Same scene used for validate, refine, connect"| CONTROL
    CONTROL <-->|"JSON / same capture + current q + complete candidate curve"| SERVICE
    CONTROL -->|"sample-NNN.json / same seq and tick"| GATE
    GATE -->|"Checked replacement curve or held target / simulation only"| PHYS
    PHYS -->|"Independent contact and placement score"| OUT
    HOST -->|"World estimates / decisions / timing"| OUT
    OUT -->|"Same sequence pointmap + scene boxes + q/path + phase ticks"| REPLAY
    PHYS -->|"Archived Isaac footage / no new control"| REPLAY
    REPLAY -->|"Chest image + geometry + numeric box dimensions"| MP4
    OUT -->|"anchor + model + same-exposure samples, maps and scenes / optional telemetry"| VIEW
    VIEW -->|"/openarm_sim/{cloud,reference,camera,wrist,routes,obstacles,status,executed}"| RVIZ
    VIEW -->|"/robot_description / /tf / no controller topics"| RVIZ
  end
  subgraph THOR["Optional Thor inference / SSH / no ROS control"]
    TNET["openarm-temporal-mast3r:thin-chest / runtime nvidia / network none / SHA-checked backbone"]
  end
  HOST <-->|"thor backend / one t0 bootstrap then stamped JPEGs / pointmaps + labels"| TNET
```

只有初始化讀一次單胸深度，後續使用同一固定胸鏡的相鄰 RGB。t0 深度錨定初始尺度，後續點圖再對 t0 靜態支撐區求尺度一致性，沒有重新取深度。使用曝光配對關節的 FK 與 V10 凸碰撞包絡剔除本體點，保留 6 mm 模型帶。新分組區分手臂、已夾袋、已登記放好袋與遮蔽，這些點不建立前景障礙，遮住先前障礙時保留未知。袋體仍保留在 MoveIt 的攜袋或已放袋碰撞模型，點圖顯示也可保留已知袋表面，這是幾何分組。這份自訂實作的概念參考 [MoveIt Humble self-filter 教學](https://moveit.picknik.ai/humble/doc/examples/perception_pipeline/perception_pipeline_tutorial.html)，本入口透過 JSON 幾何更新 MoveIt。

`World` 以 12.5 mm 格點聚合前景，Temporal 類別只輔助有幾何支持的稀疏格點。只將成群且有幾何支持的占用記在原相機射線上，保留當時深度及不確定度。每條舊射線須三筆不同時戳的可見清除證據才解除，影像間隔超過一秒會重設連續計數。相機須能看到比舊占用更遠的位置，且該段射線未被手臂或袋遮住。

尚未取得三筆證據或已被遮住的舊占用，以局部保守盒放入 `boxes_mm`，記錄 `retained_box_count` 與 `previous_unknown`，由 MoveIt 檢查路線是否相交。遮擋本身不再令整個工作區全域停止，局部盒仍受碰撞檢查。`covered=false` 只表示未知已由明確盒表示，不能讀成全區已清空。已成功生成的每筆 `world-NNN.json` 在路線評估前保存，後續 HOLD 也可核對當時幾何。

局部低頻偏差補償只選擇前景，保持點圖座標。同批 60 張靜止實拍保存點圖的路線重疊由 60／60 降至 0／60，沒有提供人手召回證據。觀測不足、尺度不穩或來源不符仍停止。`temporal_workspace` 只替換本組幾何，保留 t0 固定小物、貨架、袋體及碰撞矩陣。

Temporal 感知與重規劃接在 `carry`，有固定障礙時也檢查放後空手整理袋底與返回。`approach` 採預設肩部弧線並加速，取料與下放沿用場景既有控制。t0 沒有可靠支撐的未知影格區，不具完整新物偵測保證。

`evaluate` 先驗當下實測姿態及完整候選曲線。持袋時用 `refine`，空手時用 `connect` 求同一終點的新連接，替代曲線須再次 `validate` 密檢。放袋後先沿退爪方向離開袋面再轉腕，有固定障礙時再檢查空手整理袋底與返回，避免沿用持袋曲線。終點仍受阻或找不到完整路徑時保持停止。Isaac 控制門在兩次連續改道結果且右臂停穩後才接續，最多三次換路，清場也有觀察上限。

規劃容器沿用 `active.client` 與 `active.worker`，實際 ROS graph 為 localhost domain 191。MoveIt server 的 `allow_trajectory_execution=false`，並停用 MoveGroupMoveAction、MoveGroupExecuteTrajectoryAction，沒有 CAN、硬體控制器或實機指令。物理模擬靠本地目標函式前進。

既有單包路由的 `Gate.observe` 等 GPU 與 MoveIt 回覆時不推進 Isaac 物理步數，觀測新鮮度的 450 ms 上限使用同一模擬 tick 時鐘。新 `dual-audit` 的年齡檢查另見下方[目前雙鏡診斷](#目前雙鏡診斷)，會累計真實耗時。命令倍率、模擬耗時及牆鐘推論延遲必須分開閱讀。這項同步實驗沒有量測真實運行中的停止距離或人手即時避讓。

## 活動人手試驗

先沿用前述 `OPENARM_SIM_SITE`，準備骨架快取後執行。準備腳本可能下載 LibHand 壓縮檔及本機轉換工具，使用既有工作區的 `fetch_libhand_asset.py`，不需要啟動實機。

```bash
SIM_HAND_RIG=$(./hardware/retail_grasp/sim3d/prepare-hand.sh)
SIM_HAND_RIG="$SIM_HAND_RIG" SIM_HAND_SEMANTICS=1 ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 hand
```

動畫使用 Marin Šarić 的 LibHand 0.9，CC-BY-3.0，保留既有素材授權及來源紀錄。壓縮檔 SHA-256 固定為 `dad21d2cf170652368bacd584422fe5b4d52f349c6f411d2b546904bfd25d671`，由原始骨架的 15 個指關節與 skin 生成九組姿態並插值。碰撞採逐指膠囊代理，沒有真實手部力學或受傷風險模型。手的真值姿態及伸入時程只供動畫與獨立計分。

`SIM_HAND_SEMANTICS=1` 在模擬 bridge 共用既有 CPU MediaPipe，`--hand` 明確使用 `HandDetector(search_all=True)`，與 Temporal 處理同一張胸鏡 RGB。整張找到手後仍搜尋原有三個裁切區，保留框聯集而不新增跨裁切 box NMS，原有旋轉內 mask 去重維持。重疊框可能來自接觸第二手，也可能是局部或重複框，不能以框數當手數。若任一框與剩餘夾爪／持袋路線投影重疊，結果改為 HOLD。2D 框不轉成碰撞深度，3D 禁區仍由點圖建立。側鏡尚未接入這條輸入，語意閘也未接入原生 `ControlFeed`，`--hoi` 行為不變。

[固定真人影像比較](../../../research/object_scene_fusion/README.md#真人介入資料)已完成三個 profile 的 63 次離線推論。完整裁切搜尋找回第 813 幀右下方接觸手框，但任一手命中仍為 10／12，第 340／380 幀仍漏，兩張胸鏡盲區仍無偵測。新增回歸後 sim3d 共 10 項測試通過。這是局部搜尋修正，沒有完整真人手 mask 或雙鏡三維避障驗收，CPU 推論時間也不是控制停止時間。

HOI-DETR 即時 checkpoint 未執行。`SIM_HOI_RESULTS` 可指定官方格式 JSON，另需同名 `.rgb-sha256.json` 核對輸入 JPEG。adapter 保留 hand／firstobject／secondobject 及關聯，`processed=false` 跳幀不算新的 HOI 觀測，原本的新鮮 Temporal RGB 與它分開處理。

手部統計以指定取樣時刻的系統判停計算，部分 HOLD 來自尺度或未知狀態，不能當作手部辨識召回率。`hand-film` 三次伸入後曾恢復搬運，最後仍停住，未完成取放。私有示範為 `~/.local/state/openarm-readiness/hand-study-20261206/demo/OpenArm-活動人手.mp4`，已核對 31.134 秒、15 fps、1200×600，播放時間不等於推論牆鐘時間。

下一步先比較可遮擋視角增益及手／手中物／已放物的角色特化，候選見 [2606.17384](https://arxiv.org/abs/2606.17384)、[2611.31705](https://arxiv.org/abs/2611.31705)、[BAVO-Bench](https://hcplab-sysu.github.io/BAVO-Bench/) 與 [VoxWAM](https://yanty123.github.io/voxwam/)。後續延遲評估必須讓物理步進持續，量測從曝光、判停到停止距離的整段反應。

## 原生路由的選用介面

原生模擬演練使用同一 `MetricLane` 與 worker，命令如下。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route active --payload package --temporal-3d
```

硬體恢復後的實機候選為 `run --route active --payload package --verify-led --temporal-3d`，完整現場順序見 [active 操作](../active/README.md#終端指令與現場順序)。此模式維持 CPU 主迴圈及正常速度，原有腕鏡、袋面註冊、夾持、test pause 與人工碼保留。尚未在實體驗證。

原生 `temporal_context` 將 capture、目前袋框及已放袋框送回工作站的 `ControlFeed`。本機 active RViz service 以同一推論結果產生 `control-scene.json`，由既有 operator stdin 經 SSH、host Docker 傳送 `TEMPORAL` JSON，原生檢查 context、capture、曝光時鐘及不超過 450 ms 的資料年齡。地圖封包不續傳人員 heartbeat。推論服務關閉或重啟造成資料中斷時會停止續發，舊占用須三筆獨立清除證據，遮蔽期間保留局部盒，停穩及重規劃通過後才能接續，終點仍被擋住便持續停止。完整主機與介面圖在 active 文件。

原生 GenericSystem 合成盒注入與 Isaac 的 GPU 影像閉環各自驗證，現有證據尚未串起實拍影像、完整 SSH 傳輸及實體控制。模型袋框可能遮住同位置的其他物體，單胸未知區及尺度誤差仍存在，不能據此承諾人員防護。

## 袋模型與物理計分

`film-prior.json` 是另一次 1 倍、seed 83911 校準取得的七段袋形範本。持袋時以實測關節 FK 和已知取料位套用範本。新 `pouch_rgb.ShelfPrint` 只在放開後、退爪及整理袋緣的停穩檢查點，以胸鏡和固定左側相機 RGB 做 SIFT 配對及 PnP，使用已校準印花三維範本。此單包放後分支的左側相機固定，與 `integrated` 的動腕觀察分開，沒有以這段 PnP 控制三包流程。

PnP 需足夠且跨袋面的內點、重投影及先驗位姿門檻，兩鏡都有解時再檢查一致性。接受後只修正範本整體位姿，失敗沿用校準袋形或上一個放後估計，沒有恢復完整柔性形變。若修正進入未校準的放後分支，以上一個放後估計圈 ROI 並重新讀 RGB，沒有可用估計則拒絕。`placement_inspections` 保存階段、tick、`accepted`，成功才另記內點數、重投影誤差及相機。掃描僅使用 RGB。Isaac 4.5 靜止網格以微量渲染更新刷新兩個緩衝後再取像，碰撞體與控制輸入不受這項渲染操作影響。

此分支另需唯讀場景目錄中的 `visual_pouch.py`／印花範本依賴。控制不讀評分時的即時袋體真值，`teach` 模式使用真值收集離線範本，與正式試驗分開。可用 `ACCEPT_EULA=Y ./hardware/retail_grasp/sim3d/run.sh 3 83911 baseline` 單獨測這段放置估計，該模式沒有 Temporal 障礙閉環。

PhysX 另用袋體真值檢查提袋、夾持、朝向、底緣、架面及背板承重、穩定性、意外接觸與回位。`summary.json.physics_passed` 是單包適用條件的總判定，原 `seed-83911.json` 保留研究原本的三包供料條件。即使袋子擺正，與測試物碰撞仍會令整體失敗。範本校準與主要成功案例使用相同 seed，換初始條件的失敗必須一起看。

## ROS 2 Humble RViz

這是實際 ROS 2 RViz runtime。先設定前述素材位置，再指定有 `anchor.npz`、`model/` 及逐筆 sample／pointmap／world 檔的單包目錄。

```bash
CACHED_DIR="$OPENARM_SIM_SITE/outputs/temporal-control/83911-3x-nhfeDsua"
./hardware/retail_grasp/sim3d/rviz.sh "$CACHED_DIR" --sample 1
./hardware/retail_grasp/sim3d/rviz.sh "$CACHED_DIR" --follow
```

`--sample 1` 固定一個已保存曝光，`--follow` 跟讀仍在產生的新檔，省略兩者則按模擬 tick 重播。啟動模擬時設定 `SIM_RVIZ=1` 可自動 follow，查看器沒有連接實體馬達 graph。此入口用本機 Humble，`flock` 從 loopback domains 198–203 選一個空閒 graph，避免多個存檔與 live 視窗混接。可用 `OPENARM_RVIZ_DOMAIN` 指定單一 domain，與原生 active 顯示的 domain 188 分開。

點雲及 t0 背景為 `/openarm_sim/cloud`、`/openarm_sim/reference`，RGB 為 `/openarm_sim/camera`，模型及姿態用 `/robot_description`、`/tf`。`/openarm_sim/routes` 將灰色名義參考、紅色受阻候選、青色改道及綠色已驗候選分開，`/openarm_sim/obstacles` 用橘框標每個模型盒的 X/Y/Z 毫米尺寸，`/openarm_sim/status` 標曝光與決策。紫線 `/openarm_sim/executed` 僅在有 `telemetry.jsonl` 且非單 sample 模式時顯示，來自模擬關節回授，並非實機軌跡。舊檔缺少 `carry-nominal.npz` 時，灰線以首筆候選作參照。

`integrated` 的 `/openarm_sim/camera` 與新增 `/openarm_sim/wrist` 使用連續 JPEG 流，影像列出包號、階段、模擬時間與最近監看序號，不等模型回覆才更新。機器人 TF、左腕青線及右手紫線來自同批 telemetry，單張 sample 檢視仍固定該次曝光。

以下 `/openarm_sim/reference` 與地圖稽核說明適用於使用 `map_audit.py` 的場景。`hand-route` 的顯示接線見[ROS 2 上架與手部追蹤](#ros-2-上架與手部追蹤)。

顯示每條像素射線只保留一個表面。像素與其鄰域仍匹配 t0 時使用 t0 實測面。RGB 有變化的較近前景仍顯示。未確認的新模型點落在 t0 已量到深度後方超過 45 mm 時隱藏。`/openarm_sim/reference` 預設關閉，避免背景和估計面重疊。這是 `map_audit.py` 的顯示處理，沒有改寫原模型點圖或 MoveIt 碰撞盒。

可選的 `/openarm_sim/audit` 讀取獨立 Isaac 色彩對齊量測深度，來源存於 `$out/audit/sample-NNN.npz`，預設隱藏。它僅用來核對顯示誤差，不輸入模型、場景估計或 planner。重用 t0 面與隱藏不確定點不能當作全域深度準確度或人員防護證據。

配準失敗時保留最近一筆有效點圖或 t0 背景，明示 `LAST CLOUD`／`scale unavailable`，不能把舊圖或空盒當新清場證據。盒尺寸來自規劃包絡，沒有物體實測精度保證。RViz 子程序清除繼承的 `QT_QPA_PLATFORM_PLUGIN_PATH` 與 `QT_QPA_FONTDIR`，避免 OpenCV Qt 外掛與系統 RViz 衝突。

## 存檔幾何重播

`hand_demo.py` 依同一決策序號讀取 `sample-NNN.npz`、`sample-NNN-map.json`、`world-NNN.json` 與摘要。右側畫出存檔點圖、當時 MoveIt 障礙盒及最大盒的 X/Y/Z 毫米尺寸，配合幾何 TCP 候選與抽樣手／袋掃掠，左側保留 Isaac 畫面和胸鏡影格。這是離線重播，沒有啟動 RViz runtime，候選線也不能當作實體已走過的軌跡。缺少舊版場景快照時標未知。

```bash
SIM_RUN_DIR="$OPENARM_SIM_SITE/outputs/temporal-control/83911-3x-cHTmDmTu"
python3 hardware/retail_grasp/sim3d/hand_demo.py "$SIM_RUN_DIR" "$SIM_RUN_DIR/decision-replay.mp4"
```

需本機 OpenCV、SciPy、ffmpeg 與前述 V10 mesh。輸入唯讀，MP4 為另存的衍生檔，沒有 GPU 重推論或控制指令。RGB 放置成功回合的私有證據影片為 `~/.local/state/openarm-readiness/placement-recovery-20261206-2154/OpenArm-三維決策與RGB擺放.mp4`，逐一呈現當時的判定與袋面量測。

## 目前雙鏡診斷

`dual-audit` 現在並行使用 Thor `StereoPair`、Thor `TemporalPair` 與本機隔離 `SemanticPair`，沿用原曝光 JPEG、K、FK 相機姿態、stamp 與 q16。這條路線沒有用 `SIM_TEMPORAL_BACKEND` 切換模型，也沒有接到實體 NUC。完整英文三 worker 資料流與數字見[研究紀錄](../../../research/object_scene_fusion/README.md#雙鏡感知診斷批次)及[精選 JSON](../../../results/object_scene_fusion/dual-perception-diagnostics.json)。

MASt3R descriptors／已知姿態三角化提供量測支持，接回的真正 RGB Temporal joint head 維持 geometry_memory 與 learned_memory。head SHA 為 `5cd7d82fd3ae0bc7058c99d88e7f47119803eee22cf3b75305e87ad1f01f5670`，`OPENARM_TEMPORAL_RGB_HEAD` 預設取 `$OPENARM_SIM_SITE/openarm-temporal-mast3r/weights/mast3r_joint_rgb.pt`。q16 順序為左七軸、右七軸、右指、左指。`sample-*-temporal.npz` 保存 geometry／classes／probability／evidence／K／T，sample JSON 另記 memory sequence 與 head SHA。

只有 positive voxel 包含本幀校準 foreign cell 中心時，才 union 擴張該群組碰撞盒，直接進 `scene.boxes_mm → evaluate`，原幾何保留、盒數不增，無支持的預測仍 UNKNOWN。原 strict coverage／age gate 仍須驗證。真 Thor 兩筆 smoke 成功且重複曝光被拒絕，CPU true_shape 與原 runtime 兩筆六 array 完全一致。另以合成 classes 的真 MoveIt／FCL 反例驗證新包絡觸發碰撞，這不是感知精度或閉環驗收。10 recurrent／10 cold 開發重播同時切換兩種 memory，不能歸因單 decoder，兩模式仍有 ghost。

第 128 筆雙鏡負對照為原始 737 點、空白胸鏡或腕鏡各 0 點，這只驗證輸入依賴。模型曝光板以 JPEG SHA、stamp、tick 及 worker receipts 綁定 `/openarm_sim/model_chest`、`/openarm_sim/model_wrist`，第五輪 X95 動態雙輸入已觀察並保存私有錄影。新版成功 decoder 輸出另顯示 memory REUSED／RESET 與 head SHA，不能把第五輪影片當作當時已接 head 的證據。

SAM3 每相機共用一次 embedding，固定查 `human hand`、`human arm`、`person`。原 hand-only 輸出保留，`human_mask` 為三者聯集，部分失敗即 HOLD。第 145／813 幀雙鏡四個 view 的實際推論與原結果逐位元相同，38-view CPU 回放亦通過，沒有完整人體像素召回結論。人類優先於機體／持袋分類，任一相機被 FK 機體遮蔽的點維持 UNKNOWN，不當作橘色外來物，也不能據此清場。

新增 `known_objects` 以成功的 released RGB fits 記錄三包 ID、姿態、source tick 與 RGB hash，已放袋保留成藍色世界碰撞盒。持袋 filter margin 為 6 mm，人類證據仍優先。`after_opening` 在重新觀測前解除 loaded。156 筆事後回放的第 128 筆前景由 56 降至 0，仍留 33 個匿名舊盒；第 141 筆解除 loaded 後前景為 134。不能以減少橘點當成碰撞物消失或淨空，完整歸因與回放限制見研究紀錄。

第六輪新增 `released_fk_prior`，以先前成功的持袋 RGB 量測及開爪時 FK 暫保留碰撞物，之後才以新的 released RGB fit 更新，先驗不算站穩量測。這與 head 在同一輪變更，整輪差異不能單獨歸因 head。

新時間檢查累計真實排隊、推論與規劃耗時，物理步進暫停也不會使舊影像變新，規劃後逾 450 ms 仍 HOLD。稀疏配對之間的未知空間仍被 `scene_command` 拒絕。10 張 held-out 診斷中，DA3／DensePair 的 7 張品質通過樣本全部仍有 raw false-free，排除機體後 5／7 張仍有錯誤淨空，最深約 245 mm。SGBM 覆蓋只有 0–11.8% 且有離群，兩條都沒有接入放行。

| 回合 | 結果與範圍 |
|---|---|
| `24-1x-ixiVfJzz`，第二輪 | 第三包觀察因約 1.32×10⁻⁷ rad 的浮點限位端點拒絕。後續僅正規化 10⁻⁶ rad 的數值帶，離線邊界規劃通過，較大超界仍拒絕 |
| `24-1x-ffQLeItt`，第三輪 | 第二包開爪未背靠而倒，退爪後袋面不可見並停止，`physics_passed=false`，影片保存在私有回合 |
| `24-1x-smUteMaU`，第四輪 | 三包 PhysX 計分通過，`physics_passed=true`、`placement_completed=true`，1,156 組影像、156 筆探測，展差 12.82 mm。使用支撐流程與 RGB 背靠距離檢查，仍為 MONITOR，沒有完整人手繞行驗收 |
| `24-1x-ln8yOERk`，第五輪 | 已總核三包 PhysX 通過、1,201 組影像、190 筆探測、展差 15.99 mm，最後 live 0／retained 38 盒／known 3 物件。仍為 MONITOR，該輪尚未接 TemporalPair |
| `24-1x-Dh147goI`，第六輪 | 接回 head 後第一包 `verify_bottom` 背靠 4.5 mm 超過 3 mm，保持夾持，PhysX FAIL。48 筆有 35 筆成功 decoder、28 筆 memory REUSED，未到釋放，未驗 provisional detach |
| `24-1x-cSbFnuUm`，第七輪 | 第一包靠背差 5.64 mm，量測指距與指令被混用而拒絕微調。第 52 筆改用實測指距重播後，MoveIt 判定右腕與持袋盒碰撞。42／52 成功解碼，34 筆帶入記憶，全部 HOLD |
| `24-1x-69UmUkvp`、`24-1x-5ZisDACA`，第八／九輪 | 第一包重新找腕鏡視角時，請求被誤列為右臂靠背微調。已分成 `observe_backing` 與 `repair_backing`，前者右臂維持當前姿勢，後者按實測指距檢查並沿用當下夾持指令 |
| `24-1x-bmTNivOa`，第十輪 | 第一包靠背差 6.34 mm，實測指距的 1 mm 微調進入 FCL，被 `openarm_right_link7/carried_pouch` 擋下，未開爪。36／48 成功解碼，30 筆帶入記憶，48 筆均 HOLD 且超過 450 ms |

RGB 模型在 `verify_bottom` 的既有 bottom-ready 條件成立時，背靠間隙須不超過 3 mm，否則維持夾持。這是輪廓與支撐面的估姿一致性，不是接觸量測。`after_lift` 保留抬起面向貨架視角。sim3d 158 項、single 35 項測試通過。第十輪 13 筆獨立量測中，20×124×174 mm 盒 7 筆漏包，最大 16.02 mm。原盒也有 2 筆漏包，最大 6.02 mm，碰撞幾何仍沿用原盒。這些物理結果沒有完成三包人手繞行、牆鐘速度或 sim2real 驗收，實體操作仍未恢復。

## 前期抬腕與物件融合

私有索引為 `~/.local/state/openarm-readiness/self-filter-20261207`。`left-observer-geometry.log` 指向 `24-1x-LKYTfjPe`，同目錄保存 `left-raised-summary.json`。新版 seed 24 的三筆供料及三包獨立 PhysX 計分通過，`physics_passed=true`、`placement_completed=true`，排位展差 9.73 mm。初始左腕上升 208.17 mm，三個候選印花配對數為 18／10／17，選中 18 後保持到結束。九次階段預檢全部保留當前腕姿，每次驗 401–1,601 個右臂狀態，沒有實際觸發重選。保存 993 組同步雙鏡影像及 170 筆監看探測，`vision_authority=monitor only`。

印花分數是腕鏡的通用模板配對數，沒有目標物件 ID。分數持續記錄，重選只在階段邊界進行。此單設定成功沒有驗證運動中的視覺閉環或三包 Temporal 避障。上方 Thor 指令已完成這次模擬，本批沒有實體動作。

`test_observer.py` 的三項測試通過，涵蓋保留腕姿、拒絕衝突後另找候選、曲線加密與非有限值拒絕。前期曲線取樣不足、模型請求未完成、磁碟空間及監看誤占用的失敗保留在同一私有索引。新版觀察臂使用獨立幾何規劃器。

[EdgeTAM 融合稽核與反例](../../../research/object_scene_fusion/README.md)已保存同曝光結果。固定實例 ID 傳播仍吞入 96.57% 合成人手像素，單張遮罩關聯後仍有一個前景盒，不能用它解除停止或宣稱解決持袋誤占用。這項研究沒有接管三包控制。

## 先前已完成證據

前版索引為 `~/.local/state/openarm-readiness/integrated-stock-20261207-1110`。該版選景後返回停泊位，與本批保持抬腕的程式分開。模擬輸出以各 log 第一行為準，沒有最終摘要時不列為完整三包通過。

| 紀錄 | 已觀察結果與範圍 |
|---|---|
| `vase-ghost-final-audit.json`、`Temporal-MASt3R-vase-before-after.png` | sample 1 在固定花瓶區域評估 2,606 個點，原模型深度誤差中位 137.9 mm。超出已量表面後方 45 mm 的點由 2,606 個降為 0，保留 1,792 個 t0 已知點。七個選定曝光都沒有留下該類後方點，原兩個碰撞盒完全相同。這是指定花瓶區域的顯示稽核 |
| `integrated-first.log` | 試次 1 失敗。取得三條已檢查腕鏡候選，保存 757 組影像與 238 筆模型探測。PhysX 已釋放兩包，第二包退爪後倒下，第三包僅有 inspect 階段標記，沒有 feed。`physics_passed=false`、`placement_completed=false`，不能借用先前 `stock` 的 3／3 |
| `seed24-integrated-summary.json`、`OpenArm-Isaac三包取放.mp4` | seed 24 的三筆供料與三包物理計分均通過，保存 996 組影像、196 筆監看探測，排位展差 7.61 mm。單一設定，`vision_authority=monitor only`，放置仍有模擬姿態輸入。當輪執行期間更新啟動腳本，Bash 在計分存檔後重讀時報 EOF。本版腳本語法與獨立閉環啟動均已驗證 |
| `thor/thor-vase-evidence.json` | 七筆同曝光封存輸入在 Thor 完成推論並回本機 MoveIt，前二 reroute、後五 proceed，兩個碰撞盒一致。屬獨立封存重播，沒有模擬或實體動作 |
| `thor-live-single-summary.json`、`local-live-single-summary.json` | 相同 seed 的 3 倍 `clear` 實際閉環。本機與 Thor 皆在持袋段因估計占用相交而 HOLD，`placement_completed=false` |
| `integrated-rviz-live.log`、`OpenArm-RViz雙鏡頭-實錄.mp4` | 連續胸／腕影像及腕部 TF 經 RViz 實際重播與跟讀，與模型監看序號分開。另以 sample 20 固定同曝光雙鏡頭和姿態 |

此顯示規則不保證其他物體或場景的深度準確度，碰撞模型與控制權限未因去除顯示點而改變。試驗性重新登錄首包的方案在第一包傾角失敗，已回復為連續物理流程。實機仍暫停。

<details>
<summary>前版 RViz、放置與物理參考</summary>

前版索引為 `~/.local/state/openarm-readiness/rviz-stock-20261206-2247`。可將 `vase-replay` 傳給 `rviz.sh`，重播上一版花瓶支座案例；`OpenArm-RViz花瓶繞行.mp4` 為該次 RViz 視窗實錄。原始三包與搬杯影片也存於同一目錄。模擬目錄以各 log 第一行為準，部分使用私有 `/run/user/1004` 暫存目錄。沒有摘要的回合不列為通過。

| 紀錄 | 已觀察結果與範圍 |
|---|---|
| `rviz-actual.log`、`rviz-first.png` | 真實 domain 198 RViz 顯示舊固定方塊的 3 倍改道存檔，sample 1 為 REROUTE、17,759 點及一個障礙盒，紅色原候選與青色替代路線可分辨。這是存檔顯示驗證 |
| `stock-23.log` | 原始固定版本三包參考，三筆供料及三包物理計分全通過，`row_y_spread_m=0.0008077`，約 0.81 mm。單一 seed，沒有接單包視覺避障 |
| `stock-run-23.log` | 新 `run.sh 1 23 stock` wrapper 也完成獨立 3／3，展差 0.8077 mm，三包材料參數 seed 為 230–232。沒有整合單包 RGB-only 或障礙控制 |
| `handoff-83911.log`、`handoff-verified.log` | 兩筆都完成九個人手動作階段，但五個指定危險取樣漏一個。後筆有 69 張觀測、17 HOLD／52 PROCEED，未記錄人手代理接觸，架前 HOLD 中止，未完成放袋，物理計分失敗 |
| `vase-83911.log` | 四個模擬容器同時占用 GPU 時，bridge／場景等待逾時，沒有新鮮 Temporal 決策，物理計分失敗。不能當作花瓶改道成功 |
| `vase-sequential.log`、`RViz-花瓶改道.png` | 循序重跑有持袋改道並到達架面，但回程在多次有效連接後仍中止，24 張觀測，物理與完成計分未過。真實 RViz 顯示 11,911 點、紅色原候選／青色 spline 和兩個障礙盒 |
| `vase-side-supported.log` | 現版側架，持袋段改道後到達架面，開爪後空手整理的路線仍被擋而 HOLD。無花瓶代理接觸，未完成整輪驗收。 |
| `detour-final.log` | 現版重跑舊方塊場景，持袋段曾改道，但後續持袋路線與保留盒相交而 HOLD。先前通過的方塊回合保留於歷史結果。 |
| `vase-final.log` | 後續摘要已完成放置，`placement_completed=true`，但總計分 `physics_passed=false`，17 張觀測含六次 reroute。持袋改道走完，空手整理時 PhysX 記到右手碰支座。該輪曾試行只看平均關節位移，接觸時瞬時速度約 0.66 rad/s，故現版同時要求瞬時速度低於 0.045 rad/s 及近期量測位移率低於 0.025 rad/s |

本批沒有實體操作，active 實機實驗仍暫停，單包與三包的結果不能互相代替，也不保證下一次現場成功。

前版索引為 `~/.local/state/openarm-readiness/placement-recovery-20261206-2154`。各 log 第一行指向完整 `Isaac output`，下表目錄位於 `$OPENARM_SIM_SITE/outputs/temporal-control`。摘要、逐幀場景與原始物理計分需按當時版本一起閱讀。

| 回合或紀錄 | 結果與版本界線 |
|---|---|
| `final-hand-83911.log`／`83911-3x-cHTmDmTu` | 最終版人手試驗，55 張觀測，15 HOLD／40 PROCEED，三次伸入七個選點均判停、無人手代理接觸，完成放袋與回位。RGB 袋面估計從 −17.18° 到 −0.12°，中心對照 PhysX 相差 1.27、1.56 mm。觀察至決策的牆鐘中位數 421.5 ms、P95 491.1 ms。等待期間物理步進暫停。 |
| `staged-hand-83911.log`／`83911-3x-Qmis64vY` | 55 張觀測，15 HOLD／40 PROCEED，三次伸入七個選點均判停、無人手代理接觸，自動恢復並通過單包物理計分。胸鏡 PnP 量到退爪後 −17.2°、整理下緣後 +0.04°，兩筆中心對照物理追蹤相差 1.2、1.4 mm。 |
| `83911-3x-kAqZ1FXM` | 先前修正後的保存成功回合，55 張觀測、17 HOLD／38 PROCEED，三次伸入的七個選點均判停，完整物理與放置計分通過、未記錄人手代理接觸。版本早於最新局部保守盒及 RGB 放置分支，沒有 PnP 接受紀錄 |
| `83911-3x-TJ70PkBP`、`83912-3x-z7R73R8m` | 重跑與換 seed 都失敗，各 60 張觀測、25 HOLD／35 PROCEED，七個伸入選點均判停，之後舊占用被遮住造成全域 HOLD，未完成放置 |
| `localized-83911.log`／`83911-3x-j1Yz6jt7` | 局部保守盒版，60 張觀測、23 HOLD／37 PROCEED，最後一個保留盒與持袋包絡起點相交而停止，物理與放置計分失敗。沒有放後檢查，`placement_inspections=[]` |
| `baseline-rgb-83911.log`／`83911-3x-2TZ30Jig` | 到達 RGB 放後修正分支，因 `after_squaring` 缺少校準鍵中止，未保存 PnP 接受診斷。已補以上次放後估計取新 RGB 的分支 |
| `baseline-rgb-fixed-83911.log`／`83911-3x-idOoZgfs` | 無 Temporal 人手的放置分支測試，完成物理計分。退爪後一筆 0.8 mm，其後估計與物理中心差約 23 mm，低重投影誤差仍可能對應過期渲染。 |
| `final-rgb-audit-83911.log`／`83911-3x-jFHDZyYT` | 更新渲染取像後的獨立放置測試通過，兩筆 RGB 中心與 PhysX 相差 1.0、8.3 mm。此回合沒有 Temporal 障礙閉環。 |
| `generic-system.log` | 原生 GenericSystem 275 項測試通過並完成 `cycle_complete`，合成幾何與整輪流程，沒有實體操作 |
| `unit-placement-workspace.log` | 較早的 261 項測試因缺 `visual_pouch`／`visual_release` 發生兩個 import error，該筆失敗保留，不能當作通過 |

保存成功回合的物理追蹤在退爪後袋朝向約 −17°，整理下緣後約 +0.9°。PhysX 真值只供評分與離線核對。目前已驗證仍站在架面、接觸可達的袋體整理，掉落或大位移後的重抓尚未驗證。

以下私有索引位於 `~/.local/state/openarm-readiness/temporal-control-20261206-1900`，保留當時結果。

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

</details>

輸出存至 `$OPENARM_SIM_SITE/outputs/temporal-control/SEED-RATEx-*`。素材、影像與逐幀原始紀錄留在既有忽略目錄，不納入 Git。現有成功案例不構成實機取放、深度精度、動態人員防護或 sim2real 認證。

本批抬腕的精選計分與實測姿勢見 [left-observer.json](../../../results/object_scene_fusion/left-observer.json)。同曝光融合及負例見[物件融合研究](../../../research/object_scene_fusion/README.md)。
