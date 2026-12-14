# OpenArm 鱈魚香絲取放測試

固定工位單包上架可選 [shelf-auto 自動續走與放袋](#shelf-auto-固定工位自動上架) 或 [shelf-stop 鎖定停送與人工確認放袋](#shelf-stop-固定工位上架)。雙鏡 RGB 取放使用 `auto-pick --verify-led --hand-stop`，只有已核實的 `survey-mount.json` 快取才能轉入 active 取放預檢。沒有快取或證據不合格即退出，不自動抬臂、標定或回退 legacy。需要新標定時，另明確啟動 `survey-lift`。系統仍需現場支撐、工作區與盲區淨空及實體急停，不提供即時煞停或人員防護保證。

[single-pouch](single/README.md) 維持觀測與候選預覽功能。 手動控制器接入及相機／控制 domain 分工見 [active 接線說明](active/README.md#手動控制器與-thor-感知)，圖中 D 為控制器實際 domain，新啟動時 D=4；既有啟動終端可直接沿用，`source /root/openarm/environment.sh 4` 並非接入必要條件。下列既有座標、路徑與 domain 4／Thor RViz 說明適用於 legacy。執行主動路線時請明確指定 `--route active`，其本機 t0 RViz 使用獨立 domain 188，資料流見其說明。

## grasp-test 固定工位單包夾取

沿用第一包示教取料位及固定底座、貨架和胸鏡。每輪由現場操作員復位至原支撐垂姿後重播。現場操作員手動啟動 NUC `openarm-dev` 的原生雙臂驅動，確認雙臂綠燈、獨立支撐和路線淨空。工作站終端執行下列指令，維持急停可及。左臂先抬起觀察，右臂以第一包參考路點進行自適應夾取及搬運，在夾持時調整放置位置。張爪並退離後，雙臂沿 MoveIt 驗證過的路徑依序回垂姿。**回合結束時，放開的袋子仍直立在目標桌面即為放置成功。** [驗收與舊版物理對照](sim3d/README.md#放手後直立留桌驗收)

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --start
```

用以下指令唯讀驗證起姿校正與單包取放路徑。

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --preview
```

冷啟動先取得新鮮 ROS 2 關節回授，再等待其後的胸鏡曝光，並以曝光前後的 `/joint_states` 配對核對起姿。若支撐起姿輕微超限且符合原校正條件，MoveIt 以合法起姿驗證校正掃掠及後續路徑。執行時重新確認實測起姿，最多送一次限幅校正，通過位置及停穩檢查後才抬左臂。工作站唯讀預覽 `direct-grasp-roazblc0` 的實測右肘 J4 為 −0.001335 rad，路徑通過 3,508 次狀態檢查，校正掃掠另通過 8 項 MoveIt 查核。修正冷啟動的 ROS 2 端點探索時序後，現場回合 `direct-grasp-fq9hv2xc` 驗到首筆 `/right_joint_trajectory_controller/joint_trajectory`。工作站測試在發布前攔截該指令，`error.txt` 記錄 `VERIFIED_FIRST_COMMAND_WITHHELD`。後續實機回合 `direct-grasp-srocdtz2` 完成起姿交接並進入左臂觀察。

`direct-grasp-s45vvhmd` 因關節回授時戳領先工作站 26 ms 而中止。唯讀觀測的 342 筆 `/joint_states` 中有 225 筆領先超過 25 ms，新加入的工作站約 1.01 秒才發現六個控制與回授端點。直連啟動每次最多等待必要端點 120 秒。來源時間最多領先 80 ms 時，從緩衝區選用已到時且收件仍新鮮的關節與 JTC 回授。保留原時間戳、重複來源檢查及過期拒絕。隔離回放以實錄姿勢注入 26 ms 時間差及左臂端點 1.25 秒延遲，通過啟動交接，動作階段取得 8 筆遞增回授，送出 0 筆指令。隔離套件通過 530 項。操作員將稍後自行實機測試，最後唯讀觀測時 `/joint_states` 已無發布者。

前版曾將右肘 J4 單軸支撐校正的目標追蹤容差放寬 10 倍（0.008727 → 0.087266 rad）。本版在經掃掠檢查的限幅區間內，以合法實測姿勢與停穩回授完成交接。J4 單軸保留低於零點最多 0.0025 rad 的既有特例，其餘軸須入界。原始編碼器讀值與規劃關節限位維持原值。

前次實機回合 `direct-grasp-tid_cip0` 的右肘控制器參考為 +0.012350 rad，編碼器停在 −0.001335 rad。沿用同一實測 J4 的驗證回合 `direct-grasp-etxn_vda` 通過 8 項校正掃掠、3,502 次起姿重驗及 449 次左臂觀察軌跡檢查，到達首筆 `/left_joint_trajectory_controller/joint_trajectory` 發布前。該回合所有實機動作指令均在工作站攔截。

工作站以 ROS 2 DDS 直接讀取 `/joint_states` 並發布軌跡及夾爪指令。預設控制 domain 為 4，其他 domain 可用 `OPENARM_CONTROL_DOMAIN` 指定。相機維持 domain 4，以 SSH 執行 NUC 容器內既有的 `ros2 topic echo` 取回兩路 RGB 串流，測試程式及檔案留在工作站。右爪沿用小步限幅，以編碼器實測開度確認夾取。測試完成或中止後由原驅動保持現有姿勢。

`direct-grasp-srocdtz2` 在左臂觀察階段由工作站等候追蹤收斂逾時中止。左肩 J2 的控制器參考是 −0.698385 rad，編碼器回報 −0.593385 rad，當時仍相差 0.1050 rad。工作站透過 ROS 2 topic 送指令到原生 JTC，傳輸沒有逐筆 CAN ACK。新版每個示教路點都從最新實測姿勢重驗路徑，將活動臂的有界補償帶到下一筆指令。角差本身不會中止或單獨攔截階段交接。工作空間、實際夾取位置和夾持狀態仍由原邏輯檢查。

隔離回放沿用該輪左手已抬升 80.588 mm 的實測姿勢，以模擬的新鮮雙鏡及手部淨空條件通過 776 次 MoveIt 取料狀態檢查，驗到首段右臂 `taught_start` 入口。回放未送出實機指令。

給料時若胸鏡看不到路線或短暫缺幀，可由新鮮腕鏡畫面單獨確認。逐幀以固定紙箱估計腕鏡姿勢，再用獨立層板開孔、邊緣及光心安裝範圍複核。手進入右夾口即將通過的區域時暫停。區域隨夾爪移動，抬袋時納入已攜袋體。若看見手但定位不足以排除交會，維持暫停，待停穩並取得新的腕鏡淨空證據後驗路續走。純影像空窗仍需連續六組新鮮淨空觀測。工作站先經 `/cod_grasp/hand_stop`（`std_msgs/msg/Bool`）發布停續狀態，再把雙鏡時戳、手框及腕鏡配準狀態記入當輪 `hand-stop.jsonl`。停送時加記手部關鍵點，並在背景儲存緩衝區仍有的同曝光手框裁圖。RViz 開啟即從 transient-local 的 `/cod_grasp/status` 取得現值。已送的短段仍可能移動，現場請勿伸手測停。

工作站的私有 MoveIt 在預檢及抬袋後從實測姿勢重算時，若檢出貨架與持袋模型交會，會搜尋升高的越架路線。沿途保持夾持並重驗碰撞。在架前高位先撤去右臂搬運補償，再拍袋面重算，越架後垂直下降。依示教首末點降低搬運中的袋底峰值時，保留示教次序與袋體方向，逐段重驗。若指令尚未送出且檢出 `reference_pouch/carried_pouch`，縮小右臂補償並從最新實測姿勢重驗接續路徑，期間保持夾持。手部暫停解除後也從最新實測姿勢重驗剩餘路徑。

真機與 Isaac 的 `grasp-test` 用胸鏡 RGB 的單尺度印花配對及右爪 FK 修正夾持平面內的偏移，袋上半部有足夠印花時即可量測。張爪前核對新鮮雙鏡、停穩的實測關節與夾持、人手淨空，以及袋底所在的層板支撐區和 2–6 mm 模型間隙。印花無法重測時使用既有持袋姿勢。底部檢查合併已載入的工位障礙框和當前可用的貨架框，沒有相交框時記為未見卡底。若可信的持袋位姿使原放袋條件失效，從當下夾持姿勢重算落點、退爪與回程，重新確認後才張爪。

`release_on_shelf` 以已核對的實測關節定住臂軸，清除推袋關節補償，只改變夾指開度。放袋位姿超差或安全場景版本失效時，重新確認放袋。開爪曲線送出前仍由 MoveIt 連同持袋模型檢查。[開爪控制](motion.py) · [放袋確認](active/session.py)

抬袋後，工作站依預計可見度選擇左腕取景角度，MoveIt 查核有改善的候選路徑。`press` 在持袋時用近期影像及右爪 FK 修正落點。取放預檢的 `check_return` 使用預估放袋位置建立雙臂空爪回程。張爪後按 `withdraw_from_shelf` 退爪，工作站採用有效的已放袋追蹤位姿，缺少合格觀測時用張爪時登錄的袋位。`finish_seam` 在 MoveIt 世界中加入帶方向的袋體碰撞框，再由 `check_return` 從退爪後的實測關節建立右、左臂回程。日誌記錄 `placed_pouch_return_checked` 與位姿來源，依序執行 `return_wrist` 和 `natural_rest`。[已放袋碰撞框與回程檢查](active/open_seam.py)

取放預檢與 `finish_seam` 從首次規劃起以同一套精度檢查雙臂空爪回程。直線、X9 參考路點和左肩繞行按關節絕對位移總和至多 0.003 rad 取樣。需要 OMPL 規劃時使用 `RRTConnectFine`，`longest_valid_segment_fraction` 為 0.0004，回傳路徑與捷徑採同一取樣間距。若待發送的軌跡曲線被碰撞檢查拒絕，工作站以 `connect(return_replan=true)` 在同一場景從實測關節重接原待機目標一次，再驗證新曲線。日誌記錄 `return_collision_replanned`，再次被拒絕時上報失敗。[取放流程](active/session.py) · [雙臂回程規劃](active/worker.py) · [規劃設定](single/planning.launch.py) · [錄製重播驗證](../../research/field_reliability/ISAAC_HAND_TRIALS.md#moveit-放袋與回程修正)

左臂 `natural_rest` 從實測雙臂姿勢套用完整原規劃路點，保持實測右臂姿勢與已命令的夾指開度。工作站清除這段的逐點關節補償，用實際下發格式的 `Profile` 驗整段後，才送出左臂命令。驗碰拒絕後，以現有停持連續符合控制器停穩條件 0.25 秒再發重規劃。回程因觀測停等而續走時也使用同一細解析度規劃模式。各輪 `evidence/app.log` 的 `return_plan_requested`、`return_plan_accepted` 與 `return_profile_rejected` 分別保存規劃輸入、實際回傳路點，以及被拒曲線的起點、目標、補償值和原因。[回程指令產生](motion.py) · [停穩與重規劃](active/session.py)

實機回合 `direct-grasp-1t81oist` 第一次暫停後已續行，第二次在右臂進場時因工作站的停穩漂移檢查中止。當輪手框與實際手部影像未錄存。離線用該輪兩個實測姿勢及注入手框，沿原示教點重驗 39 與 136 個軌跡取樣。回歸另涵蓋同一次人手暫停遇影像空窗後須取得六對影像的情況。完整實機夾取待現場驗證。證據見本機 `~/.local/state/openarm-guarded-grasp-artifacts/repeated-hand-vtMIkk12/recorded-approach.json`。

工作站在每個相機的全幅影像執行一次快速偵手。只有候選輪廓能以當下影像核對為完整裸露包裝印花或已量測的紙箱紋理時才剔除，其他單鏡手候選仍交由停送判斷。[工位印花樣板](../../research/three_bag_imitation/cod_snack_workcell.jpg) 取自上一輪 `direct-grasp-x9x1z4ym/initial.jpg`，將袋正面透視裁切後只用上、下印花核對。另一輪實拍的 85 個探測區有 27 個取得正向印花證據，逐一加入模擬前景遮擋後，這 27 個都保留為手候選。舊錄影缺原始手部關鍵點，這組結果衡量圖塊在遮擋前後的核對行為。雙鏡 RGB 視窗以不回退的曝光時間戳顯示畫面，疊上同曝光手框、Thor 貨架袋框與依實測 FK 投影的持袋框。

Thor GPU 以兩鏡 JPEG、`CameraInfo` 和時間配對的 `/joint_states` 執行 Temporal MASt3R 的 `rgb` 模式，沿用腕鏡名義安裝與實測正運動學。RViz 的 `/cod_grasp/recognition` 顯示參考袋區間內的 Thor 貨架袋面框，以及工作站以當下雙鏡各 21 個手部關鍵點配對及三角定位的手框。三維手框須有唯一腕鏡配準及唯一雙鏡配對，超時清除。`/cod_grasp/held_pouch` 以已確認夾持的右爪 FK 及袋面定位偏移顯示持袋框。地圖或 RGB 中斷時，保留上次畫面並標示 `LAST MAP`／`LAST RGB` 與時間。工作站由 `/joint_states` 產生雙臂 TF，RViz 在中央 3D 視窗可用左鍵拖曳旋轉。

工作站從 `/cod_grasp/held_pouch` 取得已確認夾持或張爪的袋位，並用當前胸、腕 RGB、曝光對應的 FK、Thor 點與已量包裝尺寸維持同一袋的識別。放袋後以開爪位置作下一次辨識的起點。`/cod_grasp/tracked_pouch` 向 RViz 顯示持袋或已放袋的框與至層板、後袋區的估算距離。`/cod_grasp/detections` 同步提供位姿、來源鏡頭及距離欄位。只有不超過 450 ms 的立體手部資料才附袋與手距離。手的停續仍由獨立 `/cod_grasp/hand_stop` Bool 表示。持袋 `press` 取用一秒內的有效追蹤修正。退爪後選擇已放袋回程障礙框時，追蹤量測的時限為兩秒。

雙鏡能看到工位時沿用 `TemporalPair`。腕鏡朝向地面或有效雙鏡配對缺失時，同一 Thor GPU 工作程序用相鄰的固定胸鏡 RGB 曝光推得相對點圖，工作站以重見的固定層板特徵設定公尺尺度並複核。兩種輸入均使用即時 RGB 和相機標定。既有工位測量提供尺度先驗，Isaac 的物理力、袋位與接觸只進離線紀錄。

前測的持袋加深以張爪前袋心位移評分，門檻為實測向內至少 3 mm 且達命令位移的一半。−3 mm 無手試跑在張爪前量到袋心向內 13.92 mm，規劃值為 14.07 mm。開爪退爪後袋仍直立並接觸層板。放手後開指推袋底的實驗屬較早版本。[Isaac 工程試跑](sim3d/README.md#舊版開指推袋底試跑) · [胸鏡備援與推入前測](../../results/shelf_restock/20261210-isaac-chest-tracking/README.md)

### Isaac 裝置重跑

在有桌面及本機 NVIDIA GPU 的工作站上，從同一 checkout 啟動 Isaac Sim 4.5 和共用的 RViz。

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --preview
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --hand
```

`--hand inside`／`--hand outside` 可選 LibHand 的伸手位置。`--hand` 省略值時為 `inside`。供料參數 `--feed-offset-mm` 與驗證範圍見[共用取放試驗](sim3d/README.md#固定工位共用取放測試)。腕部素材使用站點的 `hardware/isaac_curl` 和 `SIM_HAND_RIG`，預設為工作站已產生的 `~/.local/state/openarm-readiness/hand-study-20261206/hand/rig.npz`。

測試結束後，模擬裝置繼續供應 RViz 的關節回授與雙鏡影像。關閉 RViz 會結束裝置，再啟動一輪會重建支撐垂姿。

`--preview` 取像、核對起姿並執行 MoveIt 預檢。`--start` 在操作員終端執行相同的自適應取放流程。兩個模式均使用隔離的 localhost ROS 2 domain 198，需要本機 ROS 2 Humble、`topic_based_ros2_control`、RViz、Docker，以及既有 `social-safety-decision-isaac:4.5.0`、`laiting-openarm-test:humble` 和 `laiting-isaac-verified-control:humble` 映像。使用同一工位的 `active-data`（含 `request.json`、`native.urdf`、`data.npz`、`initial.jpg`）、相機校正快取與既有 Thor RGB 權重。資產在另一工作樹時，以 `OPENARM_SIM_SITE` 指向含單一 V10 雙臂 USD、`src/openarm_sim` 及薄袋模型的根目錄。

Isaac 以工位掃描建置場景，實時渲染固定胸鏡及隨左腕移動的 RGB，和相同曝光的 `CameraInfo` 一起發布。Humble 的雙臂 JTC 和夾爪控制器使用已核對的 V10 YAML。PhysX 的關節位置與臂軸速度經控制器回到 `/joint_states`。比照實機，夾爪回授包含實測位置，速度與力矩欄位固定為 0。工作站共用 `PositionGrip`，PhysX 夾爪力留在裝置的物理紀錄。工作站沿用手部停續、私有 MoveIt、Thor RGB 點雲和 RViz。NUC 驅動與相機串流只在實機模式接入。

模擬以被動支架代替現場給料者托袋，袋身、夾爪與貨架使用 PhysX 接觸。袋面寬高取自工位校準值。照上列指令可重做原程式的手部停續、夾持與落點驗證。

實測於 Isaac 夾起袋子，搬運遇可見手時發布 `/cod_grasp/hand_stop=true`，清空後發布 `false` 並從量測關節繼續。該輪袋底到達貨架，但胸鏡未確認印花，工作站持續夾持。之後另見腕鏡將靜止紙箱辨為手。這些情形和 RViz 綠框的資料來源記在[驗證紀錄](../../results/shelf_restock/20261210-isaac-parity/observations.json)。

#### 實機與 Isaac 資料流對比

兩邊使用同一個自適應軌跡流程。示教提供參考位置，影像與關節回授決定後續微調，MoveIt 驗證調整後的路徑。

![Hardware and Isaac comparison](sim3d/grasp-parity.svg)

```mermaid
flowchart LR
    subgraph REAL["Physical device / NUC openarm-dev / default domain 4"]
        RealArm["OpenArm V10 hardware"]
        RealControl["Humble JTC and gripper controllers"]
        RealCams["Chest and left-wrist RGB cameras / domain 4"]
        Echo["Stock ROS 2 camera echo"]
        RealControl -->|"CAN-FD commands"| RealArm
        RealArm -->|"CAN-FD encoder feedback"| RealControl
        RealCams -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| Echo
    end

    subgraph SIM["Simulated device / workstation localhost domain 198"]
        subgraph ISAAC["Isaac Sim 4.5 container / NVIDIA GPU"]
            PhysX["PhysX V10 and deformable pouch"]
            SimCams["RTX chest and moving left-wrist cameras"]
        end
        SimControl["Humble JTC, grippers, and TopicBasedSystem"]
        SimControl -->|"/robot_joint_commands"| PhysX
        PhysX -->|"/robot_joint_states · measured finger position, zero finger velocity and effort"| SimControl
        PhysX -->|"Simulated left-wrist pose and current scene"| SimCams
    end

    subgraph APP["Shared workstation application / select one device"]
        Reader["Camera input / JPEG relay and CameraInfo"]
        Hands["HandWatch / full-frame landmarks and wrist registration"]
        Test["grasp_test.py / adaptive trajectory and hand guard"]
        Planner["Private MoveIt / loopback domains 189 and 191"]
        Pair["grasp_cloud.py / stereo or chest RGB with shelf scale check"]
        ObjectTrack["Pouch track / RGB, exposure FK, Thor points, and SKU size"]
        Display["cod_grasp_rviz / projected boxes, TF, and markers"]
        HeldPrint["Chest RGB + jaw FK / jaw-plane correction"]
        Release["Release gate / support geometry, bottom boxes, and hand clearance"]
        Stereo["Local stereo / current hand landmarks"]
        Reader -->|"Current chest and wrist RGB and CameraInfo"| Hands
        Reader -->|"/cod_grasp/input/{camera1,fixed_left} and CameraInfo"| Pair
        Reader -->|"Monotonic RGB for projected boxes"| Display
        Reader -->|"Current chest RGB"| HeldPrint
        HeldPrint -->|"Jaw-plane offset if supported"| Test
        Test -->|"/cod_grasp/held_pouch · grip and release seed"| ObjectTrack
        Pair -->|"One or two RGB views, exposure FK, and points"| ObjectTrack
        ObjectTrack -->|"Pouch pose and distances"| Hands
        Test -->|"Measured joint pose and checked placement"| Release
        Release -->|"Verified seat pose and scene epoch"| Test
        Hands -->|"/cod_grasp/detections · boxes, landmarks, wrist pose"| Test
        Hands -->|"Landmarks and unique wrist registration"| Stereo
        Stereo -->|"Fresh stereo hand markers"| Display
        Test -->|"Measured joints, held pouch, and carry trim"| Planner
        Test -->|"release_on_shelf / measured arm pose and finger opening"| Planner
        Planner -->|"Checked carry, closed-grip press, withdrawal and both return paths"| Test
        View["Wrist viewpoint search / pouch, shelf, and corridor visibility"]
        Return["Return precheck and post-withdrawal check / RRTConnectFine"]
        Test -->|"After lift"| View
        View -->|"Visibility-ranked left motion"| Planner
        ObjectTrack -->|"Recent tracked pose when available"| Return
        Test -->|"Placement precheck / planned withdrawal and predicted placed pouch"| Return
        Test -->|"Measured joints after withdrawal and registered release pose"| Return
        Return -->|"check_return / initial return paths for both unloaded arms"| Planner
        Return -->|"finish_seam / oriented pouch and right-then-left return"| Planner
        Return -->|"connect / return_replan=true / RRTConnectFine from measured joints to original rest goal"| Planner
        Return -->|"return_wrist then natural_rest / original left return waypoints"| Test
        Test -->|"natural_rest / validate the full left Profile with the measured right arm held"| Planner
        Test -->|"app.log / return requests, accepted waypoints and rejected profiles"| Log
        Test -->|"/cod_grasp/hand_stop · std_msgs/msg/Bool"| Display
        Test -->|"hand-stop.jsonl and exposure-matched JPG ROIs"| Log["Run record"]
        Display -->|"Timestamped /joint_states"| Pair
        Pair -->|"Thor scene layers and shelf pouch"| Display
    end

    subgraph THOR["Jetson Thor / shared GPU inference"]
        Temporal["Thor RGB / TemporalPair or consecutive chest frames"]
    end

    subgraph GUI["Workstation / shared RViz configuration"]
        RViz["RViz"]
    end

    Echo -->|"Read-only JPEG stream / SSH"| Reader
    RealCams -->|"/camera/{camera1,fixed_left}/color/camera_info"| Reader
    SimCams -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| Reader
    SimCams -->|"/camera/{camera1,fixed_left}/color/camera_info"| Reader
    Test -->|"/{left,right}_joint_trajectory_controller/joint_trajectory and /right_gripper_controller/commands"| RealControl
    Test -->|"/{left,right}_joint_trajectory_controller/joint_trajectory and /right_gripper_controller/commands"| SimControl
    RealControl -->|"/joint_states / DDS"| Test
    SimControl -->|"/joint_states / local DDS"| Test
    RealControl -->|"/joint_states / DDS"| Display
    SimControl -->|"/joint_states / local DDS"| Display
    Pair -->|"Chest+wrist with FK, or consecutive fixed-chest JPEGs / SSH"| Temporal
    Temporal -->|"Stereo points or relative chest pointmap / SSH"| Pair
    Display -->|"/cod_grasp/status, /cod_grasp/tf, /cod_grasp/tf_static and /cod_grasp/rgb/{camera1,fixed_left}"| RViz
    Display -->|"/cod_grasp/cloud, /cod_grasp/fixture_cloud, /cod_grasp/pouch_cloud and /cod_grasp/recognition"| RViz
    ObjectTrack -->|"/cod_grasp/tracked_pouch · MarkerArray"| RViz
```

本批以實測姿勢離線回放，保留 22／22 個搬運示教點，袋底相對層板的峰值由 165.19 降至 59.00 mm。重現尚未送出的 `reference_pouch/carried_pouch` 碰撞後，以 25% 搬運補償通過 489 個重接取樣。搬運、落座、張爪、退爪及雙臂回垂姿共通過 5,835 個軌跡 Profile 取樣，模擬袋面註冊偏移為零，落點模型間隙約 4 mm。同一個未送出路段以 75% 補償重驗通過 151 個取樣。重播另一次預測碰層板的起姿時，系統選用多抬 5 mm 的路線。證據在本機 `~/.local/state/openarm-guarded-grasp-artifacts/adaptive-carry-EdUZmHIg/` 的 `after.log`、`full-final.log`、`full.json`、印花驗證 `print_probes.log` 與手部裁圖對照 `hand-events.jpg`。以隔離 ROS 2 domain 187 的原生 RViz 回放兩組實測姿勢，持袋框中心移動 290.04 mm，依參考區間發布的架上袋框維持固定（`rviz.json`）。本輪未操作雙臂驅動，完整實機取放待驗。

前版實機回合 `direct-grasp-x9x1z4ym` 已抬袋，尚未進入放貨。用該輪回授與原搬運補償回放，MoveIt 重現 `shelf/carried_pouch` 碰撞。垂姿啟動預檢通過 8,422 次狀態檢查，採原高度。抬袋後含補償的預測與架前從實測姿勢重算，均選用升高 30 mm 的路徑，越架袋底模型間隙為 88.74 mm，保留 22／22 個搬運示教點，落點模型間隙約 4 mm。名義路線至雙臂回垂姿通過 6,595 個控制軌跡取樣。三組持袋偏差重算的越架間隙為 88.58–88.98 mm，落點模型間隙皆為 4 mm。證據在本機 `~/.local/state/openarm-guarded-grasp-artifacts/transfer-lift-8dVC23Rd/`。新版實機上架待現場驗證。

前版單包路徑的唯讀預檢通過 8,873 項 MoveIt 狀態檢查，完整保留 22／22 個示教搬運點。離線注入袋面低 6 mm、法向偏移 4 mm 時，重算的工具高度上移約 5.75 mm，袋底模型間隙仍約 4 mm。腕鏡配準以非同時的實拍畫面、實測姿勢及注入手框回放。現場唯讀收到兩路 RGB 和內參，本輪未送電機指令。

隔離 ROS 2 domain 197 在實錄插入 5.5 秒 RGB 空窗後，RViz 仍收到 6 組三層點雲、零筆空點雲，並顯示 `HAND STOP` 和 `HAND CLEAR`。腕鏡遞袋幀的快速手框涵蓋兩隻手，SAM3 得到 2 手、1 袋，另在使用者提供的腕鏡截圖辨識 2 袋。證據在本機 `~/.local/state/openarm-guarded-grasp-artifacts/dual-placement-oSWenVnP/`。

兩組實錄雙鏡資料在 Thor 完成推論，表面、設施與袋體分別輸出 1,813／5,830／39 點及 1,838／5,683／9 點。隔離 ROS 2 domain 176 的 RViz 回放收到 5 組各自共用曝光時間戳的三層點雲，並顯示 `HAND STOP` → `HAND CLEAR`。本機 `~/.local/state/openarm-guarded-grasp-artifacts/grasp-thor-rviz-SByToWhY/` 保存 `rgb-replay.json`、`rviz-replay.json`、`rviz-thor-recorded.png`、`rviz-hand-stop.png` 及 `right-handoff.json`。該版 ROS 2 Humble 隔離測試通過 494 項。控制器未發布 `/joint_states` 時，RViz 顯示等待回授。

前版唯讀現場驗證在 28 秒收到 29 幀 3D Pouch 線框，最後一幀的 12 條邊與同時間戳的 1,489 個袋面點均已收到。另在 24 秒收到 359 對偵手結果。隔離回放確認過時 RGB、點雲與線框均清空，並顯示停等至恢復順序。完整迴歸共 499 項通過。本機紀錄在 `~/.local/state/openarm-guarded-grasp-artifacts/hand-gap-cloud-82MXNEAU/`。

現場 `--preview` 因左臂停在上一輪姿勢而結束，當時左肩 J1 約 24.7°、左肘約 54°，超出支撐垂姿起點。離線以該實測姿勢試算至原觀察目標的路徑，通過 322 次 MoveIt 取樣檢查。完整實機夾袋待重跑。

預檢使用本機 `~/.local/state/openarm-cod-grasp/20261209-143523-esqITx3a/active-data` 的固定工位參考。12/09 15:42 的前版在 NUC 啟動，右肘 J4 停在 −0.001335 rad，未入界即中止。操作員手動調整後，15:53 經 ROS 2 DDS 直讀 J4 為 +0.003624 rad，已入界。工作站直連唯讀回合 `direct-grasp-27t3r6zl` 通過 3,499 次 MoveIt 狀態檢查。

現場回合 `direct-grasp-l5fgyqm7` 因胸鏡重複判定影像過期而中止。改用偵手的曝光配對後，已目視確認 RViz 雙臂與雙鏡畫面。唯讀回合 `direct-grasp-d_rc9s_3` 到達首筆 `/left_joint_trajectory_controller/joint_trajectory` 的送出邊界，測試在發布前攔截。實機動作與停距待現場重跑。

左臂抬起觀察及調角的到位容差由 0.030 rad 放寬至 0.075 rad，為原本的 2.5 倍。16:06 回合左肩 J2 殘差 0.03091 rad 落在新門檻內。該版仍以 0.105 rad 檢查指令超前，並保留碰撞驗證及原右爪末端精度。該版 477 項隔離測試通過，胸鏡 RGB-D 顯示曾收到約 18,000 個實測點。當時現場核對未見實機 `/joint_states` 發布者，該輪未執行實機動作。

## shelf-auto 固定工位自動上架

```bash
./hardware/retail_grasp/openarm-cod-test shelf-auto --start
```

固定底座、貨架與胸鏡支架，以原白桌位置取料。雙臂由獨立支撐承重，先由操作者啟動唯一原生 V10 實機控制器。`--start` 命令即本輪授權，預設雙鏡偵手與 Temporal，直接以現有回授取像、量架和驗路，通過後開始；沒有現有控制器時在取像前退出。保留互動終端的 `RED`／Ctrl+C 與心跳。舊 `shelf-auto --verify-led --hand-stop` 仍依 `READY`、`GREEN` 提示確認。**此模式會自行續走和張爪，不等待放袋碼。** 全程清空可達範圍並守實體急停。禁止伸手測試，`RED` 只能中止後續指令。

- **啟動量架**先分區核對貨架與背景。兩區都通過原有 5 px 檢查時沿用原胸鏡位姿。只有背景未通過時進入胸鏡位姿複核。兩區均未通過時，背景位移中位數須大於 5 px 且不超過 7 px，與貨架位移中位數的向量差須在 2 px 內，且扣除共同位移後貨架須通過原檢查，才進入位姿複核。只有貨架未通過時即中止。
- **相對位置複核**用經 SHA-256 核對的 12/07 參考 RGB-D 與本輪 RGB-D，先以雙向光流補入貨架區外的背景角點，再從固定背景估算胸鏡旋轉。[位姿複核](active/shelf_stop.py) 另試算平移，限 1–6 mm、旋轉 ≤1°，且擬合點的三維殘差中位數須比只修旋轉低逾 0.5 mm。採用平移時，獨立背景與貨架兩區的中位殘差都須改善，否則中止。修正只用於本輪，底座和工位仍須固定。留出的背景點與貨架點分區複核，各區至少 18 組空間去重的深度配對，配對點在橫、縱方向各須橫跨畫面 15% 以上，殘差 P80 須同時 ≤2 px、≤4 mm。通過後以本輪深度重算架面與支撐區，再由 MoveIt 驗路。
- **偵手與續走**適用於空載左臂抬升、轉向，以及右臂到示教起點、接近、搬運和右腕回程。若手仍可見，但投影與當前姿勢及剩餘路徑均無衝突，可以繼續。前方預測衝突、腕鏡手框無法定位或影像短暫延遲時先停送，不繞手。空載左臂同段驗路、終點微調及停穩期間也適用。每次送出仍要求雙鏡曝光在 450 ms 內。單對影像晚到或投影計算中超過 450 ms 時只可暫停等待，超過 1 秒或資料無效仍鎖定。
- **雙鏡手部投影**在 shelf-auto 使用胸鏡 `hand_shapes` 與腕鏡 `wrist` 每筆可選的第四欄，都包含 21 個手部關鍵點和預測平移量，沿水平、垂直與斜向檢查當前及預測範圍，排除斜向移動時矩形的空角。手部被裁切時按當下及預測分別取矩形，向截斷側開放。輪廓退化、舊三欄腕鏡或純語意框仍查整框。雙端須同步更新，舊版接收端會拒絕四欄資料。手框與輪廓資料矛盾仍會停止。
- **一般路段暫停後**，雙臂停穩、路線無衝突且收到至少 6 對新雙鏡影像和 2 次新 SAM 語意辨識結果，從實測位置重驗路線並核對持袋狀態後即按本段規劃速度續走。沒有額外 5 秒等待或固定半速。持袋搬運（`carry_to_shelf`）的追蹤微調遇預測衝突也適用。暫停期間約每秒顯示原因或複核進度。空載左臂只續走未送路點，不發右臂或夾爪指令。腕鏡手框無法定位時不算淨空。除下述腕鏡印花歧義外，移動中的手臂、夾指或持袋與當前手部投影重疊仍會鎖定。
- **持袋印花歧義**僅限自動搬運中觀察臂靜止、胸鏡無手框、腕鏡單框有非退化地標且命中持袋投影、同時命中的右臂部件僅限手掌與夾指，且當前與預測位置的聯合框沒有碰到畫面邊界。[投影檢查](active/sweep.py) 用曝光時關節回授推算袋身中面，在 320 × 180 影像中要求框的四角距投影內緣至少 8 px。符合時立即停止續送，重疊期間禁止續走。單張無手影像不能解除停等，停穩後須重新取得至少 6 對新雙鏡影像與 2 筆獨立的 SAM3 清場結果，再驗路。此條件無法證明一定是印花，真實三維接觸風險不能據此解除。
- **停穩後再觀察**限 `right_approach`、`carry_to_shelf` 已暫停的路段。雙臂各軸速度連續至少 50 ms 不超過 0.045 rad/s 後，[Guard](active/hand_stop.py) 記住 14 軸姿勢。此時新出現的二維手部投影重疊會持續阻擋送出，解除後仍須重新累積清場證據。在此期間失去停穩或任一臂軸相對基準偏移逾 0.005 rad 都會鎖定。[固定工位流程](active/session.py) 不要求三維手位，二維重疊無法辨別接觸深度。
- **抬袋終點**僅在最終停穩階段已有至少 0.2 秒連續穩定的姿勢及夾持回授，且新手框投影與右臂連桿重疊時，才可保持夾持並等待。此時須雙鏡連續 5 秒無手且夾持與姿勢持續穩定，重新完成終點停穩檢查並驗路，再按規劃速度搬運。缺少穩定證據、姿勢漂移或掉夾都會鎖定。回合摘要 `active-review.json` 的 `hand_route_holds` 記錄暫停階段、所需淨空秒數及後續複核，`hand_image_holds` 另列影像延遲暫停。
- **階段交接與放袋**會核對兩臂靜止時的實測及命令姿勢、夾爪全行程和持袋投影。[印花複核](active/pouch.py) 要求在 450 ms 內取得三張相符的靜止胸鏡影像。單次看不到足夠印花可保留前次樣本，連續兩次缺失、擬合矛盾或姿勢超差則重新累積。最多嘗試七張，總時限 6 秒。只有手部無衝突、夾持穩定、落點與層板支撐區通過檢查，且袋底包絡估算高於層板 2–6 mm 時，才自動張爪。袋身納入檢查直到開爪回授通過。高度估算無法證明袋底接觸層板。
- **RViz 顯示**以 `held_pouch_pose` 和右爪正向運動學估計持袋姿勢，標為 `HELD / FK`。僅在胸鏡有唯一匹配時隱藏重複包裝框。回授過期或回合中斷後，最後估計標為 `LAST GRIP`，不能證明仍夾住物品。完成抬袋後會從起始點雲濾除取料位範圍內的點。跨推論顯示的三維框須符合相同鏡頭與追蹤 ID、中心相距小於 18 px 的新二維偵測（最多 480 ms），自原始結果起最多保留 2.4 秒。這只影響顯示，控制仍用 450 ms。工作站 domain 188 各 13 秒的唯讀觀測中，帶包裝框的更新從 66／227 增至 219／219。此比例衡量顯示連續性，未量測辨識準確率。

### 胸鏡遮擋與 Isaac 驗證範圍

- [胸鏡背景差分](active/background.py) 適用於未掛載雙鏡手部 Guard 的分支。在 320 × 180 畫面上，以分散的背景追蹤點估算平移和畫面內旋轉，四角最大位移限 0.35–2.75 px。只對齊原始參考影像，保留無來源邊界的原始差分。這項補償不改相機外參。
- [Temporal 三維配準](active/metric.py) 在可見基準點不足 75% 時，僅能沿用最近 1 秒內完整觀測的尺度作複核。未受遮擋的有效點須至少 500 個且達基準點的 50%。所有可見點加上可由機器人及已知袋體幾何解釋的缺失，須達基準點的 75%。新尺度與上次完整觀測相差不得超過 2.5%。部分觀測標為 `covered=true`，保留顯示，但不計入淨空，且無法授權 `--temporal-3d` 續走。
- 預設嚴格 [Isaac hand-route](sim3d/README.md#ros-2-上架與手部追蹤) 以雙鏡投影、立體地標預測、SAM3 語意與時效檢查決定停等。Thor 雙鏡點圖另供[袋面搜尋](sim3d/shared_semantics.py)。當前影像的印花定位失敗時，可將一秒內的舊袋面點重投影到當前 RGB，再試一次 PnP。須有足夠的近袋點、雙臂與右爪位置相符，且當前兩鏡均無手部遮罩。歷史點不能直接當成袋姿或延長動作許可。工作站單胸鏡備援沒有這組雙鏡點。
- 推正袋面並卸力後，[Film.inspect_unloaded](sim3d/film.py) 若無法定位印花，會沿原抬升路徑反向移回較低視角，再量一次。成功後回到原位，連續失敗則中止。[HandView](sim3d/hand_view.py) 在缺少當幀 SAM3 結果時，可用單一當前地標框與 250 ms 內的 SAM3 影像區塊比對，更新監看框與編號。此比對只影響顯示。
- [模擬夾爪回授](sim3d/hand_drive.py) 將每爪兩指的位置和速度分別取平均，對應控制器的半開度及其速度。搬運檢查也採兩指平均位移。左右指可能受力不均，平均開度不能證明雙側接觸或實機扭矩正常。手部路線的 120 Hz 迴圈每次執行兩個 240 Hz 物理子步，ROS 2 控制器為 100 Hz。
- [三包模擬](sim3d/isaac.py) 另列袋與先前上架袋的接觸 `bag_support_contacts`，以及手臂碰到先前袋子的 `previous_pouch_contacts`。袋間接觸本身不能證明穩定。三包依序完成、每包穩定且有層板承重、方向與排列合格、原始試驗通過，且無失敗、非預期包裝接觸、機臂碰撞或訪客接觸，才記 `placement_completed`。在 [dual-audit](sim3d/rgb_stock.py) 中，放袋前最多用 1 秒內的印花量測和工具位姿預測搜尋位置，仍須重新辨識當前影像。三包評分與單包偵手為不同試驗，均未驗證本批實機動作。

### 固定工位封存紀錄

12/08 21:50:13 回合 `20261208-215013-mpJ1RfLe` 的封存資料原缺少分散的背景深度配對。補入雙向背景光流後，400 個匹配點通過相對位置複核。背景有 143 組獨立深度配對，P80 為 0.647 px、1.391 mm。貨架有 58 組，P80 為 1.403 px、2.049 mm。21:52:22 回合 `20261208-215222-afsEYsqr` 原有 114／115 個背景匹配落在 5 px 內，仍因背景分布不足而中止。離線重播加入光流後有 414 個匹配點通過複核。

21:53:33 回合 `20261208-215333-3egbz3cI` 的深度配對影像，以三個補充尺度取得 87、92、95 個印花匹配點並通過一致性檢查。[胸鏡印花比對與尺度條件](active/README.md#胸鏡印花比對)

整批以隔離 ROS 2 Humble MoveIt 重播 21:50:13、21:52:22、21:52:54、21:53:33 四輪封存資料，分別檢查 7,961、8,075、8,124、8,306 個狀態，各保留 22／22 個示教點。四輪原始右肘 J4 均為 −0.001335 rad，重播觸發起姿鎖定。19:46 對照的右肘 J4 為 +0.010109 rad，未觸發鎖定，驗路共 8,238 個狀態。隔離測試 430 項通過。這些結果來自封存資料與隔離測試。

12/08 21:14:12、21:17:31 原於胸鏡偏轉檢查停下，封存資料以相對位置複核重播後，固定區分別通過 316、322 點，架面高度為 111.83、111.76 mm。隔離 ROS 2 Humble MoveIt 分別檢查 8,387、8,475 個狀態，兩筆均保留 22／22 個示教點與 4 mm 袋底模型間隙，下降、退爪與雙臂回程均通過。四組當晚唯讀相機資料均通過相對位置複核，旋轉估計為 0.7333°–0.7646°。兩輪封存的右肘 J4 皆讀到 −0.001335 rad，與 20:42 校正未動時相同，實機啟動仍須通過獨立的編碼器重測。本次驗證沒有啟動實機驅動或執行取放。

12/08 21:03:37、21:03:11 在前版離線重播分別補償 0.7353°、0.7459°，固定區通過 303、302 點。隔離 MoveIt 分別檢查 8,039、8,241 個狀態，兩筆均保留 22／22 個示教點及 4 mm 模型間隙。每輪只用一張深度影像，搭配各 30 張靜態 RGB 做敏感度檢查，合計 60 張均通過。兩輪另重播啟動檢查時，右肘 J4 仍在上次未動的位置，驅動啟動前即暫停。該版隔離測試 428 項通過。

12/08 19:46 回合 `20261208-194609-zIPfsuZB` 在搬運追蹤微調時，胸鏡整框與右爪左指投影重疊而鎖定。用末段回授和原手框可重現，當時未保存關鍵點輪廓，無法判定是否誤報。假設已停穩且路徑淨空，用該輪三次接近取料位的影像時戳估算，取得複核證據約需 2.98–3.18 秒。此估算未計入重新驗路時間。事後預覽只供比對，該輪起始點雲的取料位範圍內沒有可移除點。隔離 ROS 2 Humble 環境執行 `pytest test_*.py single/test_*.py`，405 項通過，另有 2 項警告。尚未實機重跑。

12/08 18:39 回合 `20261208-183922-LKgFBqlq` 在右臂接近取料位時兩次暫停後複核，隨後夾取並抬袋，因人手投影與右臂第 5 連桿重疊而鎖定。原始紀錄末尾只有兩對無手影像，無法驗證連續 5 秒淨空。用封存的手框、相機與末端姿勢重播，在假設已停穩的情況下，原始片段維持暫停。另補入合成無手影像與持續停穩條件後，40 對影像、5.066 秒才符合複核條件。隔離 ROS 2 Humble 環境執行 `pytest test_*.py single/test_*.py`，401 項通過。尚未實機重測續走、放袋或煞停距離。

12/08 18:29 回合 `20261208-182915-d3ThsjDM` 的背景原有 17／136 點在 5 px 內。離線補償 0.6043° 後，獨立背景與貨架共 191 點通過複核，同輪 30／30 張 RGB 通過，另三筆原已通過的回合結果不變。隔離 MoveIt 檢查 7,901 個狀態，保留 22／22 個示教搬運點，模型間隙 4 mm，雙臂回程均有解。

12/08 18:17 的 `shelf-auto` 回合 `20261208-181729-wFgRrFUq` 在 `left_observe` 終點微調（規劃上限 0.014 rad/s）因影像已達 455.5 ms 鎖定，雙鏡曝光相差 35.0 ms。下一組到達時前一組已達 464.607 ms。[離線回歸測試](test_hand_stop.py)使用原始兩組曝光時間戳及失敗時刻重現問題，修正後以模擬清場資料確認停穩和重驗前未送出指令。

12/08 17:49 的 `shelf-stop` 回合 `20261208-174958-nSXWMslm` 在 `right_approach` 因影像已達 464.2 ms 鎖定，下一次更新時前一組曝光已達 507.9 ms，當時尚未夾取。若舊控制器仍出力，先讓獨立支撐完全承接雙臂和物品，確認現場狀態後才可使用 `stop-supported RUN_DIRECTORY` 關閉原回合驅動。

## shelf-stop 固定工位上架

```bash
./hardware/retail_grasp/openarm-cod-test shelf-stop --verify-led --hand-stop
```

1. 確認胸鏡、底座與貨架仍在 12/07 18:54 的位置，雙臂紅燈停用、垂下且獨立支撐。貨架只留後包，第一包放在白桌示教位，長邊著桌、紅封口朝底座正 Y。人員退出雙臂可達範圍，確認盲區、線材及全程淨空，有人守實體急停後輸入 `READY`。
2. [量測與核對](active/shelf_stop.py)需要本機 `~/.local/state/openarm-cod-grasp/20261207-185415-y5tXk1mO/active-data` 的原始參考檔。程式核對固定工位與機器人模型，沿用胸鏡位姿，以本輪一組對齊 RGB-D 重算架面、後包及支撐區。無須雙鏡外參快取。預檢和夾取前的搬運預測須保留至少 19／22 個第一包示教點，並檢查下降、退爪及回程。依提示核對綠燈後輸入 `GREEN`，確認袋底有支撐、落點空出且人手已離開後才輸入本輪 `PLACE-XXXX`。
3. 右臂沿已驗證路段行進時，胸鏡預測手框若遠離手臂及持袋路徑可繼續。只與固定觀察臂投影重疊時，還須左臂命令固定、回授靜止且貼近目標。起步、抬左臂或無已驗路徑時偵手，腕鏡偵手無法定位、路徑可能相交或監看失效，都會鎖定停送。**手部風險鎖定後不繞行、不自動續走或開爪。** `RED` 只停止續送，已送短段仍可能移動。危急時用實體急停，禁止伸手測試。

```mermaid
flowchart TB
    subgraph WS["Workstation"]
        CLI["openarm-cod-test shelf-stop or shelf-auto"]
        Fixture["active.prepare / verify shelf and background"]
        Flow["shelf-auto / bidirectional optical flow outside the fixture"]
        Stop["Stop before drive enable"]
        Rotation["shelf-auto / SHA-256 checked RGB-D / background rotation / fixed optical center"]
        Relative["Independent background and shelf RGB-D / at least 18 depth pairs per region / angle logged"]
        Print["stationary_print / depth-paired image / later RGB confirms recovery candidates"]
        Plan["Measure shelf from current RGB-D / offline MoveIt"]
        Watch["single.hand_watch / predicted hand boxes"]
        Viewer["single.map_viewer / ROS domain 188"]
        Boxes["relative_boxes.preview_objects / matched 2D tracks / 2.4 s display limit"]
        RViz["RViz / display only"]
    end
    subgraph NUC["OpenArm NUC / openarm-dev / cameras 4 / control D"]
        Cams["D415 camera1 + fixed_left"]
        Scan["single.capture --supported-start --shelf-depth"]
        Relay["active.hand_stop relay"]
        Guard["Active / RouteSweep / Guard.stop_only"]
        Auto["shelf-auto / wait_clear + revalidate / confirm_release"]
        Endpoint["LiftEndpoint / stable final dwell and grip / right arm link projection"]
        Rejoin["Resume at planned rate / includes loaded carry tracking correction"]
        Check["visible_clear / current pose and remaining sweep"]
        Boundary["stationary_sweep / both arms, full gripper travel and pouch until verified open"]
        Lift["Empty left_observe or left_aim / validation, endpoint trim and dwell"]
        Gap["Image age over 450 ms and up to 1 s / hold only"]
        Manual["shelf-stop / latched stop / PLACE code"]
        JTC["Arm and gripper controllers"]
    end
    CLI -->|"SSH / nuc.py shelf-depth"| Scan
    Cams -->|"/camera/camera1/aligned_depth_to_color/image_raw/compressedDepth + RGB + CameraInfo"| Scan
    Scan -->|"SSH / data.npz + native.urdf"| Fixture
    Fixture -->|"both pass / original chest pose"| Print
    Fixture -->|"only background fails / shelf-auto only"| Flow
    Fixture -->|"both fail and shared shift check passes / shelf-auto only"| Flow
    Fixture -->|"only shelf fails"| Stop
    Flow -->|"background tracks outside fixture / shelf excluded from fit"| Rotation
    Rotation -->|"relative camera pose for this run"| Relative
    Relative -->|"relative geometry passes / P80 at most 2 px and 4 mm"| Print
    Print -->|"consistent pouch projection from depth-paired image"| Plan
    Plan -->|"SSH / request.json + plan.json / OPENARM_SHELF_STOP=1"| Guard
    Cams -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed via SSH"| Watch
    Watch -->|"SSH / stamps, boxes and hand_shapes / 21 landmarks per view plus translation"| Relay
    Relay -->|"hand-state.json"| Guard
    Guard -->|"OPENARM_SHELF_AUTO=1"| Check
    Check -->|"clear route / hand absent or confirmed outside"| Auto
    Auto -->|"normal hold / stationary, 6 fresh pairs, 2 SAM updates and grip check"| Check
    Guard -->|"shelf-auto / stationary lift only"| Endpoint
    Endpoint -->|"both views hand-free for 5 s / repeat dwell"| Auto
    Auto -->|"revalidated after hold"| Rejoin
    Rejoin -->|"checked profile"| Guard
    Auto -->|"stage transitions and release"| Boundary
    Boundary -->|"stationary profile only"| Guard
    Guard -->|"OPENARM_SHELF_AUTO=0"| Manual
    Guard -->|"shelf-auto / recoverable phase only"| Gap
    Gap -->|"hand_image_gap_hold / no publication"| Auto
    Auto -->|"clear and stationary"| Lift
    Lift -->|"revalidate unsent left knots / RGB age at most 450 ms"| Guard
    Auto -->|"checked route and release decision"| Guard
    Manual -->|"operator confirmation"| Guard
    Scan -->|"data.npz via SSH"| Viewer
    Watch -->|"RGB overlays"| Viewer
    Viewer -->|"/single_pouch/rgb/{camera1,fixed_left}"| RViz
    Viewer -->|"/single_pouch/{t0,live}/surface"| RViz
    Guard -->|"events.log / held_pouch_pose + lift status"| Viewer
    Joints["NUC /joint_states"] -->|"SSH / right gripper FK"| Viewer
    Viewer -->|"3D results + detections / HELD or LAST GRIP"| Boxes
    Boxes -->|"/single_pouch/preview"| RViz
    Guard -->|"/{left,right}_joint_trajectory_controller/joint_trajectory"| JTC
    Guard -->|"/right_gripper_controller/commands"| JTC
```

12/07 的 18:32、18:37、18:54 三筆封存 RGB-D 在隔離 MoveIt 重播均保留 22／22 點，通過下降、退爪和雙臂回程規劃。18:54 搬運路徑的 3,501 個取樣點搭配 12 個合成胸鏡手框，2 個可繼續，10 個觸發停送。這些結果未驗證實機取放、真人偵測率或煞停距離。

## auto-pick 取放預檢

```bash
./hardware/retail_grasp/openarm-cod-test auto-pick --verify-led --hand-stop
```

程式先檢查 `~/.local/state/openarm-readiness/survey-mount.json`。有可讀符號連結時，由 [auto_pick.cached_mount](active/auto_pick.py) 解析其原始採集回合，重新核實唯一資料、anchor SHA、兩組留出、成功空手回程及釋放紀錄，再以該固定解析路徑進入 active 預檢；核對失敗即退出。安裝或場景改變須停止並重新 `survey-lift`。

沒有可用外參時，`auto-pick` 直接退出並保留已有 RGB，不會替操作者啟動 survey。重新標定須另執行 `survey-lift --verify-led --hand-stop`，完成空手回程、釋放與 `--finish` 核對後，再自行呼叫 `auto-pick`。本批離線候選不是有效快取。

active 預檢仍要求雙臂紅燈停用且有獨立支撐。依提示將第一包放在 **active 白桌示教位**，手撤離後才輸入該取放回合的 READY。程式重新預檢並抬起後複核雙鏡幾何，取料沿用人工預放示教位置，沒有預夾微調。相對尺度預覽不提供運動授權，取放仍須標定及尺度檢查。

```mermaid
flowchart TB
    subgraph WS["Workstation · CLI preflight"]
        Entry["auto-pick --verify-led --hand-stop"]
        Cached["survey-mount.json symlink / cached_mount validates original empty return and release"]
        Stop["Missing or invalid verified cache · exit / no arm command / no automatic survey"]
        Active["Resolved OPENARM_RGB_MOUNT / fresh active preflight"]
        Manual["Separate explicit survey-lift command / attended empty observation"]
        Check["--finish / unique RGB poses / heldouts / original return and release evidence"]
        Entry --> Cached
        Cached -->|"verified cache only"| Active
        Cached -.->|"missing or invalid"| Stop
        Manual --> Survey
        Check -->|"validated mount only / operator invokes auto-pick again"| Entry
    end
    subgraph NUC["NUC openarm-dev / cameras 4 / native driver domain D"]
        Survey["Empty survey / checked left JTC windows / operator-coded return and release"]
        Pickup["READY + GREEN / raised stereo check / taught pouch pickup"]
        JTC["Existing left and right JTC / right gripper controllers"]
        Pickup -->|"guarded trajectory and gripper topics"| JTC
    end
    Survey -->|"RGB and completion records over SSH"| Check
    Active -->|"verified preflight / operator heartbeat"| Pickup
```


21:15 的獨立 legacy 回合 `20261207-211513-HzBooXY7` 在 `fold_and_raise` 因左第七軸殘差約 0.0332 rad 停止，當時實測左腕未跟隨命令。新版會記錄未收斂軸與目標／實測／補償值，這是診斷補強，尚未驗證該硬體跟隨問題已解決，也尚未完成 auto-pick 實機兩階段取放或停距驗收。

本批 280 項 unittest 與 20 項 pytest 通過，隔離 ROS 2 假硬體完成單包抓放與回程控制流程，CLI 模擬 SSH 的成功與拒絕分支均通過。假硬體不驗證實體接觸、左腕跟隨、實際停距或兩階段現場操作，尚未實機驗收。

## 雙鏡 RGB 安裝標定入口

`mount-rgb` 檢查或採集胸鏡與左腕鏡，既有 `fixed_left` 名稱保留。下列 `CAPTURE_DIRECTORY...` 請換成已有實機 RGB 採集目錄，每組含 `data.npz` 與 `native.urdf`。

```text
./hardware/retail_grasp/openarm-cod-test mount-rgb --live
./hardware/retail_grasp/openarm-cod-test mount-rgb --seek 120
./hardware/retail_grasp/openarm-cod-test mount-rgb --seek 120 --collect
./hardware/retail_grasp/openarm-cod-test mount-rgb --collect
./hardware/retail_grasp/openarm-cod-test mount-rgb --inspect CAPTURE_DIRECTORY...
./hardware/retail_grasp/openarm-cod-test mount-rgb --finish SURVEY_POSE_DIRECTORY
./hardware/retail_grasp/openarm-cod-test mount-rgb CAPTURE_DIRECTORY...
```

`--live` 先檢查雙鏡共同紋理與視差，失敗即結束，沒有編碼器查詢或使能。`--collect` 必須在有人值守的終端，每筆輸入 `SAMPLE` 才取 RGB 與停用狀態的編碼器。依既有停用示教程序，雙臂獨立支撐並停穩後採集，入口不會抬臂。`--inspect` 只查既有資料可用性，不求外參。直接傳資料目錄才估計外參，至少六個不重複姿勢，保留兩組檢查，還須有非平面共視與多軸姿態支持。

`--seek 120` 在每次搜尋最多等待 120 秒，沒有共視會繼續觀察直到超時。只有連續三組穩定共視，且相對已收資料為新角度、具有足夠旋轉軸支持，才選中樣本。這是在影像中挑取已觀測角度，不會控制實機轉動，也不提供停臂保護。`--seek 120 --collect` 仍限停用示教與雙臂獨立支撐，先輸入一次 `SURVEY`，其後對合格角度自動讀 RGB／停用編碼器，最多 12 次，不必每組輸入 `SAMPLE`。單獨 `--collect` 保留逐組 `SAMPLE`。任一搜尋超時即結束，未通過共視不查詢編碼器。

[single/rgb_mount.py](single/rgb_mount.py) 將輸出放入新的 `~/.local/state/openarm-readiness/d415-mount-*`。一般採集的 `mount-candidate.json` 僅為候選，跨視角與留出檢查通過後才寫 `mount.json`。`survey-lift` 成功回程後會以 `--finish` 核對 `active-data/rgb-poses`，至少六組有效姿態通過才建立 `survey-mount.json` 連結供下次 active 自動選用，不會藉此使能。驗證過的多視角標定可在起始共視不足時，以 SHA 綁定的固定胸鏡標定點重新辨認尺度；抬起後仍須三次新雙鏡幾何複核，名義安裝與相對預覽都不能替代。

標定採集與 `survey-lift` 的 RGB 姿態保存共用腕姿去重條件。最後兩組只作留出檢查，其餘訓練集選共同參考，使 FK 與 RGB 旋轉軸矩陣第二奇異值的較小者最高，雙者仍須達到 0.18。[single/fk_bundle.py](single/fk_bundle.py) 用純 RGB 跨視角共有特徵、內參與實測 FK，聯合求解一組固定胸鏡與腕鏡外參，不逐幀修正 FK。每個訓練視角的重投影 P90 均須 ≤2 px，再通過既有 2° 旋轉、留出與尺度檢查，才可輸出合格外參。

`~/.local/state/openarm-readiness/fk-1458` 的 14:31／14:58 實測資料回放，最差訓練視角 P90 為 12.90／12.66 px，均拒絕，沒有合格外參。`tests.log` 的 284 項原生與 37 項單包測試通過。這些是求解與拒絕分支驗證，尚未完成標定或本批實體取放驗收。

最新 `~/.local/state/openarm-readiness/fk-1524/replay.log` 對 15:24 實體資料事後求解，最差訓練視角 P90 為 2.056 px，仍超過 2 px，沒有合格外參。本批只有離線修改與重播，沒有新實體動作。

```mermaid
flowchart LR
    subgraph NUC["NUC openarm-dev · domain 4 · no enable or motion"]
        RGB["camera1 + fixed_left · RGB / CameraInfo"]
        Enc["Disabled stationary encoder capture · SAMPLE or authorized SURVEY"]
    end
    subgraph WS["Local workstation · rgb_mount"]
        Live["--live · three paired RGB checks"]
        Seek["--seek · wait for three stable novel views / timeout · no arm command"]
        Capture["--collect or recorded real capture directories"]
        Inspect["--inspect · input checks only"]
        Unique["Shared wrist-pose deduplication · six or more distinct poses"]
        Basis["Training poses only · maximize min(FK, RGB) second singular value · ≥0.18"]
        Bundle["fk_bundle · RGB tracks + measured FK / one fixed chest and wrist transform"]
        Pixels["Every training view · reprojection P90 ≤2 px"]
        Rotation["Existing rotation residual ≤2 degrees"]
        Reject["Rejected diagnostic · no validated extrinsic output"]
        Fit["Two untouched holdouts / metric triangulation and cross-view checks"]
        Output["Candidate then checked mount.json · no actuation"]
        SurveyData["Completed survey-lift rgb-poses · after confirmed return"]
        Pointer["survey-mount.json · next-run selection only"]
        Capture --> Inspect
        Capture -->|"solve mode only"| Unique
        Unique --> Basis
        Basis -->|"training-only initialization"| Bundle
        Bundle --> Pixels
        Pixels -->|"all training views pass"| Rotation
        Pixels -.->|"14:31 / 14:58 · 12.90 / 12.66 px"| Reject
        Rotation -->|"rotation checks pass"| Fit
        Fit -->|"checks pass only"| Output
        SurveyData -->|"--finish / qualified views"| Unique
        Output -->|"--finish passes only"| Pointer
    end
    RGB -->|"SSH tidybot_openarm · paired JPEG / K / stamps"| Live
    Live -->|"overlap passes before encoder query"| Capture
    RGB -->|"paired RGB / observed optical orientation"| Seek
    Seek -->|"--collect after SURVEY · accepted sample only"| Capture
    Enc -->|"RGB-only capture bundle / native.urdf"| Capture
```

證據在 `~/.local/state/openarm-readiness/rgb-route-20261207/mount-1955`。`live.log` 為即時 0／32 共同點，既有七組不重複影像亦未達共視門檻，尚未完成外參。`inspect.log` 保存拒絕原因，`checks.log` 的四項選定測試通過、三項未選入。這些驗證輸入與拒絕行為，沒有完成實機動作或尺度驗收。

最新 `--seek` 實拍連續觀察約七秒、36 組，無共視時持續等到超時，未選中可採樣角度。紀錄在 `~/.local/state/openarm-readiness/rgb-route-20261207/split-1796645211548/seek.log`，本批十項測試通過。這項測試沒有抬臂、停臂或完成標定。

[single/relative_rgb.py](single/relative_rgb.py) 是純離線相對幾何診斷，將前九組雙鏡約束與腕鏡跨視角約束依觀測數平衡，最後兩組只作留出，僅輸出候選 JSON，沒有寫入 mount 或動作授權。

```bash
PYTHONPATH=hardware/retail_grasp python3 hardware/retail_grasp/single/relative_rgb.py \
  SURVEY_POSE_DIRECTORY --external OTHER_SURVEY_POSE_DIRECTORY --wrist-map --out NEW_DIAGNOSTIC.json
```

加入 `--wrist-map` 後，[腕鏡重定位](single/wrist_map.py) 以中柱胸鏡高約 60 cm、下俯 45°，以及夾爪馬達上方約 10 cm、朝前的腕鏡作為估計初值。胸鏡前偏 45 mm 沿用舊估計。每個地標至少以四個腕鏡視角做 DLT 三角測量，查詢時僅用腕鏡做 PnP，再用胸鏡核對投影。私有紀錄 `~/.local/state/openarm-readiness/relative1612` 的 `map.log` 顯示，15:24 九組建圖、兩組留出均通過。套到 14:58，固定外參 0／12，逐幀重定位 12／12 通過投影與 10 mm 深度分布檢查。反向建圖的 `reverse.log` 為 0／11，沒有可供 `auto-pick` 沿用的合格外參。

[single/planner.py](single/planner.py) 在 active 取放抬臂前，依既有袋與目標位置在腕鏡的可見性、左手距離與畫面邊界餘量選觀察位，保留路徑與碰撞檢查。[離線放置重播](single/placement_replay.py) 假設兩輪胸鏡與貨架未移動，以 124 個共同錨點修正相對點圖，再把胸鏡光軸深度分別偏移 0、−22、+22 mm。每次連架面一起重建時，原視角能完成 1／3 組規劃，新視角能完成 3／3 組（`plan.log`、`again.log`）。

**固定架面檢查未通過。** 以零偏移時的估計架面為基準，三組預測袋底間隙依序為 +4.0、+20.5、−19.2 mm。最後一組預測袋底與架面交疊 19.2 mm。這些數值來自離線幾何計算，未量測實體接觸。`deck/report.json` 的 `passed` 僅表示當組規劃完成，另記錄 `fixed_deck_gap_mm` 與 `fixed_deck_overlap`。任一組規劃失敗或交疊，重播程式即回傳退出碼 1。從倉庫根目錄重播，輸出目錄須尚未存在。

```bash
cd hardware/retail_grasp
y="$HOME/.local/state/openarm-readiness/relative1612"
PYTHONPATH=.:single OPENBLAS_NUM_THREADS=1 python3 single/placement_replay.py \
  ~/.local/state/openarm-cod-grasp/*145839*/active-data \
  ~/.local/state/openarm-cod-grasp/*152400*/active-data/rgb-poses \
  "$y/map.json" "$y/initial/relative-scene.npz" "$y/repro-new"
```

`~/.local/state/openarm-readiness/dual1524/geometric.json` 的 15:24 留出兩組各有 64／71、135／136 立體內點，另輪 14:58 資料則 0／12 組一致。這是單回合內相對幾何支持，跨回合失敗，沒有合格外參。`static.log`、`replay.log` 是封存投影檢查，沒有新實體動作或安全證明。 `final-tests.log` 的 288 項原生與 37 項單包測試通過；`live-budget.log` 的舊 Isaac 105 筆觀測全部超過 450 ms，若套用 live 時限皆為 HOLD，不能將該暫停模擬的三維判定當成實機即時能力。

```mermaid
flowchart LR
    subgraph WS["Workstation · offline relative_rgb audit"]
        Saved["Archived paired RGB / K / measured FK / source SHA"]
        Train["First nine paired views + wrist-to-wrist tracks / observation-count balancing"]
        Candidate["Relative fixed-transform candidates"]
        Held["Two untouched heldouts / separate recording counterexample"]
        JSON["Diagnostic JSON / motion_authority=false / no mount output"]
        Saved --> Train --> Candidate --> Held --> JSON
        Train -->|"--wrist-map / training views only"| Map["DLT wrist landmarks / at least four views per point"]
        Map --> PnP["Query wrist PnP / stereo reprojection and depth spread"]
        Saved -->|"held-out or external wrist RGB"| PnP
        PnP -->|"diagnostics only"| JSON
        JSON -->|"map.json / candidate transforms only"| Replay["placement_replay.py / static scene / optical Z ±22 mm"]
        Saved -->|"capture and training poses / relative-scene.npz"| Replay
        Replay -->|"station.plan / request.json / planning_only"| View["laiting-isaac-verified-control:humble / placement_view / domain 189"]
        View -->|"PLAN_RESULT / moveit.log"| Report["check_plan / compare_deck against nominal deck / report.json / no driver"]
    end
```

## 原生左臂觀察階段覆核

`observe-lift` 做空手單一觀察位，`survey-lift` 另自動走多個已驗路的候選角度並採集，兩者不抓袋，均須人工確認回程。

```bash
./hardware/retail_grasp/openarm-cod-test observe-lift --verify-led --hand-stop
./hardware/retail_grasp/openarm-cod-test survey-lift --verify-led --hand-stop
```

本輪會自動啟動 domain 188 的 RViz，顯示不提供動作授權。`survey-lift` 最多嘗試八個候選角度。若取景或端點補償 profile 在送出前碰撞，不送出該 profile，待實測姿態停穩且 MoveIt 確認當前姿態無碰撞，才略過該候選。下一段從實測姿勢檢查直線或限幅中繼，返回中心不可行時保留當前姿勢，返回支撐位可使用既有且重新驗碰的 shoulder bypass；起點有碰撞仍中止。停穩時由 [raised_rgb](single/raised_rgb.py) 以既有 JointState 夾住曝光，保存通過序號、內參、時間與靜止檢查的 RGB 姿態。背景採樣不延後偵手檢查。

八個 survey 候選只改左 J2／J5／J7，J6 保持中心角。新版依 `4,1,8,3,5,6,7,2` 相鄰逐段驗路，最後回中心，正常路線共九段，取代逐角回中心的十六段。`fk-1524/views.log` 以 15:24 固定場景、零 trim 驗證 9／9 條連線為 DIRECT。這只驗證該場景的離線路徑，不代表已執行新版實機掃視或完成標定。

此模式不依賴 `OPENARM_RGB_MOUNT`，只採新雙鏡 RGB 與回授，不讀深度流。[observer_trial.check_fixture](active/observer_trial.py) 不呼叫印花模型，以既有胸鏡三維外參將保留袋區與包裝代理投影至影像，排除袋區後，分別要求保留區投影外固定背景、投影內但袋區外固定貨架皆有足量、分布足夠且位移穩定的 RGB 匹配。原始 RGB、相機 K／解析度及 `20261207-185415-y5tXk1mO` 參考檔案 SHA 檢查保留，沿用該回合的固定碰撞盒與加大的袋區禁入範圍。**舊場景當時使用過深度**，新 RGB 一致性不是重新量測三維淨空。一般實物取放仍保留印花嚴檢、mount、共視與獨立尺度門檻。

操作者須確認仍是 12 月 7 日 18:54 的同一貨架、底座、支架及走線，並現場確認抬升盲區、整段去程及回程淨空。雙臂停用且有獨立支撐時，依 READY／GREEN 及既有預檢啟動。**雙臂皆會使能並接管**，只有空手 `left_observe`／`left_aim` 的後續短段發給左 JTC，右臂及夾爪不續送指令。沒有一般物體三維避障，不能從垂姿、可見畫面或離線成功推定本次可啟動。

[active/lift.py](active/lift.py) 在每次 publish 前核對回授、已驗證掃掠、雙鏡 freshness、左臂限定及短段零速終點。觀察動作中任一鏡見手仍鎖定後續短段。只有到位靜止、等待回程碼時的偵手改為禁止發布並註銷舊碼，清場後另發新碼，沒有自動送出回程。這不能取消已送 JTC 段，也不代表立即煞停或停穩，停距尚未驗證。`observe-lift`／`survey-lift` 固定使用 `--hand-stop`，沒有 `--temporal-3d`；兩旗標仍互斥，純 RGB 不授權一般物體三維放行。

20:26:19 的失敗紀錄沒有保存當下兩鏡時差。後續實測重現兩鏡「最新一張」回呼交錯導致的時間差誤判。修正後，各鏡保留最多八筆已成功解碼曝光戳，時間閘門從同一份快照挑最新完整配對，差不超過 45 ms、年齡不超過 220 ms，啟動也會等待配對。只有時間檢查可用仍新鮮的較早配對，警報與覆蓋仍看最新影像；斷流、解碼錯誤及來源健康失敗不會被歷史配對掩蓋。

單點觀察或多角度採集完成後持續偵手，終端提供本輪 `RESUME-XXXX`。靜止等待時若偵手，禁止發布、舊碼立即失效；停穩且六組新雙鏡、滿一秒與兩組新 SAM3 證據確認清空後，才重新發碼。操作者重新確認回程、支撐與線材淨空後輸入新碼，重新驗路才可回程，原本 120 秒總期限不因重新發碼延長。逾時不自動回位，動作中的偵手仍鎖定。`RED` 中止續送，危急使用實體急停，禁止真人伸手測試。

```mermaid
flowchart LR
    subgraph WS["Workstation · attended observe-lift"]
        RGB["New dual RGB / CameraInfo / exposure joints · no depth stream"]
        Old["SHA-pinned 18:54 reference RGB and geometry · historical RGB-D source"]
        Exclude["Existing chest extrinsic + K · project occupied keepout and pouch proxy"]
        Zones["Stable matches in BOTH fixed background and shelf outside pouch region"]
        Check["observer_trial.check_fixture · raw RGB / K / size / SHA · no print model"]
        Viewer["Automatically launched RViz · domain 188 · display only"]
        Preview["Read-only hand_watch --preview · no state writer / no control channel"]
        RGB --> Check
        Old --> Check
        Old --> Exclude
        RGB --> Zones
        Exclude -->|"exclude bag region from matching"| Zones
        Zones --> Check
        Check -->|"active/display.sh"| Viewer
    end
    subgraph NUC["NUC openarm-dev / controllers domain D / cameras 4"]
        Client["active.client.Planner · local stdin/stdout"]
        Planner["Same-container active.worker / MoveIt · domain 191 · fixed scene and self collision"]
        Lift["Empty left_observe / left_aim · Lift publication guard"]
        Angles["survey-lift · 4,1,8,3,5,6,7,2 then center / nine checked spans"]
        Reject["Unsent observer or trim profile rejected · hold / measured standstill / clear start"]
        Hand["Dual-camera hand-stop · fresh evidence / any hand veto"]
        Decoded["Latest decoded RGB / up to eight stamps per camera"]
        Pair["Newest complete timing pair · skew ≤45 ms / age ≤220 ms"]
        Health["Latest-image alarms / coverage / stream and decode health"]
        Left["/left_joint_trajectory_controller/joint_trajectory only"]
        Wait["Stationary return wait / RESUME-XXXX / total 120 s / publication forbidden"]
        ReturnHold["Hand while waiting · revoke code / new clear evidence / issue NEW code"]
        Latch["RED / timeout / veto · no more windows · queued motion remains"]
        Decoded --> Pair
        Decoded --> Health
        Pair -->|"startup wait and each lift check"| Lift
        Health -->|"latest alarms remain authoritative"| Lift
        Hand --> Lift
        Lift -->|"checked short windows · no right or gripper publishes"| Left
        Left -->|"observe-lift"| Wait
        Left -->|"survey-lift / checked candidates only"| Angles
        Angles -->|"connect / validate"| Client
        Client <-->|"stdin/stdout"| Planner
        Client -->|"DIRECT / bounded via / checked shoulder bypass for support return"| Angles
        Angles -->|"collision before publication"| Reject
        Reject -->|"clear measured start / skip candidate"| Angles
        Reject -.->|"moving or colliding start"| Latch
        Angles -->|"stationary capture complete"| Wait
        Wait -->|"stationary hand detection"| ReturnHold
        ReturnHold -->|"six pairs / two SAM3 / ≥1 second clear / still before deadline"| Wait
        Wait -->|"current code / checked return"| Lift
        Lift -.->|"failure"| Latch
        Wait -.->|"not confirmed"| Latch
        Latch -.->|"after watcher stops / same live viewer and session only"| Preview
    end
    Preview -->|"PREVIEW labels only · latch remains"| Viewer
    Check -->|"operator confirms same layout and all blind paths clear / READY + GREEN"| Lift
```

14:24 回合 `20261208-142417-xDlor9l7` 的 `inconsistent pouch candidates` 源於兩個高支持印花尺度中心相差約 17 px，舊空手流程只在三個尺度都提供足夠支持時容許這種分歧。新固定背景分區檢查在該筆原始資料得到 275 個穩定匹配，隔離無網 MoveIt 規劃共 3,573 次檢查，抬升量約 0.199843 m。另三筆封存資料各有 231／278／236 個固定匹配通過，同次 30 張胸鏡 burst 全通過，各有 244–276 個匹配。獨立注入 16 px 整體平移及固定貨架區平移，分別被背景與貨架檢查拒絕，取放印花單幀仍拒絕原歧義影像。13:52 成功資料與本次重播的 chest、scene、obstacles 及模式欄位一致，沒有縮小固定碰撞範圍。本批 282 項原生與 35 項單包測試通過，證據在 `~/.local/state/openarm-readiness/survey-fixture-20261208-wPFSsHeN/replay.log` 及同目錄紀錄。這是原始觀測與離線規劃重播，尚未重新實機動作。

本批 258 項單元測試通過。19:41／19:45 兩筆純 RGB 資料在真正 MoveIt 中，各自去程及回程均檢查 460 點；NUC 雙鏡偵手另完成 30 對無馬達測試，這些是先前驗證。前批 18:54 真實紀錄的 591 筆左手投影均未落入胸鏡，135 段當次路徑另做離線核對，仍是觀察盲區證據，沒有因此取得停距或避人保證。

本次時序修正另有 260 項單元測試通過。`~/.local/state/openarm-readiness/rgb-route-20261207/split-1796645211548-lift-sync` 的 NUC 真影像唯讀測試約 18 秒、1,468 輪，舊最新張比較拒絕 339 輪，新配對檢查為零。這只比較時間閘門，未移動或釋放馬達，也未量測實機停止或人手介入反應。

最新 `20261207-203405-684klWzJ` empty 實機回合有 `reached left_observe`，隨後因 `SAM3 worker timeout` 記錄 `hand_stop_latched`／`interrupted`，未進入夾取或完成回程。停止 watcher 後，若本輪 RViz 仍在且 session 相符，會自動啟動 `hand_watch --preview` 的唯讀辨識並標示 PREVIEW。此程序不寫 NUC `hand-state.json`、不續傳動作或偵手停止通道，原停止閂鎖保留；持續顯示不是恢復控制。

本批 260 項 unittest 與 17 項 pytest 通過。domain 188 唯讀訂閱十秒，174／174 則訊息只含一個 P1 空間目標，76／76 組不同曝光的雙鏡畫面經印花比對使用同一 ID，僅驗證當前單袋場景。另一次七十秒診斷有 533 對、48 次 SAM3、最長 1,522.7 ms 未逾時，該診斷在加入跨鏡印花核對前，不能當作新版整體時限或停臂保證。私有證據在 `~/.local/state/openarm-readiness/rgb-route-20261207/sam-203405` 與當輪紀錄。

## 單包取料與手部暫停限制

auto-pick 通過既有外參快取核對後，使用以下 active 命令。操作者依該取放回合的 READY 提示先放好第一包並撤手，獨立呼叫此命令同樣須有通過驗證的 mount。

```bash
./hardware/retail_grasp/openarm-cod-test run --route active --payload package --verify-led --hand-stop
```

抬腕後由 [active/raised_check.py](active/raised_check.py) 以三組新曝光核對雙鏡配對、標定重投影與機器人停穩，通過才進入示教取料路徑。夾前不做位置微調，也不改示教取料位；夾取後既有袋姿修正流程保留。任一相機／幾何核對不足即等待或拒絕，不把看不到袋子當作新的抓點估計。

active `--hand-stop` 在有效標定後抬臂，由 `observation_center` 選擇觀察位，完成取放預檢及三組雙鏡複核後，於取料與搬運期間保持該左腕觀察位，不為再次搜尋取料印花調整左腕。人工預放的示教取料、夾取後袋姿修正、PLACE 及確認回程保留；視野或新鮮度不足仍拒絕。

初次提袋搬運使用 [taught-route.json](taught-route.json) 第一包的 22 個 `carry` 節點作參考。前包或現場幾何擋住舊末段時，從最後可用節點接到本輪依槽位求出的架前姿勢，架高不寫死。人手暫停解除後，帶袋的 `carry_to_shelf` 從實測姿勢依序重驗未送出的節點，不重播已走過的路段。詳見[離線重播與限制](active/README.md#示教搬運與中斷重播)。

[active/hand_pause.py](active/hand_pause.py) 在 `taught_start`、`right_approach`、`carry_to_shelf`、`return_wrist` 四段特定 transit，對未執行路段的人手交會停止續送，包含第一次送出或替換路點前的新交會。沿原路續行須停穩、至少六組新雙鏡、滿一秒及兩組新 SAM3 證據確認手已離開剩餘路線，才從實測姿勢重驗並續行，最多等待三十秒。

右臂停穩後，雙鏡持續確認一隻近乎靜止的手擋路時，規劃器才將手盒暫加到 MoveIt 嘗試一次繞行。空爪 `right_approach` 保留所有未送出的節點，帶袋 `carry_to_shelf` 可延後重接，但須保留終點。候選須通過雙鏡投影、三維手盒、時序預測與整條指令曲線驗碰。無可用候選則繼續等待清場，逾時或故障仍中止。離線合成手盒重播有一例停等、一例繞行，僅查首個預測窗與全段靜態掃掠。詳見[繞行條件與重播範圍](active/README.md#示教搬運與中斷重播)。

僅在 `hold_observer` 左臂保持不動、右臂處於上述可恢復 transit 時，固定觀察臂的手框視線重疊可轉為暫停，不直接推定實體接觸。此時左臂各軸速度須 ≤0.045 rad/s，暫停姿勢漂移須 ≤0.005 rad，兩鏡都清空後仍須重新驗路。右臂當前重疊、觀察臂漂移、缺姿勢或健康故障仍鎖停，不套用這項暫停例外。

動態判定僅使用 hand，沒有恢復一般 RGB 移動前景避障。右臂當前交會及不符固定觀察臂例外的重疊、缺投影、觀察抬臂、接觸階段、斷流及健康故障仍鎖定，已鎖定錯誤不由無手畫面解除。已送出進度與實測姿勢共同排除確實走過的路段，保留未送出的路點、重複姿勢的後續回訪及插補重疊，不只依時間刪路線。手仍可見但與重驗後完整路線分離時可繼續覆核。此為研究功能，未驗證實體停距，不可伸手測試。

```mermaid
flowchart LR
    Mount["Validated survey mount + reobserved static landmarks"] --> Raised["Raised wrist · three fresh calibrated stereo checks"]
    Human["Operator preplaces pouch at registered taught feed"] --> Pickup["Existing taught pickup · no pregrasp position adjustment"]
    Raised --> Observer["Select and hold raised observer · taught pickup / no second print search"]
    Observer --> Pickup
    Pickup --> Held["Existing held-pouch correction"]
    subgraph NUC["NUC openarm-dev / active session domain D / cameras 4"]
        Future["HAND_TRANSITS · future hand conflict / including before first window"] --> Hold["Stop new windows / measured standstill / fresh paired evidence"]
        Hold -->|"original clearance conditions"| Recheck["Revalidate remaining phase from actual pose"]
        Cones["SAM3 + MediaPipe projection veto / qualified hand3d timed sweep / exposure FK"]
        ObserverOverlap["hold_observer only / left fixed / recoverable right transit / speed ≤0.045 rad/s / drift ≤0.005 rad"]
        Publish["Player · normal validate and live guard before JTC / gripper topics"]
        Cones -->|"no remaining-route conflict / six pairs + two SAM3 / ≥1 second"| Hold
        Cones -->|"fixed observer-only overlap"| ObserverOverlap
        ObserverOverlap -->|"pause / both views must clear / revalidate before send"| Hold
        ObserverOverlap -.->|"observer drift or current right-arm overlap"| Latch
        Recheck --> Publish
        Fault["Current intersection / unknown projection / observer phase / stream or health fault"] --> Latch["Terminal stop · queued commands remain"]
        Client["active.client.Planner · local stdin/stdout"]
        subgraph Worker["Same openarm-dev container · active.worker / MoveIt · domain 191"]
            Reference["taught-route.json / packet 1 / 22 carry knots"] -->|"initial transfer / checked prefix"| Join["Connect to current slot standoff"]
            Join --> Validate["Revalidate remaining profile · fixed scene + self + carried pouch"]
            Client -->|"refine / measured q + unissued carry suffix"| Rejoin["follow_knots / rejoin clear successor"]
            Rejoin --> Validate
        end
        Hold -->|"one stable stereo hand / one attempt"| Detour["hand_detour / keep approach knots or rejoin carry later"]
        Detour <-->|"checked prefix plus remaining route"| Client
        Detour -->|"fresh projections and 3D sweep pass"| Recheck
        Detour -.->|"no valid candidate / wait for clearance"| Hold
        Recheck <-->|"refine and validate"| Client
        Client <-->|"stdin/stdout"| Validate
    end
    Publish -->|"/left_joint_trajectory_controller/joint_trajectory"| Controllers["Existing NUC controllers"]
    Publish -->|"/right_joint_trajectory_controller/joint_trajectory"| Controllers
    Publish -->|"/right_gripper_controller/commands"| Controllers
```

先前局部重規劃批次的 284 項原生與 35 項單包測試通過。`~/.local/state/openarm-readiness/replan-20261208-JtN1kZs0/moveit.log` 以 12 月 8 日 13:52 實機資料離線重播，實測起點通過驗碰，中心及八個視角均為 DIRECT，返回支撐位為 REPLAN。後續 `full-profile-clamped.log` 保留當時補償及既有實機限位裁剪，中心 DIRECT 的完整 profile 驗 70 點，返支撐位 REPLAN 含三個路點，求解 2,910 次、完整 profile 再驗 652 點。右臂 `carry-moveit.log` 另以 formal clear 的 sample 3 與合成手框離線重播，六個候選中四條通過固定場景驗碰，但四條都仍與手框投影交會而拒絕。可行候選與無解保持分支有單元測試，沒有成功繞手的物理證據。該批未驗收實體取放。

本批離線證據在 `~/.local/state/openarm-readiness/rgb-route-20261207/pickup-1796647650580`。以 20:34:05 實測起姿在隔離的 MoveIt 重放抬升與回程，各驗 460 點，另核對八個角度往返。唯讀真資料目前僅 1／6 合格共視姿態，尚未形成可選用的外參。本輪 267 項單元測試與 19 項 pytest 已通過。尚無本批實機取放、停距或多姿態動作驗收。

取放的印花歧義複核僅使用同輪、通過 RGB 靜止與新鮮度檢查的後續影像。每張仍須單獨通過嚴格印花判斷，多幀只從原曝光候選中取得一致支持，不把後來畫面的座標搬回原點圖，不接受另一袋或移動／歧義影像作為放行。

## 唯讀手部投影實驗

[hand-risk](single/hand_risk.py) 比較不同相機安裝假設下，人手框是否與封存搬運路線中右臂及持袋的投影重疊。從倉庫根目錄執行，第一行用實拍匹配點建立合成框，第二行唯讀接收現場雙鏡 RGB。兩者都使用同一條封存路線，不啟動驅動或發送控制訊號。

```bash
./hardware/retail_grasp/openarm-cod-test hand-risk --route-data "$HOME/.local/state/openarm-readiness/route-7Dn099mZ/final0" --poses "$HOME"/.local/state/openarm-cod-grasp/20261208-152400-*/active-data/rgb-poses
./hardware/retail_grasp/openarm-cod-test hand-risk --route-data "$HOME/.local/state/openarm-readiness/route-7Dn099mZ/final0" --pairs 40
```

`FITTED_22MM` 僅比較擬合外參與沿胸鏡光軸平移 ±22 mm 的兩種情況，`ALL_MOUNTS` 另加入原始量測初值。

預設從搬運中點往前檢查 0.48 秒。重現各節點時加 `--knot 0`、`--knot 10` 或 `--knot 19`，並將第一行的 `152400` 換成 `145839` 各重跑一次。兩輪 23 個姿勢各取五個匹配點，每節點合計 115 組合成框。量測初值和擬合外參的重疊判定依序有 113、4、0 組不同。只將擬合後的胸鏡沿光軸平移 ±22 mm 時，這些樣本均未改判。結果無法判定哪個外參較準，也不涵蓋左臂接觸。

`~/.local/state/openarm-readiness/hand-relative-9FdpieSW` 的兩輪節點紀錄與 `live.log` 均指向本次的 `events.jsonl`。現場 40 對均為 `NO_HAND`，沒有可用關節回授，未驗證腕鏡投影或實體制動。若腕鏡有手但缺曝光姿勢，會記為 `UNRESOLVED_WRIST`。所有結果只作診斷，不代表路線淨空。

```mermaid
flowchart LR
    subgraph NUC["NUC / openarm-dev / ROS 2 domain 4"]
        RGB["hand_camera_source.py / chest and wrist RGB / optional joints"]
    end
    subgraph WS["Workstation / hand-risk / read only"]
        Plan["--route-data / verified capture hash / plan.json"] --> Sweep["RouteSweep / right arm and pouch / 0.48 s"]
        Poses["--poses / saved RGB matches and FK"] --> Boxes["Synthetic boxes or live MediaPipe tracks"]
        Boxes --> Compare["hand_intersection / measured seed vs fitted vs chest Z ±22 mm"]
        Sweep --> Compare
        Compare --> Log["events.jsonl / motion_authority=false"]
    end
    RGB -->|"SSH tidybot_openarm / --pairs / JPEG + K + stamps"| Boxes
```

## 實驗性雙鏡偵手鎖定

先以無動作入口檢查現有雙鏡與偵測程序。它不啟動驅動、不使能馬達，也不送出動作。

```bash
./hardware/retail_grasp/openarm-cod-test check-hand-stop --pairs 100
```

active `--hand-stop` 現在於驅動啟動前，由 [single/hand_geometry.qualify](single/hand_geometry.py) 讀取已核實外參所綁定的實錄，執行一組暖機與三組不同曝光前測。幾何未處理成功或任一前測超過 450 ms 即停止，不以較快的二維心跳替代。外參仍未合格，本次沒有取得實機啟動資格。

active 的前測及即時三維判定使用 [Relations.update](single/hand_relation.py)。工作站以同對 RGB 的 MediaPipe 每手 21 點、外參及曝光時關節姿勢三角定位。兩鏡時差不得超過 40 ms，唯一配對至少需五個有效點。單鏡或配對不明仍保留二維投影檢查。NUC 取料前啟用 `require_3d`，核對 `hand3d.source=stereo_landmarks` 與當對曝光，再用 [forecast](active/hand_forecast.py) 檢查未來掃掠。SAM3 非同步補查與清場條件保留，背景結果不能刷新快路徑時間。Temporal 點圖另供重建與分析。

`relative1612/measure.jsonl` 的 40 組無手實錄中，快速偵手與關係計算中位 43.1 ms。`live.log` 的 60 組雙鏡唯讀 ACK 影像年齡中位 147.9 ms、P95 162.3 ms，無關節資料或三維手盒。兩者都未測到真人擋路或煞停時間。

前輪紀錄在 `~/.local/state/openarm-readiness/dual1602`。以下時間分屬不同環節，不能推算實體停距。

| 測試與證據 | 結果 |
|---|---|
| 工作站 MediaPipe，`results.txt` | 舊固定側鏡與胸鏡回放 1,221 對，全圖與裁切串行、並行輸出相同，中位 79.0 → 48.1 ms。調整裁切用過的側鏡樣本中，12／12 張有手畫面檢出手，7 張無手畫面零誤報。未逐幀標註或獨立驗收。 |
| Thor，`bench.log` | `features="hand"` 在容器內驗證完整體素後只傳五個陣列。11／11 組與先前實錄的完整輸出逐值相同。首組後十組往返中位 387.64 ms。 |
| NUC，`guard-final.log` 與 `live/live.jsonl` | 雙鏡唯讀 80 對 ACK 的影像年齡中位 147.7 ms、最大 197.2 ms。另測本機 SAM3 暖機後中位 1,361 ms，超過 450 ms。現場無關節回授，未驗證人手阻擋、實體停臂或續行。 |

`tests.log` 記錄工作站及隔離 Humble 容器的兩組 pytest（49、76 項，有重疊）與兩組 unittest（290、39 項）均通過。前輪 `dual1524/idle-map/live.jsonl` 暫停顯示 GPU 後 SAM3 仍約 805 ms。

實物取放的 `--hand-stop` 可用互動式 `run --route active` 或 `run --route legacy`，兩者都須明確指定路線、`--payload package --verify-led --hand-stop`，空手觀察另用 `observe-lift`。不能與 `--temporal-3d` 混用。各路線原有 READY／GREEN、active 的 PLACE 與現場支撐／淨空條件持續適用。執行期間工作區及手臂可達範圍禁人，不可伸手測停，實體急停仍由現場人員掌握。

[single/hand_watch.py](single/hand_watch.py) 對胸鏡與腕鏡各用獨立 MediaPipe 完整版與 Lite，並行處理同一組新 RGB。完整版保留全圖及旋轉檢查，Lite 檢查全圖與左右正方形裁切，將座標還原至原圖，兩鏡都完成後才傳送該組判定並等待 NUC ACK，背景 SAM3 透過 `HandPipeline(hand_only=True)` 僅送出 `human hand`，不查包裝、整個人或手臂。袋面定位與放置修正由獨立任務處理。可選即時繪圖只有一項待完成工作，忙碌時略過顯示幀，不排隊累積舊畫面，也不在偵手主迴圈等待繪圖；繪圖錯誤仍會回報。這次調整不放寬 450 ms freshness，不將舊畫面當成新偵測，也未完成新版整體 live 或實機停臂驗收。SAM3 的語義遮罩維持獨立，沒有與 MASt3R encoder 融合；滿足外參與關節條件才另接雙鏡關鍵點三維資料，並保留原二維閘門。active 分支只有掛上 `--hand-stop` guard 才跳過一般 RGB 差分告警，相機健康／覆蓋、關節與已知碰撞檢查保留。其他移動物體可能漏掉。NUC `openarm-dev`／domain 4 提供胸鏡 `camera1` 與左夾爪鏡 `fixed_left`，經 SSH 別名 `tidybot_openarm` 配對。SAM3 陰性不更新曝光 freshness，背景工作超過兩秒亦鎖定。

胸鏡手框依影像中心位移估速度，快路徑外推 1.15 秒，慢模型再加上本次處理耗時，形成保守視線範圍。[Guard](active/hand_stop.py) 用本段已驗證取樣路線的 `RouteSweep` 及實測關節姿勢檢查可能交會。只有上節列出的未來路段交會及固定觀察臂例外可暫停後重驗，右臂當前交會仍鎖定。看見手卻沒有路線／實測姿勢時即鎖定。腕鏡手框以曝光時關節姿勢和已驗證的腕鏡外參投影到同一段路線。外參未驗證時無法啟動，執行時缺少對應姿勢則鎖定。視線投影與關鍵點三維判定並行，未量測手部三維定位精度。局部繞行僅限上節所列條件，尚無實機繞手或三維淨空驗收。

`hand_watch` 與唯讀 `observe-hands` 僅查人手。偵手預覽不再載入包裝 SIFT 補框或 `RGBMatcher`，`observe-hands` 的 `pouch_prompt` 與 `pouch_pixels` 均為 `null`。以下袋框說明只適用於另有包裝遮罩的顯示流程。紅／藍二維框只留在胸鏡與腕鏡各自的 RGB 視窗，不投射成三維空間中的平面框。主三維視窗只顯示有同曝光 MASt3R 點圖支持、且仍與可見標籤對應的胸鏡目標，保留手臂姿態與已檢查路線。袋子 `P` 藍色、手 `H` 紅色。立體框由相鄰同鏡 RGB 估計，並非已校準的雙目公尺框。`active/prepare` 現也使用純 RGB。[rgb_start](single/rgb_start.py) 僅在 `OPENARM_RGB_MOUNT` 的驗證通過後，以雙鏡互配三角化校核尺度、保留獨立點檢查。預覽的固定相對尺度不進入控制，也不能由光流或有框畫面取得運動授權。

兩鏡各僅有一個袋目標時，`same_print` 以印花 ORB 匹配和 RANSAC 確認後才共享胸鏡 P ID，未通過時腕鏡標成獨立 `W-P`，不以相同局部編號推定同一袋。手部 ID 沒有跨鏡共享聲稱。

舊版 [single/rgb_matches.py](single/rgb_matches.py) 對有袋子種子的每個相機，分別比較同鏡前後 RGB。本機 MASt3R shared encoder 特徵加上 trained temporal embedding，經雙向互相最佳匹配與 RANSAC 產生二維仿射提案，再由 `VisualTracks` 在當前畫面重驗紋理，配合印花補漏。這條二維匹配支線不在相機間互配、不執行 DPT／深度頭，也沒有 learned voxel memory。相對點圖預覽另由 RGB streaming 分支計算，不可混為已驗證的三維位置。SAM3 與這條 MASt3R 匹配支線維持獨立，匹配結果僅供顯示，不解除控制鎖定。`check-hand-stop --pairs` 不啟動此 RGB matcher，不能用其串流測試宣稱這條支線驗收。

預熱修復針對先前第六筆檢查時 `previous` 已過期的中止。現在只在尚未 ready、當前 pair 仍通過身分／曝光／veto 檢查時，重算連續五組，且須有這段曝光範圍內完成的 SAM3 結果才宣告 `HAND_WATCH_READY`。ready 前不建立可供控制讀取的陰性狀態，最多預取一對 RGB。ready 後 previous 過期仍按 450 ms 鎖定，沒有重試恢復。

[active/hand_stop.py](active/hand_stop.py) 把本輪 session、相機序號、曝光及 veto 綁到 NUC 的 `hand-state.json`。影像差超過 45 ms、曝光超過 450 ms、資料中斷／亂序／重複或偵測失敗都會鎖定。`motion.Player` 在雙臂與右夾爪每次 publish 前再檢查，終止型錯誤停止續送並記錄 `hand_stop_latched`，不自動恢復、回位或開爪。GREEN、RESUME 及後來的無手畫面不能解除終止型鎖定；只有 active 上節限定的未來 transit 衝突或固定觀察臂重疊可依各自清場條件重驗繼續，legacy 任一偵手仍為終止型鎖定。

**這不是立停。** 已送到控制器的軌跡仍可能繼續執行，實際停臂時間、距離及帶載行為尚未量測。快路徑與背景 SAM3 的處理時間也不同，不能把單組影像 age 當作完整偵測或煞停時間。鎖定後須依[現場急停及支撐程序](NOTES.md)處理，不能由偵測陰性推定三維淨空。

```mermaid
flowchart TB
    subgraph NUC["OpenArm NUC · openarm-dev · ROS domain 4"]
        RGB["D415 camera1 + fixed_left"]
        Source["hand_camera_source · read-only paired RGB + CameraInfo"]
        Joint["Existing joint publisher"]
        Init["single.capture supported_start · dual RGB / CameraInfo / exposure joints"]
        Relay["active.hand_stop relay · session / serial / stamp validation"]
        Warm["Before ready · five consecutive pairs + this-segment SAM3"]
        State["Private hand-state.json · latched veto"]
        Guard["Guard + GuardedPublisher · projection veto + required hand3d timed sweep"]
        Sweep["Active session · checked sampled path / RouteSweep / shared hand_forecast.forecast"]
        Require3D["Before right pickup · require_3d / age ≤450 ms / matching fast RGB pair"]
        Pose["motion.Player · measured joint pose"]
        JTC["Existing JTC and gripper controllers · queued motion remains"]
        RGB -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed + /color/camera_info"| Source
        Joint -->|"/joint_states · source subscription only"| Source
        Joint -->|"/joint_states"| Pose
        Encoder["Encoder samples before and after RGB capture"] -->|"joint samples"| Init
        RGB -->|"RGB and CameraInfo only · no depth subscription"| Init
        Pose -->|"actual q"| Guard
        Sweep -->|"current checked route · missing route with hand locks"| Guard
        Relay -->|"fresh current pair / restart streak only before ready"| Warm
        Warm -->|"ready · atomic state write / retain 450 ms cutoff"| State
        Relay -.->|"veto or failure · latch"| State
        State --> Guard
        Require3D --> Guard
        Guard -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
        Guard -->|"/right_joint_trajectory_controller/joint_trajectory"| JTC
        Guard -->|"/right_gripper_controller/commands"| JTC
    end
    subgraph Workstation["Local workstation"]
        Watch["hand_watch · parallel chest / wrist MediaPipe full + Lite crops / await all before ACK"]
        Draw["Optional link.show · one pending render / skip busy display frames / no main-loop wait"]
        Launch["openarm-cod-test · check-hand-stop or run --hand-stop"]
        Prepare["active/prepare · RGB only / verified mount and independent scale required"]
        Mount["OPENARM_RGB_MOUNT · camera serials / URDF SHA / calibrated transforms"]
        Block["Missing mount / scale / failed 3D qualification · no motion"]
        Qualify["hand_geometry.qualify · verified archive / one warmup + three tests ≤450 ms"]
        Pipeline["Relations.update / paired 21-point hands / triangulate and track"]
        Verify["VisualTracks inside hand_watch / hand flow"]
        Labels["display.save / red hand tracks"]
        Launch -->|"warmup / bind this run"| Watch
        Watch -->|"HAND_WATCH_READY after NUC ready ACK"| Launch
        Mount --> Prepare
        Mount --> Qualify
        Launch -->|"active hand-stop / before driver"| Qualify
        Qualify -->|"processed and timed tests pass / reset archive memory"| Watch
        Qualify -.->|"unprocessed or over 450 ms"| Block
        Watch -->|"current landmarks / K / calibrated exposure FK"| Pipeline
        Prepare -->|"active slots + wrist_rgb"| Placement["laiting-isaac-verified-control:humble / placement_view / checked lift"]
        Placement -->|"only after metric RGB registration and plan checks"| Sweep
        Prepare -.->|"registration unavailable"| Block
    end
    subgraph GPU["Owned local SAM3 GPU container"]
        SAM["HandPipeline hand_only / human hand masks only"]
    end
    Watch <-->|"background paired RGB / human hand only"| SAM
    Pipeline -->|"hand3d / stereo_landmarks / stamps / boxes / velocity or unknown"| Watch
    Source -->|"SSH tidybot_openarm · paired JPEG / K / source stamps / nearest joint feedback"| Watch
    Watch -->|"existing SSH stdin · session / stamps / rectangles / wrist q / hand3d"| Relay
    Init -->|"SSH capture bundle / data.npz"| Prepare
    subgraph MatchGPU["Local openarm-single-temporal:local GPU containers · network none"]
        Relative["--rgb-stream · same-camera consecutive RGB pointmaps / relative scale only"]
    end
    subgraph Display["Local RViz service · loopback domain 188 · display only"]
        Viewer["map_viewer · robot pose / checked route / RGB overlays"]
        RViz["RViz · 2D boxes in RGB panes / supported chest 3D targets only"]
        Viewer -->|"/single_pouch/rgb/{camera1,fixed_left}"| RViz
        Viewer -->|"/single_pouch/preview · supported chest objects + URDF / TF"| RViz
    end
    Watch -->|"nonblocking submit · no old render queue"| Draw
    Draw -->|"in-memory self.latest / boxes · SAM3 / MediaPipe seeds"| Verify
    Verify -->|"current hand masks"| Labels
    Labels -->|"tracked.npz · current RGB / masks / stamps"| Viewer
    Viewer -->|"OnlineMap · exact annotation JPEG and stamp"| Relative
    Relative -->|"same-exposure pointmap / source UV · display only"| Viewer
    Guard -.->|"intersection / unknown wrist / health failure · latch / no automatic resume"| Launch
```

本批私有證據在 `~/.local/state/openarm-readiness/hand-stop-20261207`。`watch.log` 完成 40 組無動作 RGB 配對，全部未觸發，NUC 接收 age 中位 137.8 ms、範圍 129.8–151.3 ms。另一次 `cli.log` 完成 80 組，快速路徑接收時影像年齡中位 135.5 ms，最大 204.0 ms。`prelaunch.log` 確認 NUC 驅動啟動前的讀取檢查通過。上述數據未量測人手介入至馬達停止的時間。前版 `replay.log` 的四張舊影像中，406 僅 SAM3 在軟體標籤 `wrist` 的側鏡找到手，813 為兩模型找到手，0／1220 皆未找到。該標籤不代表已驗證本次可動腕鏡，四張回放沒有完整召回或安全保證。`native.log` 的 236 項離線測試通過，包含 Player 實際 publish 邊界、雙臂／夾爪鎖定、過期與斷流，沒有實機馬達停止驗收。

最新修復證據在 `~/.local/state/openarm-readiness/hand-warmup-20261207`。`live.log` 的 `check-hand-stop --pairs 100` 於第 11 組 ready，完成 100 組，`prior_age_ms` 最大 321.65 ms。`native.log` 的 238 項隔離測試通過。另以實機雙鏡分別注入 550 ms 取像延遲，`forced.log` 顯示預熱時前一組影像已達 816.8 ms，系統自動重試後就緒。就緒後前一組影像達 815.4 ms 時，NUC 鎖定本輪。這些仍為無動作串流與軟體邊界驗證，未量測實機停止時間，工作區禁人與不自動解除鎖定的條件持續適用。

最新證據在 `~/.local/state/openarm-readiness/hand-boxes-20261207`。`move.log` 的受控 RGB 平移回放在 −120、+100、0 px 得到重驗通過的袋遮罩，空畫面不延續遮罩。`fast.log` 對舊影像 406／813 各重跑三次，MediaPipe 均找到軟體標籤 `wrist` 的手，0／1220 皆未找到。這四張與合成影像回放沒有完整真人召回或即時穩定性結論。最新版 `native.log` 為 243 項隔離測試，`pytest.log` 為 206 項通過。`hold-replay.log` 的三組一般差分告警在掛上 guard 後不再由差分阻擋。`steady.log` 另有 45 秒靜態預覽，胸鏡 337／337 幀保留藍框且座標界線不變，只驗證該固定畫面。控制限制保留，本批未完成實機停止、人員安全或整體 live 驗收，禁止真人伸手測試。

本輪純 RGB 回放在 `~/.local/state/openarm-readiness/rgb-route-20261207/refined`。`replay-0.mp4`／`replay-15.mp4` 各 1,221 幀，搭配 `events-*.json`、`score.log` 保留手部與影像路線交會判定。指定影格 380／406／813 有 route hit，340／995 沒有，另保留多段未輸出手框的空窗，尚無逐像素真值。這是封存影像與二維路線投影重播，沒有實機停止、完整三維避人或光流授權的驗收結論。較早批次的測試及固定畫面數字保留為歷史證據，不代表本輪初始化與立體框已完成實機驗收。

## 免外參的 legacy 固定取放

此節保留既有獨立入口，auto-pick 不會回退至此路線。它沿用舊收貨盤與貨架固定路徑，雙鏡純 RGB 只提供偵手中止，不需要相機外參或相對建圖。收貨盤、架位、腕鏡和線材須依[既有固定路線](#既有固定路線與顯示)全程淨空，包裝放在舊收貨盤登錄位置，不能使用 active 的白桌取料位。

```bash
./hardware/retail_grasp/openarm-cod-test run --route legacy --payload package --verify-led --hand-stop
```

`--hand-stop` 支援明確指定的 `active` 或 `legacy`，須互動終端、`--verify-led`，不能加 `--site-ready` 或 `--temporal-3d`。legacy 會先等雙鏡偵測就緒，再沿用原生雙臂接管、固定取放及回程。`hand_watch --any-hand` 使用 SAM3／MediaPipe，NUC `relay-any` 在任一鏡偵手時鎖定後續雙臂與夾爪指令，影像過期、斷流或錯誤也拒絕。此模式不啟動 RViz，停止後也不切換唯讀預覽，沒有三維避障或自動恢復。

已送出的短段仍可能運動，沒有即時煞停或停距保證。雙臂支撐、READY／GREEN、工作區禁人與實體急停條件持續適用，不可真人伸手測停，免外參不免除固定場景對位。

```mermaid
flowchart LR
    subgraph NUC["NUC openarm-dev · ROS domain 4"]
        RGB["camera1 + fixed_left · existing RGB / CameraInfo"]
        Relay["active.hand_stop relay-any · session / serials / fresh pair / any hand veto"]
        Guard["Guarded legacy Player · shelf-route fixed tray and shelf"]
        JTC["Existing dual-arm JTC and right gripper"]
        Relay -->|"latched hand-state.json / no automatic resume"| Guard
        Guard -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
        Guard -->|"/right_joint_trajectory_controller/joint_trajectory"| JTC
        Guard -->|"/right_gripper_controller/commands"| JTC
    end
    subgraph WS["Workstation · owned SAM3 worker · no RViz"]
        Watch["hand_watch --any-hand · SAM3 / MediaPipe · RGB only"]
    end
    RGB -->|"SSH paired RGB / K / exposure stamps"| Watch
    Watch -->|"SSH stdin · relay-any evidence / no geometry or actuation authority"| Relay
```

該 legacy 批次 273 項 unittest 與 20 項 pytest 通過，empty／package 的 CLI 與模擬 SSH 接線測試均通過。這些只驗證軟體入口、政策綁定和拒絕續送，尚未執行實機固定取放或量測停止距離。

## 既有固定路線與顯示

取放 RViz 顯示新版 temporal MASt3R 的量測表面、固定設施及包裝候選。Thor 使用胸口 RGB-D 與前一幀重建，預覽從 domain 88 轉入實機 domain 4。左側固定相機另供 RGB 觀察。工作站使用相機拍攝時間淘汰過期資料，三層皆為同一次推論。顯示及啟動方式見[實機筆記](NOTES.md)。

從支撐上的自然垂姿出發，雙臂進入 Isaac 初始姿勢，左手抬起觀察，右手從收貨盤夾起一包鱈魚香絲，搬到貨架、放開、撤手，再回原來的垂姿。每次執行一個循環。這是已知位置的預定路徑，使用關節與夾爪回授。現場要按同一個機器人 `world` 座標系擺放包裝和貨架。

胸口與固定左側 RealSense 同步錄影、用手帶右臂示範三包的操作與資料格式，見[手帶示教錄製](../hand_guided/README.md)。

## 工作站離線演練

```bash
bash hardware/right_curl/build.sh test
hardware/retail_grasp/openarm-cod-test rehearse --payload package
hardware/retail_grasp/openarm-cod-test rehearse --payload empty
```

建置輸出為 `laiting-openarm-test:humble`。已建好映像時直接執行後兩行即可。建置預設從固定的公開 Git 提交取得原始碼並重建現場差異。若手上已有完整的實驗室 workspace，也可用 `build-image --source /path/to/openarm_dev`，該目錄包含 `environment.sh` 和 `ros2_ws/src`。預設基底為 ROS Humble Jammy；`--base IMAGE` 可選另一個本機 Humble 基底。

`rehearse` 只在工作站啟動獨立容器，使用 Docker `--network none`、ROS loopback、domain 189、原生雙臂 JTC 和 `mock_components/GenericSystem`。包裝演練在右爪模型加入單指 27 mm 厚度止擋與馬達反作用力。空夾演練跑同一條貨架路徑，夾爪閉到底。若特別指定 `rehearse --backend lab`，工作站本機需要已有學弟的容器及其 workspace。接觸模型驗證控制流程；真實摩擦、包裝重量及落架穩定性需要現場確認。

### 純 RGB 左臂抬升演練

`rehearse-lift RGB_CAPTURE_DIRECTORY [--obstacle]` 讀取已有的純 RGB `data.npz` 與 `native.urdf`，建立模擬貨架並規劃左臂，右臂不執行。雙鏡起初無共同紋理仍可規劃觀察位，輸出僅有 `left_view`／`observe_again`，實際抬升後仍須重新觀測。以下先將變數指向既有採集目錄。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse-lift "$RGB_CAPTURE_DIRECTORY"
./hardware/retail_grasp/openarm-cod-test rehearse-lift "$RGB_CAPTURE_DIRECTORY" --obstacle
```

[rgb_lift](single/rgb_lift.py) 複製輸入到新的本機 `~/.local/state/openarm-readiness/rgb-left-*` 目錄，原始採集保持唯讀。MoveIt 使用本機 `laiting-isaac-verified-control:humble`，左 JTC 使用 `laiting-openarm-test:humble`。兩個容器均採用 `--network none`、ROS loopback domain 189，硬體外掛替換為 `mock_components/GenericSystem`。這是控制器演練，沒有 Isaac 物理或實機馬達。

```mermaid
flowchart LR
    Input["Recorded RGB data.npz + native.urdf"] --> Host["Local rgb_lift · copy input / synthetic shelf / left-only request"]
    subgraph Mock["Local Humble Docker containers · network none · loopback domain 189"]
        Plan["MoveIt · checked left_view / observe_again"]
        Player["left_rehearsal · test_path"]
        JTC["Left JTC + GenericSystem"]
        Inject["Optional known 40 mm box · RouteSweep test"]
        Plan -->|"plan.json / recorded start"| Player
        Player -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
        Inject -->|"future sweep hit · synthetic geometry"| JTC
    end
    Host -->|"request.json / motion_authority=false"| Plan
    JTC -->|"/joint_states / controller result"| Result["left-mock.log · result / stationary feedback"]
    Inject -->|"mock-only /left_joint_trajectory_controller/follow_joint_trajectory cancel"| JTC
```

證據在 `~/.local/state/openarm-readiness/rgb-route-20261207/lift-194554`。`rehearsal.log` 完成左臂 mock 演練，起始雙鏡 0／32 配對、胸鏡印花 89 內點，候選抬高約 216.5 mm，安裝仍未驗證。`final-stop.log` 注入已知 40 mm 方盒後，隔離 JTC action 回覆 CANCELED，取得 66 筆回授，保持區間最大變化 0 rad，尚餘目標差約 0.775 rad。方盒不是相機量測，零變化來自理想 GenericSystem。此取消測試只用 mock `FollowJointTrajectory` action，實機仍用 trajectory topic，不能當作實機取消、停止距離或人員避讓驗收。

另在同一模擬起姿與路線用 `Player.send_window` 進行一次 topic 對照。停止續送後，`topic.log` 記錄約 0.62 秒時仍有關節變化，最大角度差為 0.0146 rad。此數字來自速率 1 的單一模擬片段，不含影像延遲與實體慣性，不能視為停止時間上限。

## 實機測試

實機入口固定使用 NUC 上常駐、使用主機網路的 `openarm-dev`。沿用唯一手動原生 V10 實機控制器時，從 `/proc` 讀其實際 domain（未設定為 0），取放節點明確使用該 domain；相機維持 4，新啟動驅動仍為 4，active viewer 為 188。影像／關節來源用獨立唯讀 context 訂閱各自 domain，控制命令直接發給原控制器。操作員已實機確認的手動啟動指令、CAN 設定及綠燈紀錄見[實機啟動筆記](NOTES.md)。

舊指令中的 `--backend project`、`--backend lab` 都會導向同一個容器。每回合會印出實際容器 ID 與映像 ID，並存入 `native_container.json`。工作站的 RViz 取用這個容器的雙臂模型，以即時編碼器回授顯示姿態。工作站的顯示容器只負責畫面。

```bash
test_arm=./hardware/retail_grasp/openarm-cod-test
"$test_arm" check
"$test_arm" feedback
"$test_arm" run --payload empty --verify-led
```

`check` 在 NUC 被動讀取 CAN 和控制器狀態，並開啟 RViz。新上電、控制器閒置時，馬達可能尚無自發封包。`feedback` 可單獨測試通訊。先確認馬達已通電、急停釋放、雙臂垂下有支撐、路線淨空並有人在急停旁，再輸入 `READY`。程式會在 `openarm-dev` 內查詢兩臂各 8 顆馬達，記錄每路 TX/RX 增量、CAN 狀態與缺少的回覆 ID。成功時右臂 `can0 8/8`、左臂 `can1 8/8`，16 顆皆回報未使能，實測起點也在支撐位置的容許範圍。

`run` 本身會再檢查編碼器。預設為有包裝模式，取放實品請用 `--payload package`。依終端提示確認貨架、收貨盤位置後輸入 `READY`。使用 `--verify-led` 時，等 `awaiting_lamp`，目視雙臂的關節燈號後輸入 `GREEN` 或 `RED`。一般互動式 `feedback` 與未加偵手的 legacy `run` 僅於兩路閒置且無控制者時，依當次授權復原受影響的 PCAN 介面一次。`--hand-stop` 不會自動復原 CAN。`--site-ready` 延用原有的動作授權，若需復原 CAN，請使用互動入口。

實機核對現場版本的 180 個來源檔、63 個已安裝設定與模型、硬體外掛及 FIFO 排程優先權 50。自行啟動的原生雙臂驅動為 ROS 2 Humble domain 4、100 Hz、兩組七軸軌跡控制器與兩組夾爪控制器，右臂 `can0`、左臂 `can1`，CAN-FD 仲裁 1 Mbit/s、資料 5 Mbit/s。啟動腳本只在該次私有暫存目錄套用從實測姿勢接手的修改。[實驗室的實機啟動說明](https://github.com/hrc-pme/openarm_dev/blob/5e5de2251f9817b1ea783296e65a52b2ced3dc99/README.md#4-啟動-openarm-實體手臂)

若 `feedback` 顯示兩路 `TX +8 RX +0` 並轉為 `ERROR-PASSIVE`，表示 NUC 記錄到送出查詢，沒有記錄到回覆。先核對馬達端供電及接線。若兩者皆已確認，可在馬達端接獨立的 CAN-FD 分析儀，以 listen-only 模式觀察同次查詢的 `0x7FF` 與對應的回覆 `0x11–0x18`，區分去程和回程中斷的位置。

模擬收貨盤面高度為 **0.130 m**，盤上包裝中心約為 **(0.245, −0.285, 0.214) m**，貨架槽位支撐面中心為 **(0.407, −0.035, 0.205) m**。右指尖中點在取物時約為 **(0.246, −0.279, 0.241) m**，夾持抬升至 z 約 **0.437 m**，放置時為 **(0.401, −0.032, 0.319) m**。包裝須以與模擬相符的方向直立，貨架須在上述位置承托包裝。專案舊實驗手冊記錄的實體桌面比底座高約 0.20 m。若沿用該高度，與模擬盤面相差約 7 cm，需先重新對位才適用這條路徑。此模式沒有相機定位。

## 先前未動、紅燈和舊 RViz 姿勢的原因

11 月 30 日早期記錄顯示舊 gateway 仍列出軌跡控制器，兩個硬體元件卻是 `unconfigured`，命令介面不可用，當時兩條 CAN 都沒有新增回覆。舊 gateway 的左臂使用 `left_calibration_controller`、ROS domain 88，另有相機與工作區核對。RViz 能顯示上次或規劃的姿勢；這項顯示無法證明馬達已使能。部分更早的嘗試也曾停在視覺 HOLD 或追蹤誤差門檻。這些是不同階段的紀錄，無法把所有失敗歸於同一個參數。

學弟的容器 `4e12ec358174` 使用 V10 原生硬體外掛、兩組軌跡控制器與現場重力補償。該 workspace 的 13 個相關檔案和公開提交有差異，涵蓋關節增益、URDF、控制器及驅動。兩次實機都取得左右各八顆馬達的回覆，現場確認綠燈。第一輪空夾、回垂姿與解除使能完成。第二輪夾爪已閉合再張開，回垂姿時兩條 CAN 同時回報 `ERROR-PASSIVE`、各新增一次錯誤狀態計數。該輪沒有最後解除使能的確認，紀錄也無法判定接線、供電或其他根因。[實驗室原生驅動固定版本](https://github.com/hrc-pme/openarm_dev/tree/3eaa3361d84866394ff5fa9865514aed80af4833)

現在，啟動器從鎖定的現場來源編譯單次 overlay，讓原生驅動在支撐位置直接以讀到的關節和指位接手。兩側各八個新鮮 CAN 回覆、正確的控制器與命令介面、實際 CAN-FD 位元率與錯誤計數都會再核對。只有已辨識且不承重的舊專案 gateway 能自動交接。若上次故障留下仍出力的控制者，啟動器會列出擁有者；需先現場支撐並完成交接。每個實機回合只能使能一次。RViz 只顯示當次 CAN 編碼器，回授過期會隱藏手臂並提示等待。

## 夾持及平順控制

先前空夾程式在閉爪後的下一步直接張開，原軌跡也只有進場和撤回。這次使用 Isaac Sim 4.5 成功回合 `cod_snack-persistent-moveit-sYnWm8m8` 的取物、抬升、搬運、落架和離架關節軌跡。該模擬回合量到包裝抬高約 19 cm，最後有貨架接觸。路點依關節名稱提取，來源 SHA-256 與樣本索引保存在 [shelf-route.json](shelf-route.json)。

- 有包裝模式以單指速度上限 3.5 mm/s 閉爪，以開爪時實測軸扭矩為基線。只在單指開度 8–38 mm、出現閉合受阻與正向扭矩增加至少 0.12 Nm，並穩定 0.40 秒後開始搬運。指位命令最多向內預壓 2.5 mm。載入模式保持辨認到的命令，持續核對寬度及扭矩。這些數值是待真包裝驗收的起始值，軸扭矩不是夾持力感測器。
- 取物和放置都用實測關節與原生 URDF 做正向運動學。取物的平移／姿態容許值為 7 mm／3°。放置要在指尖平移誤差 4 mm、姿態誤差 2° 內停穩 1.20 秒。張爪時繼續監視姿態，確認已張開後才撤手。若夾空、接觸消失、姿態超差或 CAN 故障，當次循環停止並記錄所在階段。抬高時保留支撐命令。
- 雙臂共用一條五次曲線與絕對時鐘，路點間速度及加速度連續。逐軸限制正常運動速度 **0.035 rad/s**、加速度 **0.014 rad/s²**、加速度變化率 **0.025 rad/s³**，包含終點的小幅修正。每階段最多一次平滑修正。原生重力補償維持 0.6，兩臂的重力前饋限幅各為 ±2 Nm。原生控制器每 0.10 秒取得 0.32 秒的軌跡，更新中斷時使用最長 0.36 秒的緩停尾段。故障煞停有獨立的減速曲線。[ROS 2 Humble 軌跡插值](https://control.ros.org/humble/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html)
- 早上第二輪有 49,284 筆雙臂控制器參考／量測紀錄。故障前最大參考速度為 0.045 rad/s，峰值加速度約 0.024 rad/s²，加速度變化率約 0.092 rad/s³。量到的最大參考位置誤差約 0.064 rad。新版的限制降低命令激振，機構、負載與 CAN 對實際振動的影響仍需用實機量測。以早上支撐姿勢估算，名義路徑約 15 分鐘，另加停穩、取物確認和啟動時間。

## 紀錄與驗收

工作站會印出該次 `~/.local/state/openarm-cod-grasp/` 目錄。`events.log` 記錄各階段到位、接觸開度／扭矩、放置時指尖位置和回程結果。`tracking.jsonl` 約以每側 25 Hz 記錄 JTC 參考位置、速度、加速度、編碼器回授、右夾爪狀態與階段。成功實機回合須同時看到 `package_contact`（有包裝模式）、一次 `release_at_shelf`、兩側各八個 `motor_disable_acknowledged` 回覆、`cycle_complete`、`returned_to_rest=true` 及最終 CAN 預檢。`cycle_complete` 驗證機器人的動作與回程；實品是否直立留在架上由現場觀察。

11 月 30 日晚間的驗證全在工作站進行。以既有成功的 Isaac 接觸紀錄重建路徑，在 3,367 個路徑姿勢檢查自碰及 36 個固定場景物件；已放置包裝的網格亦用於撤手及回程抽樣。在該模型中，離架時手臂與包裝最近約 6 mm，離架後跨回收貨盤最近約 26 mm。這是模擬場景的名義間隙，對位偏差會改變實機間隙。
