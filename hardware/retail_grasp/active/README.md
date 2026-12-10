# 單包 active 取放路線

`--route active` 將左臂觀察、腕鏡搜尋、原位輔助取料、胸鏡手中袋量測與右臂重規劃接到既有夾持及控制套件。[single-pouch](../single/README.md) 維持觀測與候選預覽。

## 手動控制器與 Thor 感知

在工作站互動終端執行 `shelf-auto --start`，直接接入 NUC `openarm-dev` 內已運行的唯一原生 V10 實機控制器。命令本身即本輪授權，預設雙鏡偵手、Temporal 與自動上架，通過即時檢查後開始，不再要求 `READY`／`GREEN`。沒有現有控制器時在取像前退出；此入口只使用現有回授，保留原驅動。`RED`／Ctrl+C、STOP 與操作／Temporal 心跳持續有效。舊的 `shelf-auto --verify-led --hand-stop` 仍保留 `READY`／`GREEN` 確認。

從 `/proc` 讀取該 manager 的實際 ROS domain（`ROS_DOMAIN_ID` 未設定視為 0），釘住 PID、啟動時間、domain 與 stock／已驗證 `fe99c8d3458d` 外掛，`Native` 明確在此 domain 接入。取像只被動讀取其 16 軸已使能回授；送命令前比對同一程序、靜止參考值及本輪起點，成功回位後由原驅動保持。既有啟動終端可直接沿用；[manual-driver-env.sh](../manual-driver-env.sh) 與 `source /root/openarm/environment.sh 4` 可供新 shell 選擇 domain 4，並非接入既有程序的必要步驟。

相機仍在 domain 4：`RGBReader` 使用獨立的 4 context；`rgb_stream.py`、`hand_camera_source.py` 以實際控制 domain 的唯讀 context 訂閱 `/joint_states`。這些訂閱只輸出影像／關節資料，控制命令直接發至原驅動，沒有跨 domain 控制橋。舊互動入口新啟動的驅動仍為 4，active viewer 保持 188，預檢與規劃保持 189、191。`stop-all` 也辨識實際控制 domain，仍須現場支撐並輸入 `SUPPORTED` 才送 SIGINT；指定舊回合的 `stop-supported` 只結束該回合自行啟動的驅動。

此入口預設啟用固定版本的 thin-chest Temporal 3D。後端選擇依序讀取 `OPENARM_TEMPORAL_BACKEND`、`$XDG_CONFIG_HOME/openarm/temporal-backend`（未設 XDG 時為 `~/.config/openarm/temporal-backend`），都未設定時採 `auto`、優先 Thor。可明確指定 `thor` 或 `local`；本工作站已依下列時效實測將設定檔寫為 `local`。自動模式只在 Thor 啟動失敗時改用本機，本機啟動前會正常結束同使用者的 Isaac Kit 程序；本次原本沒有 Kit 程序。串流開始後出錯會停止續送，不在移動中切換後端。

Temporal 使用原始胸鏡 JPEG 與曝光時戳，初始化尺度與修正後外參綁定本輪 `capture_sha256`。雙鏡偵手獨立運行，語意顯示圖不作控制輸入。`TEMPORAL_REFERENCE/LIVE → World → ControlFeed → control-scene.json → MetricLane` 提供上架場景；450 ms 控制資料期限、曝光配對、清場及重新驗路仍各自生效。起步要先取得新鮮 `inference-ready.json`；`--start` 直接沿用已啟動驅動，舊互動入口才再要求 `GREEN`。手動驅動的起姿使用當輪回授，原始超限值保留；需要校正時仍只有一次已驗掃掠的向內命令，須量到入界及停穩才抬臂。

```bash
./hardware/retail_grasp/openarm-cod-test shelf-auto --start
# Only read live images and inference; CAPTURE contains data.npz and native.urdf.
python3 hardware/retail_grasp/single/verify_inference.py "$CAPTURE" --seconds 30
```

NUC `shelf_stop.verify` 只在自動上架接受明確的 `perception=temporal3d`，修正工作站準備成功後仍被舊欄位禁用規則拒絕的問題；其他 `perception` 值、RGB-only 與禁用欄位仍拒絕，深度時戳及 capture SHA 檢查維持。`20261209-143523-esqITx3a` 的同輪封存資料已經真實 NUC `host.run` 通過前置驗證，在發動邊界以 `check_only=True` 核對 PID 2600764、domain 0，`Native check-existing` 回傳 0。476 項隔離 Humble 測試通過（兩項既有警告）；本批未送運動或電源命令，實際取放尚未完成。[請求與框線精選驗證](../../../results/shelf_restock/20261209-request-box/README.md)

前批修正取像私有目錄缺少 `candump` 的問題：共享 `host.stage_candump` 將 NUC 主機上的可執行檔放入 `one-bag` 目錄，被動接收現有驅動的 CAN 回覆。完整準備另量到左爪約 −0.47 mm 的閉爪殘差；active `Planning` 僅在左爪下限為 0、原值在 [−0.002, 0) m 時，把私有 `self.q` 幾何設為 0，`request.joints`／`measured_joints` 保留原值，沒有左爪動作命令。

前批 PID 2600764、domain 0 的被動取像含 16 軸；`Native check-existing`、五個 active 控制器及 `existing_hold` 核對通過。雙鏡來源的曝光／關節差最多 4.52 ms，relay 留有 32 筆關節歷史。新鮮 `prepare --shelf-auto` 核對 353 個固定點、胸鏡修正 0.7468°、8,038 個狀態，保留 22／22 示教點，退爪及雙臂回程完整驗路。471 項隔離 Humble 測試通過（兩項既有警告）；本批未送運動或電源命令，實機取放仍待驗收。[直接啟動精選結果](../../../results/shelf_restock/20261209-manual-start/README.md)

前批 12/09 修復工作站時鐘後，`systemd-timesyncd` 回報已同步；同一 SSH 連線五次量測相對 NUC 為 7.8–8.8 ms、Thor 為 11.15–11.20 ms。Thor 即時 312 幀推論 P50／P95 為 277.2／287.1 ms，曝光至結果為 446.4／513.7 ms，162／312 幀在 450 ms 內；本機 151 幀分別為 236.6／248.5 ms、396.1／457.1 ms。因此當前選本機，450 ms 期限保持，較晚資料仍停止續送。兩個後端皆收到真實胸鏡並產生場景結果，但無運行中的手臂控制器，`matched_joints=false`，不代表已接管實機。前批隔離 Humble 測試 458 項通過（兩項既有警告）。[精選數據與重跑入口](../../../results/shelf_restock/20261209-manual-thor/README.md)，原始證據在 `~/.local/state/openarm-manual-thor-20261209/`；完整接管、實機運動、取放及停止距離尚未實測。

前批 12/09 唯讀檢查曾確認原生 manager PID 2550698 在 domain 0，五個控制器為 active，16 軸 `/joint_states` 持續遞增；12:44:26 的 launch 紀錄顯示操作者 Ctrl+C 後正常退出。後續取像實際走閒置 CAN 的兩筆編碼器查詢，影像 relay 沒有關節資料是驅動已退出的狀態；這些證據沒有完成新的實機接管或運動驗收。domain 接線修正的 461 項隔離 Humble 測試通過，包含 control context 0 與獨立相機 context 4 的收圖／關閉、domain 0／4 關節訂閱及未設定 domain 的停用票證。[本批精選結果](../../../results/shelf_restock/20261209-manual-domain/README.md)

`MetricLane.wait` 遇到短暫地圖過期時仍停送，保留由新鮮關節與相機證明的停穩；來源曝光間距超過 450 ms、倒退、相機失效或關節仍在動時重置。恢復時仍需當下新鮮場景、至少兩個曝光及 0.30 秒停穩，再重新驗路。測試包含短空窗及 1.8 秒斷流，模型與權重未改。唯讀暖機服務 `openarm-shelf-temporal-preview` 現在使用本機；`shelf-auto` 會先停止該服務，再建立本輪 capture 綁定的推論程序。

```mermaid
flowchart LR
  subgraph NUC["OpenArm NUC / openarm-dev"]
    CAM["camera1 + fixed_left / domain 4"]
    JTC["Operator-owned bimanual ros2_control / domain D from proc / unset = 0"]
    RUN["cycle.py run-existing / Native context D / MetricLane + hand guard"]
    CAPTURE["capture.py / private one-bag / staged NUC-host candump"]
    RELAY["rgb_stream.py / camera context 4 + read-only joint context D"]
    SOURCE["hand_camera_source.py / camera context 4 + read-only joint context D"]
    CAM -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed"| RELAY
    CAM -->|"Compressed RGB + CameraInfo"| SOURCE
    JTC -->|"Passive can0 + can1 replies / 16 raw axes"| CAPTURE
    JTC -->|"/joint_states / domain D"| SOURCE
    JTC -->|"/joint_states"| RELAY
    JTC -->|"/joint_states + passive can0/can1 feedback"| RUN
    RUN -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_gripper_controller/commands"| JTC
  end
  subgraph WS["Workstation"]
    CLIENT["openarm-cod-test / capture + PID binding"]
    MAP["OnlineMap / World / ControlFeed"]
    SELECT["Backend config / local selected on this workstation"]
    LOCAL["Local GPU / stop Isaac first"]
    HAND["Dual-view hand_watch"]
    BOXES["semantic_display worker / display-only World + LK / 24 packets, 2.4 s"]
    RVIZ["RViz / localhost domain 188 / Scene.draw + blue pouch and red hand boxes"]
    CLIENT -->|"Same capture + corrected survey"| MAP
    MAP -->|"Select backend"| SELECT
    SELECT -->|"local or auto Thor startup failure"| LOCAL
    LOCAL -->|"TEMPORAL_REFERENCE / TEMPORAL_LIVE"| MAP
    MAP -->|"source_xyz + source_uv + exposure JPEG"| BOXES
    HAND -->|"hand-display/*.npz / same stamp or within 100 ms"| BOXES
    BOXES -->|"/single_pouch/preview / display markers only"| RVIZ
    MAP -->|"/single_pouch/live/* + context-bound Scene.draw markers"| RVIZ
  end
  subgraph THOR["Jetson Thor / network-none GPU container"]
    MODEL["Pinned thin-chest Temporal MASt3R"]
  end
  RELAY -->|"Stamped JPEG + joint JSON over SSH"| MAP
  SOURCE -->|"Dual RGB + joint data over SSH / no control publisher"| HAND
  HAND -->|"hand-state relay / separate veto"| RUN
  SELECT -->|"thor or auto first / t0 RGB-D then chest JPEG over SSH"| MODEL
  MODEL -->|"TEMPORAL_REFERENCE / TEMPORAL_LIVE over SSH"| MAP
  MAP -->|"control-scene.json / TEMPORAL + independent heartbeat over SSH"| RUN
  CAPTURE -->|"Driver identity + original encoder samples over SSH"| CLIENT
  CLIENT -->|"--start authorization / existing PID / or interactive READY + GREEN"| RUN
```

以下保留較早回合與其他 active 模式的規則及證據。

15:22 操作者執行舊版時，左臂已實體抬起，腕鏡 scan 約 0.878，之後複驗失敗，右臂沒有動作。當時未保存複驗影像，無法由該分數還原失敗原因。**本次搜尋、視野預測及手中袋修正均為離線修改，實機取放、閉環速度與接觸驗收尚未完成。**

15:53 的另一筆起姿在驅動啟動前被拒絕，馬達未使能。左腕鏡預留包絡與機身模型交疊 4.41 mm，這是模型結果，實際接觸與間距尚未量測。本次加入停用支撐狀態下的重測入口。

16:07 的實機回合在 `transfer` 規劃期間四次出現腕鏡逾時，影像年齡依序為 224.7／236.0／223.6／224.9 ms。三次人工恢復後，第四次等待到期而停止，後續確認該輪驅動已退出。紀錄在 `~/.local/state/openarm-cod-grasp/20261206-160742-a5ZHY2kr/events.log`。本次改為獨立接收兩路 RGB，實機取放仍待操作者驗收。

16:27 舊版在第一組編碼器讀值時拒絕左 J3，未啟動驅動。當時沒有保存該角度，無法還原超界幅度。本次修正 active 專用的支撐起姿掃描，實機校正與取放尚待驗收。

17:02 實機回合已確認接觸並提袋，搬運時三次 FK 偏差為 17.28／16.30／15.30 mm，停穩後各為 4.72／6.74／5.12 mm。舊版兩次完整 `transfer` 重算耗時 7.70／8.53 秒，第三次耗盡重算次數而中止，尚未到手中袋檢查或放袋。紀錄在 `~/.local/state/openarm-cod-grasp/20261206-170234-ag7oUoX1/events.log`。本次修改仍待實機驗收。

17:30 回合 `20261206-173007-NsjycmG7` 在左腕換視角時觸發胸鏡 `RGB change 119 px`，暫停 60 秒後逾時，尚未取袋。操作者回報當時沒有人手伸入。舊版沒有保存觸發影格和等待條件，無法還原變化來源。新版會先估算左肩角度對胸鏡視野的影響，並保存暫停時的影像與關節資料。實機效果待驗證。

17:49 第 14 輪在 `right_approach` 因箱貼邊緣 20×3＝60 px 觸發，等待至 60 秒到期，未取袋。保存片段的第一告警以平移約 (0.081, −0.879) px 配準後由 60→0，下一幀由 186→6。這只解釋局部影格，不能證明完整一分鐘的狀態。本批新增相機微移複查與自動障礙重規劃，實機尚未重跑。

18:22 第 15 輪 `20261206-182220-1Ct7pXp5` 再於 `right_approach` 等待 60 秒後中止，未取袋。本輪以保存的三張觸發前後畫面及六十張停止後取樣重播，修正相機微移估計，並增加已驗曲線的雙臂、腕鏡與持袋掃掠範圍檢查。取樣不能還原完整等待期間，新控制行為尚未實機重跑。

## 終端指令與現場順序

本批實機實驗仍暫停，只更新模擬與 ROS 顯示。以下實機入口保留供恢復後核對，沒有實體端到端或隔日成功保證。

從專案根目錄先執行工作站隔離演練。需要已建置的 `laiting-openarm-test:humble` 與 `laiting-isaac-verified-control:humble`，演練建置入口見[取放說明](../README.md#工作站離線演練)，規劃與顯示依賴見[單包本機依賴](../single/README.md#本機依賴與證據)。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route active --payload package
```

演練使用 Docker `--network none`、domain 189、GenericSystem 與雙臂 JTC，沒有 CAN 裝置。演練模擬腕鏡複驗失敗、右臂進場規劃中斷、搬運中途干擾、胸前持袋偏移及左臂回位規劃中斷。演練模擬清場和放袋，不接實體相機或馬達。

原生 Temporal 3D 通路另用以下隔離演練，合成幾何會觸發停止、清場後重算、放袋與回位。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route active --payload package --temporal-3d
```

實機由操作者在工作站的互動終端執行。先保留架上後包作參照，將前包放回白桌已登錄的取料處。沿用第一包進料擺法，長邊著桌、紅色封口朝底座正 Y、袋面靠邊，放好後撤出人員。起步需 CAN 介面健康，可沿用上節的唯一手動原生控制器；若由此入口啟動新驅動，先讓兩臂停用。兩臂皆需在自然垂姿的獨立支撐位。路線、支架與線材淨空，有人守在實體急停旁。禁止把包裝遞向移動中的夾爪。供電、支撐及既有控制器交接依[實機筆記](../NOTES.md)核對。

```bash
./hardware/retail_grasp/openarm-cod-test run --route active --payload package --verify-led
```

實機請明確指定 `--route active`。此路線只接受 `package`，需要互動終端與 `--verify-led`，不能使用 `--site-ready` 跳過現場確認。

硬體恢復後，操作者可另選下列新介面候選。`--temporal-3d` 僅完成 GenericSystem 與獨立 Isaac 驗證，尚未做實體端到端取放。它維持原生正常速度與 CPU 主控制迴圈，沒有套用模擬的 3 倍或 4 倍。

```bash
./hardware/retail_grasp/openarm-cod-test run --route active --payload package --verify-led --temporal-3d
```

此旗標要求工作站的 active RViz／推論服務持續提供資料，沿用 `READY`、`GREEN`、`PLACE-XXXX`、腕鏡搜尋、胸鏡袋面註冊、夾持及 test pause。一般 `run --route active` 未加旗標時沿用 RGB 差分與視線禁區；`shelf-auto` 已預設 Temporal 3D，並依其放袋檢查自動張爪。

1. 輸入 `READY` 授權本輪查詢編碼器、使能及單包取放。active 不執行 CAN 復原。每次初始化取一組胸鏡 RGB-D 與關節資料，工作期間監看使用 RGB。空槽、起姿、資料時效、下降、退爪及兩臂回程都需通過預檢，缺失時在驅動啟動前停止。
2. 等待 `awaiting_lamp`，目視核對兩臂關節燈號後輸入 `GREEN` 或 `RED`。胸鏡監看和規劃服務就緒後，先從當下實測姿態檢查校正路徑。只有需要校正的一側會先微動。取像或驅動交接時需要校正的軸都須實測回到 URDF 範圍內，並通過 `recheck_start` 全程重規劃才抬臂。之後左腕搜尋並以新影像複驗。健康腕鏡找不到印花時，仍可在人員已撤出後取原登錄位置的預放第一包，取料及胸鏡視野預檢持續有效。
3. 提袋後先確認右臂停穩、夾持有效，再複查腕鏡與胸鏡遮罩。需要時左腕從停穩點換視角，右臂命令保持，連同袋體重算搬運及回程。到架上方後由胸鏡辨識手中袋，量測不足時保持夾持並自動重看，三次有效新觀察仍無法配準即中止，未確認前不下降。
4. 放袋前依終端提示目視確認包底確實受支撐、槽位空且雙手已撤出，輸入本輪 `PLACE-XXXX`。模型約 4 mm 的保守包絡間隙仍需這項現場接觸確認。
5. 未加 `--temporal-3d` 時，RGB 變化先對照當段已驗軌跡。只有完整可見的小區域，其整段視線體積都在雙臂、腕鏡及持袋掃掠範圍外，才可維持行進。其餘先停止續發軌跡，停穩後自動複查。清場或固定小區域的禁入體建模及路徑檢查通過後可自動恢復，不用輸入 `RESUME`。無可行路徑時等待變化或清場，每段等待最多 60 秒。等待時雙臂可能仍在出力，路線也可能自行恢復，請勿伸手或進入工作區。`READY`、`GREEN`、`PLACE-XXXX` 保留，夾持異常交接仍可能要求 `RESUME-XXXX`，袋子掉落時依終端輸入 `RED`。若放袋確認期間出現中斷，須重新目視確認並使用新的 `PLACE-XXXX`。

active 在雙臂有獨立支撐且停穩的垂姿下，容許旋轉關節初始讀值最多超界 0.75°。超過 0.5° 還須有本輪兩筆同方向、各與交接讀值相差不超過 0.0025 rad 的證據。原始讀值保留在 `active-data/capture.log`，成功取像後的 `data.npz` 保留兩組回授。`measured_joints` 供影像遮罩使用，預檢的 `support_recovery.motion_authority` 固定為 false。示教、一般 survey 與取放軌跡限位不變。

工作站先檢查校正路徑，GREEN 後再以當前雙臂角度呼叫 `support_sweep`。用 [MoveIt Humble 的狀態檢查服務](https://github.com/moveit/moveit2/blob/humble/moveit_ros/move_group/src/default_capabilities/state_validation_service_capability.cpp) 檢查實測幾何、界內目標和雙臂不同步時的碰撞。程式另驗證指令目標嚴格在界內，保留 0.015 rad 回授保護。控制器只收到一次 2 秒校正，夾爪不動。必須確認 ROS 和 16 路 CAN 持續更新、全部轉軸入界且穩定 0.30 秒，才會出現 `supported_rest_recovered`。5 秒內仍未到位會停止，維持支撐並依[啟動筆記](../NOTES.md)交接。

**`shelf-auto` 右肘支撐起姿**僅在右 J4（`openarm_right_joint4`）的 URDF 下限為 0，且取像前後兩筆原始讀值與校正前實測皆在 [−0.0025, 0) rad 時，允許免 `RECHECK` 自動微彎。`GREEN` 後通過掃掠檢查，目標取 0.01235 rad 與當前角度加原行程上限的較小值。只校正一次，全部關節入界停穩且重新驗路通過才可抬臂。掃掠後才跌出下限則中止。

自行啟動新驅動的流程會查上一次有 `native_started.json` 的回合。若該輪在 `supported_rest_recovery` 中斷，右肘目標由負轉正，且至少 2 秒的實測全為同一負值，回顧會記錄 `stalled_elbow`。本輪兩筆偏低讀值若都與該位置相差不超過一格編碼器，先保持停用並重測。右肘和左腕每輪共用一次自動重測。若前一輪驅動可能仍在出力，維持支撐，勿直接重跑。

若自動重測機會已用完且右肘仍在上述範圍，程式會建立 `active-data/elbow-hold`，列出上次目標、樣本數、實測值與本輪取像前後兩筆讀值，保持停用等待故障排查。勿強推或反覆重測。排除原因、確認雙臂停用且獨立支撐穩定、撤手並淨空後，可輸入 `RECHECK` 重新取像與讀取角度。重測本身不會微彎，通過後沿用本輪 `READY`。若仍在原位附近，終端持續等待，不再反覆提示 `RECHECK`。可輸入 `RED` 中止。

若起始偏差過大或兩筆跨越下限，依 `RECHECK` 提示確認雙臂紅燈停用、獨立支撐完全承重，再檢查支架及線材，讓右肘自然微彎，勿強推。撤手並確認淨空後才輸入 `RECHECK` 重測，無法安全調整請輸入 `RED`。其他模式沿用原有起姿規則。

12/08 20:09 回合 `20261208-200917-c1FYq7kI` 的右肘目標為 0.005 rad，實測從 −0.002480 到 −0.002098 rad。20:18 回合 `20261208-201810-MwhmdDCp` 改用 0.012139 rad 目標，實測從 −0.002480 到 −0.001335 rad。20:21 回合 `20261208-202146-TMlF65Aw` 的目標為 0.012350 rad，校正前後均為 −0.001335 rad。三輪均未入界、未抬臂。

先前離線重播 20:21 的起姿，輸入 `READY` 後直接進入規劃，未要求 `RECHECK`。上述三輪及 19:46 回合 `20261208-194609-zIPfsuZB` 的隔離 MoveIt 預檢均保留 22／22 個示教點、4 mm 模型間隙及雙臂回程。20:21 校正掃掠檢查 8 點，兩組通過重新規劃的入界回授均為合成資料。重播三輪實測位置時，缺失的速度以零模擬，均只送一次校正且未誤判成功。

20:42 回合 `20261208-204246-iBEfKsjK` 的右肘目標達 0.012350 rad，97 筆實測均為 −0.001335 rad，後續被動觀察仍未量到位移。離線回顧判定 20:21、20:42 無位移，20:09、20:18 有位移。終端重播以 20:42 起姿觸發一次自動重測，換用 19:46 封存資料後沿用 `READY` 進入規劃。12/08 20:52 回合 `20261208-205259-ZF46kolK` 首次取像、自動重測與人工重測共六筆讀值均為 −0.001335 rad，驅動未啟動。

回查 12/03 回合 `20261203-131057-LwpdgTbZ`，支撐校正的 44 筆右肘回授最高為 −0.002098 rad。首次過零發生在後續多軸 `taught_start`，當時目標為 0.012338 rad，實測為 0.002480 rad。這筆紀錄無法證明單獨微彎能入界。

若起姿只出現機身與左腕鏡包絡交疊，且找到可行的支撐位置建議，程式會保持 HOLD，若尚有自動重測機會就重測一次，舊資料保存為 `blocked-start-auto`，期間保持淨空且勿碰手臂。持續失敗才依條件顯示 `support_hint`。僅在驅動尚未啟動、雙臂紅燈停用、有獨立支撐且確認無實體卡碰時，依現場手動示教方式調整左腕支撐，使其維持垂姿並朝機器人自己的左側遠離機身。終端位移量是建議，沒有可執行軌跡，不會自動移臂。支架、線材、架緣須淨空，有卡碰或無法調整時輸入 `RED`。

調整後撤手，依提示輸入 `RECHECK`。在此提示輸入 `READY` 或其他無效文字會留在原輪等待，不觸發重測或使能。輸入 `RED` 中止。舊資料保存為 `blocked-start-N`，程式重新取得一組 t0 與關節，由實測起姿重算觀察、取料、下降及回程，通過後沿用本輪 `READY` 繼續。其他碰撞或一般取像失敗仍結束本輪。支撐建議的靜態檢查將腕鏡包絡各面額外留 10 mm，碰撞模型與檢查持續保留。

啟動時若左肩／肘在支撐垂姿附近出現受限變化（左臂第 1、2、4 軸偏差向量長度最多 0.08 rad），程式以新編碼器重算完整路線，包含下降、退爪及兩臂回程。其他關節或夾爪改變超限仍停止。名義觀察終點受阻時可找替代終點，每條路都從實測起姿驗碰，碰撞起點仍保持 HOLD。

220 ms 影像門檻保留。空手停穩的腕鏡輕微延遲仍只允許原地重取，最多四次、每次 0.55 秒且兩鏡各需三張新影像。其他影像失效會停止續發，須恢復新鮮雙鏡與停穩條件才重新檢查。來源改變、無有效影像或未達清場／建模條件時不會繼續。

`XXXX` 由當輪終端產生。`RED` 會中止後續指令，危急時使用實體急停。短軌跡窗的真機停止時間、距離及承重保持尚未驗收，不能據此承諾避人。卸力需先支撐承重，依實機筆記確認停用回報與紅燈。

## 感知與規劃範圍

左腕沿用 `/camera/fixed_left` namespace。左臂抬起後，程式依本輪 `plan.json` 的搬運路徑預測胸鏡遮擋。只採用與取像指紋相符的資料。若起姿經過修正，則改用重新規劃的預覽。預測遮擋過多時，先從實測姿勢檢查左肩調整路線，再於新角度附近搜尋包裝印花並取新影像複驗。這段期間右臂保持原位。取料與搬運路線另依新姿勢重新規劃。

印花分數只反映可見度，腕鏡正常收圖但所有角度都找不到印花時，仍沿用原取料位，下降前需胸鏡持袋量測。兩種模式保留搬運視野預檢與腕鏡／袋面複驗。未加 `--temporal-3d` 時，搬運預測要求遮罩不超過 68%，線上遮罩超過 72% 即停。未遮罩區任一通道差值大於 26，經 3×3 開運算後，最大連通區達 60 px 仍觸發。`active_visibility_first` 是搬運投影遮罩比例，`RGB change` 是影像差分，兩者分開判讀。Temporal 模式由相機健康及已配準 3D 場景判斷障礙，不把像素變化本身當作障礙。

胸鏡沿用歷史 [chest-survey.json](../../hand_guided/chest-survey.json) 外參，支架、線材與安裝幾何仍待實機驗收。投影遮罩可能同時遮住人手。本批僅借用 [BAVO-Bench v2](https://arxiv.org/abs/2609.37292v2) 的共同機器人座標及主動換視角概念，尚未重現其 A-FAR 策略或 CVG 評估。

初始化時由架上同款包裝的 RGB-D 估算印花比例 `chest.print_scale_m`。工作期間只用 RGB，在架上方停穩後以印花配準修正名義袋框內的 `dy/dz/roll`，平移合量最多 12 mm、roll 最多 5°。它假設印花近似平面、位於名義袋框 x=−7 mm，保留厚度方向及其他姿態先驗，無法量出完整 6D 袋姿。匹配需靠近預測夾持位置、跨袋面兩端，並有三張不同時戳影像一致支持，避免把後方同款包裝當成手中袋。變形、遮擋、尺度或匹配不足會要求重新觀察。`pouch_adjustment` 同時更新投影與規劃中的攜袋包絡，下降、退爪及回程都重新驗碰，仍需 `PLACE`。

以下差分、微移複查及 0–2 m 視線禁區描述未加 `--temporal-3d` 的模式。

相機微移複查只對原始 t0 參考影像估計 0.35–2.75 px 平移，不調旋轉、尺度或曝光，也不累積上一幀位移。原告警區不參與光流估計，需至少 24 個分散特徵、雙向追蹤誤差小於 0.12 px，且有效特徵至少七成支持相近位移。配準後重新檢查所有區域，達 60 px 的變化仍送幾何檢查。僅容許插值留下的零星邊緣殘差，原告警內仍有完整 3×3 未解釋區塊便保留警報送交後續路線檢查。平移缺少有效來源的邊界使用原差分，基準影像不會被新物體更新。

`RouteSweep` 綁定 MoveIt 已通過的同一組指令曲線樣本，涵蓋雙臂活動連桿、腕鏡包絡與當前持袋框。以胸鏡座標中的 26-DOP 包絡及 25 mm 採樣餘量比較全段曲線和當下實測姿態，再與相同的 0–2 m RGB 視線禁入體比對。最多六個完整區域、合計外框不超過畫面 5%，且離邊界與機器人遮罩至少 8 px，全部與掃掠體分離時才回報 `outside_3d`。這只用於新鮮雙鏡下的可重接行進階段，已有障礙、視野受限或區域不完整時仍停止。換階段、暫停或場景改變會作廢掃掠體，須重新驗證曲線。

停穩後清場需至少六組不同時戳的雙鏡新影格，持續至少 0.7 秒。新障礙只在可重接路線階段接受單一、完整可見且穩定的小區域，至少觀察 1 秒。輪廓須離邊界及機器人遮罩留 8 px、寬高至少 6 px、外框不超過畫面 5%，多塊、移動、遮蔽或不確定時繼續等待。已知物體被機器人遮罩蓋住、或只剩小塊殘影，都不能當成清場。

`rgb_obstacle` 由胸鏡像素框建立 `chest_rgb_obstacle`，將光學原點到 2 m 的整段視線分成二十層並加 25 mm 餘量，沒有估計物體深度。MoveIt 以此禁入體重驗所有活動連桿、腕鏡與持袋曲線。回程或搬運可改道，取料須逐一保留必要點。已通過規劃、持續可見的同一靜態物體可延續至下一階段，閉爪前另驗實測與命令兩組指寬，夾取及提袋另逐點檢查袋體。接觸階段新出現或移動的物體須等清場，不能改動接觸點。

這是研究用 RGB 幾何條件，沒有認證人員偵測，也未驗收實機停止距離或動態避人。胸鏡外參、機器人遮罩及未觀察區仍有限制。桌架與後方參考包沿用 t0 場景，工作中只增刪一個 RGB 視線禁入體，沒有更新深度地圖。

### 相機發布者確認

[取像程式](../single/capture.py) 只在各 topic 首次確認時等待尚未出現或節點名稱與命名空間均為未知的發布者。確認、暖機和同步取像共用原有 10 秒。每個 topic 都須有唯一且身分正確的發布者及有效 GID。確認後若發現發布者消失、身分不明或 GID 改變，立即中止。所有來源確認後才開始同步影像，取得至少三組且複核 GID 後才查詢編碼器。

12/08 20:37 回合 `20261208-203732-KjaKqgmB` 在首次查詢編碼器前，因 `/camera/camera1/color/image_raw/compressed` 發布者檢查失敗而停止。舊紀錄未留端點詳情，無法確定原因。後續 NUC 唯讀觀察曾見同一 GID 從未知身分轉為 `/camera/camera1`。五次不查編碼器的胸鏡 RGB-D 測試均通過印花與貨架檢查。另以 20:33、20:21 封存資料離線重跑 MoveIt，均保留 22／22 個示教點、4 mm 模型間隙和雙臂回程。隔離測試 418 項通過，未實機移臂。

### 胸鏡印花比對

初始化時，[stationary_print](../single/scene.py) 先用 270、340、440 px 參考圖比對胸鏡的深度配對影像。三種尺度完全沒有可用投影且畫面通過靜止檢查時，在同一影像改試 305、355、390 px。原三種尺度留下兩個各至少有 40 個匹配點的投影、且需複核時，保留兩者並加試 305、390 px。複核須在原影像取得至少三個投影且各有至少 40 個匹配點。後續最多抽查八張影格，至少三張須支持同一包裝，並通過既有中心偏差、重疊率與單一包裝檢查。袋面座標取自原始深度配對影像。

12/08 21:53:33 回合 `20261208-215333-3egbz3cI` 的原三種尺度均無可用投影。離線重播改試 305、355、390 px 後分別取得 87、92、95 個匹配點，通過印花一致性檢查。隔離 MoveIt 驗路檢查 8,306 個狀態，保留 22／22 個示教點。

12/08 20:33 回合 `20261208-203303-4rPxSm1n` 原先因 `insufficient print consensus` 停止。離線重播時，305 px 補足第三個投影，最終採用原 340 px 的 83 點結果。其餘九輪封存資料的匹配點數不變。20:33 的隔離 MoveIt 預檢通過 8,305 個狀態，保留 22／22 個示教點、4 mm 模型間隙及雙臂回程。隔離測試 414 項通過。右肘能否實際微彎入界及整輪取放仍待實機驗證。

## 示教搬運與中斷重播

[single/planner.py](../single/planner.py) 在 active 初次提袋預測時讀取 [taught-route.json](../taught-route.json) 第一包的 22 個搬運節點。舊末段若與前包等物件衝突，便從最後可用節點銜接本輪槽位上方的架前姿勢。後續求解沿用實測起點。帶袋搬運因人手暫停後，[session.py](session.py) 以 `REJOIN` 記錄恢復，[worker.follow_knots](worker.py) 依序核對尚未送出的節點。受阻區間才嘗試局部重接，最終目標必須保留，無解則停止續送。查 `active_plan` 的 `carry_reference`、`repaired_spans` 及 `active_resume` 可追溯實際採用的路段。

啟用 `--hand-stop` 時，`hand_watch` 的 SAM3 只查 `human hand`，包裝對齊另行處理。取料接近或搬運已停穩 0.45 秒、左臂穩定、僅一隻手經雙鏡確認持續擋路至少 0.45 秒，且估速 ≤0.05 m/s、中心偏移 ≤20 mm，才可嘗試一次 `hand_detour`。單鏡未解、觀察臂重疊或手仍快速移動時不嘗試。MoveIt 暫時加入 `active_stereo_hand`。空爪 `right_approach` 必須接回第一個未送出節點，保留後續取料與下降動作。帶袋 `carry_to_shelf` 最初選前三個未送出節點中的最後一個，後段仍受阻時可延後重接，保留原終點。無解時保持暫停等待清場。

`~/.local/state/openarm-readiness/detour-718CZrDM/real.log` 的舊固定左鏡 19 張標註抽幀，12 張有手均檢出、7 張無手均未報手，首組後雙鏡 SAM3 中位 1,152 ms。同一批 `fast.log` 雙鏡 CPU 偵手中位 52 ms，左鏡有手 12／12 命中、無手 7／7 未報手，胸鏡均未檢出，無法驗證雙鏡定位。兩組時間均不含現場通訊與制動。`focus.log` 的 59 項測試通過，`final0.hand`、`finalactive-data.hand` 僅驗證合成手盒觸發暫停及清場後重驗，沒有持續擋路時成功繞手的實機證據。

從倉庫根目錄執行以下離線重播。工作站使用 `laiting-isaac-verified-control:humble`、domain 189、無網 Docker，封存輸入唯讀，無 CAN。

```bash
r="$HOME/.local/state/openarm-readiness/route-7Dn099mZ"
for scene in final0 finalactive-data; do
  bash hardware/retail_grasp/active/replay-obstacle "$r/$scene" --hand-clear
done
bash hardware/retail_grasp/active/replay-obstacle "$r/final0" --hand-detour
```

`--hand-detour` 在 `final0` 依序測兩個開發時選定的靜態合成手盒。中心在 (0.320, −0.334, 0.507) m 時立即衝突，保持暫停。移至 (0.738, −0.313, 0.353) m 時原路線在 0.478 秒處預測衝突，繞行後接回索引 3，保留後續 17 個節點。見 `~/.local/state/openarm-readiness/rejoin-kIGuyQn7/both.log`。手盒時齡設為 0.15 秒，僅首個預測窗檢查時序交會，全段另做靜態掃掠。重播未測取料繞行、真人動態或線上雙鏡投影，亦未取得已驗證外參或實機制動證據。

`final.log` 的兩組資料分別保留 19、22 個示教節點。`hand.log` 使用合成三維手盒及合成清場時戳。手盒遠離時無交會，逼近時觸發暫停。清場後兩組均在第 26 個時間步通過續行條件，分別重驗剩餘 10、11 個節點。移除 `--hand-clear` 可重跑持續阻擋的 40 mm 方塊，兩組 `obstacle.log` 均未找到通過驗碰的繞路。`tests.log` 記錄 78 項 pytest 及 294、41 項 unittest 通過。這些結果未驗證真人辨識、實體制動、續行或移動底座上的取放。

抬左臂、調整視角、右臂到起點、搬運、退爪與回程在轉折點採零速分段。右臂靠近取料位時保留未走完的必要路點，另外檢查平滑後的完整指令曲線。原第一包進料及新的夾持回授沿用現有套件，仍需真包裝驗收摩擦、重量、袋底接觸與放置穩定性。

若先前看到 `no checked descent`，可在該輪的 `active-data/plan.json` 檢查 `right_transfer.final_descent.hold`。active 會搜尋偏航候選，必要時將下降從四步細分為八步一次。8 mm／5° 內的初始下降逆解殘差可觸發原槽位的傾角與偏航適配，再重新求解。最終逆運動學誤差上限維持 3 mm、2°，袋底包絡與架面的目標間隙為 4 mm，沿途至少留 2 mm。候選須通過支撐、下降、退爪及兩臂回程檢查，預檢失敗原因寫入 `plan.json`，找不到完整路徑仍停止。

左臂直線抬升或回程受阻時，規劃器依本輪起點與終點產生肩關節繞行候選，檢查關節限位與整條路徑的碰撞風險。若這條路不可行，仍可由 OMPL 尋找其他路徑。

右臂進場、抬升、搬運及下放時，程式以編碼器和正向運動學（FK）估算夾爪位姿，與未補償的目標比較。最快每 40 ms 檢查一次新回授。移動中超過 14 mm 或約 6°（靠架下放為 8 mm 或約 4°），持續至少 0.25 秒、取得至少三筆新樣本且沒有明顯改善，才觸發夾爪偏差修正。原本的關節、夾持、影像與操作者停止條件仍各自生效。

程式先讓已送出的短軌跡停穩，再依量測做有限度的關節補償。`active_tracking_recovered` 記錄觸發與停穩後的 FK 誤差，兩者參考的路徑位置不同。手中袋尚未登錄時，搬運修正優先用 `refine` 銜接到同一觀察點，原路徑與 trim 後命令都驗碰，再驗實際 spline。修正後延續減速檔位，以剩餘關節路長判斷進展，最多六次搬運修正，連續兩次未改善即停止。

`active_tracking_replan` 現在記錄完整放置重算。已登錄袋姿後出現新的 trim、靠架接近段補償改變，或局部銜接無可行路徑時，才重算搬運、下降、退爪及回程，完整重算仍最多兩次。既有 trim 本身不會反覆消耗這項次數。最後下降保留未走完的必要路點，無完整可行路徑或夾持失效仍停止。剩餘關節路長在改道時可能增加，因此仍可能保守中止。

終端約每兩秒顯示 FK 偏差、關節速度、胸／腕影像年齡及胸鏡檢查頻率，`active_plan.elapsed_ms` 記錄規劃等待。`active_hold_low_velocity` 僅為首次低於速度門檻的取樣，無法當作實機停止時間、距離或人手避讓成效。

## 每輪實機回顧

工作站在 `READY` 後建立該輪目錄。開始取像時，`active-source.sha256` 保存本機控制、感知與規劃檔的指紋，不完整時保留 `active-source.partial`。這份清單用來比較各輪本機程式差異，尚未比對 NUC 收到的檔案。`active-prepare.log` 保留驅動啟動前的訊息。終端略過 RViz 的長座標陣列，完整 `active_path` 仍存入 `events.log`。

一般結束或出錯離開時，工作站用 `active/review.py` 寫入該輪 `active-review.json`。補收紀錄後也會更新。摘要優先讀 `nuc-events.log`，缺檔或空檔時改讀 `events.log`，避免同一個事件計算兩次。取像時已中止的回合可從 `capture.log`、`plan.json` 或啟動訊息查原因。各段秒數包含當段等待和規劃，沒有資料的欄位無法判定實際狀態。`cycle_complete` 僅代表程式回報單包放爪和回位完成，袋子是否穩定仍需現場確認。

RGB 警報會把 `rgb_change` 的時戳、320×180 影格座標下的 `bbox_xywh/area_px`、排除遮罩比例、關節與 `panel` 編號存入事件。最多暫存八組診斷，離開相機監看程序時才嘗試寫出 `rgb-holds.png`，強制終止可能沒有圖片。每組上排為前幀／觸發幀／下一幀，缺失留黑，下排為初始化參考／排除遮罩／變化連通遮罩。圖片由 NUC 經既有 `host.py`、`trial_records.py` 收回本輪私有目錄。

等待時約每三秒記錄 `active_hold_status`，含原因、速度、`blocked_samples/moving_samples`、`fresh_pairs`、`fresh_camera_pair`、`stationary_candidate`、`rgb_check` 及 `waiting_for_clear`。`active_region` 約每 0.2 秒更新候選像素框。`chest_alignment` 保存 `raw_px/residual_px/shift_px/corrected/unexplained_px`，`active_swept_volume` 記錄已驗樣本數，`active_change_outside_route` 記錄當時視線體與路線分離的判定。若與路徑可能相交，`potential_overlap` 會記錄連桿或袋體、實測或計畫姿勢及相交的視線區間。該區間不能代表量測到的物體距離。摘要保留 `last_chest_alignment`、`swept_segments`、`last_outside_route` 及每次暫停的 `recovery=clear/obstacle`、`detour_rejected`、`resume_strategy`。障礙模式需同階段 `active_plan` 的 `validate` 通過才記 `resumed` 與 `validated_checks`，不等於整輪完成。

`active-review.json` 的 `right_elbow_recovery` 記錄右肘支撐校正的起點、終點、最高值及首次入界階段 `first_in_range`。舊紀錄的控制器速度欄可能空白。新版在右臂 `startup`、`supported_rest_recovery` 和 `taught_start` 階段，將與控制器時戳相差不超過 50 ms 的 `/joint_states` 另存於 `tracking.jsonl` 的 `right_elbow_joint_state`，包含時戳及可用的位置、速度、力矩回報。缺值不補零，僅供診斷。隔離測試 425 項通過，未更改動作命令或保護條件，新增診斷與終端行為尚未實機驗證。

工作站如突然斷電或程序被強制終止，可在已有檔案的情況下手動重建摘要。下例只讀已存的實機紀錄並更新衍生摘要，沒有硬體命令。

```bash
python3 hardware/retail_grasp/active/review.py "$HOME/.local/state/openarm-cod-grasp/20261206-170234-ag7oUoX1"
```

下一次調整先比對啟動指紋、最後階段、影像配準、停止及繞行原因，再用該輪量測重算或加入模擬測試。早期缺失欄位仍保留未知，16:27 的原始角度也無法補回。

## 部署與 RViz

`run` 透過 SSH 別名 `tidybot_openarm` 接到 NUC 常駐 `openarm-dev`，沿用手動驅動時採其實際 domain，新啟動驅動和相機為 domain 4。`active_rgb_reader` 使用獨立訂閱執行緒接收與解碼兩鏡，主控制迴圈讀取新影像快照與故障紀錄。規劃服務在獨立 localhost domain 191 執行，JSON 請求及回覆以 `request_id` 配對，新增 `recheck_start` 檢查受限的新起姿。中斷後先收完舊回覆並作廢，再按新關節與觀察重算，已檢查的舊曲線不會直接續發。工作站預檢規劃使用無網容器與 domain 189。

```mermaid
flowchart LR
  subgraph WS["Workstation"]
    CLI["openarm-cod-test / active prepare"]
    REVIEW["active/review.py / offline trial summary"]
    LOG["active-review.json / active-source.sha256 / rgb-holds.png"]
    CLI -->|"active-prepare.log / capture.log / plan.json / tracking.jsonl / nuc-events.log or events.log / RGB evidence"| REVIEW
    CLI -->|"Local source hashes before capture"| LOG
    REVIEW -->|"Trial result / holds / repairs / planning times"| LOG
    PRE["laiting-isaac-verified-control:humble / MoveIt / network none / domain 189 / private left closed gripper geometry"]
    BLOCK["Pre-drive HOLD / no trajectory"]
    DISP["display.sh / user systemd service"]
    SELECT["single/inference.py / env then per-user config then auto Thor-first"]
    GPU["Local GPU / openarm-single-temporal:local / stop Isaac first"]
    MAP["map_viewer.py + live_view.py + route_view.py / localhost domain 188"]
    FEED["ControlFeed / shelf-auto default or explicit Temporal 3D / capture + payload context"]
    PIPE["openarm-cod-test / operator stdin / independent heartbeat"]
    RV["Active RViz / domain 188"]
    CLI -->|"request.json / measured_joints + preview joints + support_recovery / t0 print_scale_m"| PRE
    PRE -->|"Accepted plan.json / lift + pickup + descent + withdrawal + both returns"| CLI
    ELBOW["shelf-auto / verify both raw right J4 samples"]
    CLI -->|"Before MoveIt / supported_observation"| ELBOW
    ELBOW -->|"Larger offset or samples across zero / manual RECHECK"| CLI
    REVIEW -->|"Latest native_started.json run / tracking.jsonl / stalled_elbow"| ELBOW
    ELBOW -->|"Both low samples within one encoder tick of stalled position"| BLOCK
    ELBOW -->|"Small offset up to 0.0025 rad / no stall match / preview only"| PRE
    PRE -->|"Isolated wrist-body start conflict"| BLOCK
    BLOCK -->|"One shared automatic retake / blocked-start-auto / new t0"| CLI
    BLOCK -->|"Persistent J4 fault / elbow-hold / RECHECK after resolution or RED"| CLI
    BLOCK -->|"Persistent wrist conflict / supported adjustment / RECHECK / new t0"| CLI
    CLI -->|"active-data / events.log"| DISP
    DISP -->|"single-pouch rviz DIR --live-rgb --active-run"| MAP
    MAP -->|"t0 RGB-D scale anchor / then stamped adjacent chest RGB only"| SELECT
    SELECT -->|"local or auto Thor startup failure"| GPU
    GPU -->|"TEMPORAL_LIVE / stamped RGB pointmap + temporal labels"| MAP
    MAP -->|"/single_pouch/live/{surface,fixtures,pouches}"| RV
    MAP -->|"/robot_description / /tf / viewer graph only"| RV
    MAP -->|"/single_pouch/t0/surface / optional /single_pouch/swept"| RV
    MAP -->|"Same exposure-aligned World result / Temporal 3D"| FEED
    FEED -->|"active-data/control-scene.json / atomic latest scene"| PIPE
    CLI -->|"Operator codes + heartbeat / separate from scene packets"| PIPE
    MAP -->|"/single_pouch/preview / /single_pouch/rgb/{camera1,fixed_left}"| RV
  end
  subgraph THOR["Jetson Thor / network-none GPU container"]
    REMOTE["Pinned thin-chest Temporal MASt3R / temporal_stream.py"]
  end
  SELECT -->|"Same capture and corrected survey / SSH JPEG stream"| REMOTE
  REMOTE -->|"TEMPORAL_REFERENCE / TEMPORAL_LIVE over SSH"| MAP
  subgraph NUC["OpenArm NUC / openarm-dev"]
    C["Chest D415 / camera1 / domain 4"]
    W["Left wrist D415 / fixed_left / domain 4"]
    E["capture.py --supported-start / staged host candump / --start requires existing passive driver replies"]
    RUN["Native active session / actual driver domain D / new driver defaults to 4"]
    METRIC["MetricLane / payload context + capture + exposure / packet age <=450 ms"]
    BG["background.chest_change / bounded translation of original reference"]
    SWEEP["RouteSweep / checked both-arm curve + wrist camera + carried pouch"]
    RELAY["rgb_stream.py --joints / camera context 4 + read-only joint context D"]
    OBS["ObservationWindow / fresh chest and wrist timestamps / clear or stable ROI"]
    ALIGN["--start authorization or GREEN / recheck J4 / checked correction / verify settled in range"]
    RGB["active_rgb_reader / separate context 4 / subscription executor thread"]
    VIEW["Capture-bound visibility hint / stopped shoulder and wrist search"]
    FK["Fresh encoder FK monitor / bounded joint trim"]
    CARRY["Stopped carry repair / same inspection goal / progress limits"]
    POUCH["Chest held-print registration / bag-frame dy, dz, roll"]
    EVID["RGB hold cache / up to eight diagnostic panels"]
    PNG["Private rgb-holds.png / write on camera exit"]
    CheckHand["Both projections / 3D stationary and timed sweeps / full profile"]
    subgraph PLAN["Localhost domain 191 / planning only"]
      WK["active worker"]
      Ref["taught-route.json / packet 1 / carry"] -->|"22 knots / initial transfer only"| WK
      WK -->|"follow_knots / checked prefix + current shelf standoff"| RUN
      RUN -->|"refine / measured q + unissued suffix after hand clearance"| WK
      RUN -->|"hand_detour / right_approach or carry_to_shelf"| WK
      WK -->|"local candidates / session appends retained suffix"| CheckHand
      CheckHand -->|"recheck or wait"| RUN
      MG["MoveIt move_group"]
      WK -->|"/apply_planning_scene / add then remove active_stereo_hand"| MG
      ROI["sync_obstacle / chest_rgb_obstacle / 0-2 m ray slabs"]
      TMPL["sync_scene / temporal_workspace / registered metric boxes"]
      WK -->|"Opt-in temporal_scene / retain body and pouch collision"| TMPL
      TMPL -->|"/apply_planning_scene / registered RGB foreground volumes"| MG
      WK -->|"rgb_obstacle bbox or null / chest calibration"| ROI
      ROI -->|"/apply_planning_scene / keep-out volume"| MG
      WK -->|"/apply_planning_scene / /check_state_validity / /plan_kinematic_path"| MG
    end
    JTC["Left and right JTC / domain D / manual driver retained when attached"]
    GRIP["Right gripper controller / domain D"]
    HW["Native V10 driver / can1 left / can0 right"]
    C -->|"/camera/camera1/color/image_raw/compressed"| RGB
    W -->|"/camera/fixed_left/color/image_raw/compressed"| RGB
    RGB -->|"Latest frames + source stamps + latched faults"| RUN
    RUN -->|"Default RGB / 320x180 chest / t0 reference / original mask"| BG
    RUN -->|"Operator lease TEMPORAL packet / actual q + validated sweep"| METRIC
    METRIC -->|"HOLD or fresh stationary scene epoch / never renew heartbeat"| RUN
    BG -->|"Raw and residual regions / alignment evidence"| RUN
    RUN -->|"Validated curve samples + actual q / calibrated RGB regions"| SWEEP
    SWEEP -->|"All sight-line slabs outside route / otherwise HOLD"| RUN
    RUN -->|"Stop new windows / measured low velocity / fresh camera pairs"| OBS
    OBS -->|"New scene epoch / clear or continuously visible ROI"| RUN
    RUN -->|"Unclassified RGB change / frames + masks + timing + q"| EVID
    EVID -->|"Before / trigger / after + reference / ignore / change"| PNG
    RGB -->|"Fresh chest image cache"| POUCH
    RUN -->|"Same-capture plan.json / measured stop / stable grip after lift"| VIEW
    VIEW -->|"Checked left-only path / rebuild transfer and returns"| RUN
    RUN -->|"t0 print_scale_m + measured FK + nominal grasp"| POUCH
    POUCH -->|"pouch_adjustment / three-frame consensus or reobserve"| RUN
    RUN -->|"GREEN / fresh RGB and supported pose"| ALIGN
    ALIGN -->|"support_sweep / measured q and inward goal"| WK
    WK -->|"Collision checks or HOLD"| ALIGN
    ALIGN -->|"One checked 2 s endpoint per affected arm"| JTC
    HW -->|"/joint_states / actual corrected angles"| ALIGN
    ALIGN -->|"In-range measured axes / recheck_start before lift"| RUN
    RUN -->|"Measured joints vs untrimmed TCP target"| FK
    FK -->|"Finish brake / settle / bounded trim"| CARRY
    CARRY -->|"JSON refine / measured q + trim + carried pouch"| WK
    WK -->|"Checked reconnection or HOLD"| CARRY
    CARRY -->|"Validate command spline / retain reduced rate"| RUN
    CARRY -->|"Registered trim changed or reconnection failed / full transfer"| RUN
    RUN <-->|"JSON request_id / q + trim + pouch_adjustment / rgb_obstacle or temporal_scene / approach, connect, refine, transfer, validate"| WK
    RUN -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_gripper_controller/commands"| GRIP
    JTC & GRIP -->|"ros2_control position interfaces"| HW
    HW -->|"/joint_states / feedback and timestamped J4 diagnostics"| RUN
  end
  C -->|"SSH / t0 RGB-D + camera_info"| CLI
  CLI -->|"SSH / python3 nuc.py active 2.0"| E
  CLI -->|"SSH / host.py / run-existing with PID binding or new supported startup"| RUN
  E -->|"SSH / raw before-after samples / capture.log"| CLI
  CLI -->|"SSH / plan.json + capture SHA + t0 data / GREEN / RED / site codes"| RUN
  RUN -->|"SSH / events.log / active_path + hand_boxes_mm + keepout + active_region / capture hash"| MAP
  RUN -->|"SSH / events.log / temporal_context + bag or placed envelope / capture"| FEED
  PIPE -->|"Existing SSH / host Docker / TEMPORAL JSON + separate operator input"| RUN
  RUN -->|"SSH / trial_records.py / nuc-events.log + tracking.jsonl"| CLI
  PNG -->|"host.py / trial_records.py / SSH collect"| CLI
  C -->|"/camera/camera1/color/image_raw/compressed"| RELAY
  W -->|"/camera/fixed_left/color/image_raw/compressed"| RELAY
  HW -->|"/joint_states / feedback only"| RELAY
  RELAY -->|"SSH / stamped JPEGs + joint JSON / no control interface"| MAP
```

初始化深度使用 `/camera/camera1/aligned_depth_to_color/image_raw/compressedDepth`，內參為 `/camera/camera1/color/camera_info`。`active/display.sh` 啟動獨立的 user service，在 localhost domain 188 執行 active RViz。`live_view.py` 經 SSH 唯讀接收 NUC domain 4 的兩路 RGB，以及從實際控制 domain 訂閱的 `/joint_states`，在本機發布 `/robot_description` 與 `/tf`。關節過期時標示最後姿態，隱藏路徑及手部掃掠盒。原 domain 187 查看器保留 t0 圖層。

active 顯示保留 thin chest `rgbd` decoder，先以本輪 t0 深度與 MASt3R 點圖的中位比例做一次尺度錨定，之後只以相鄰胸鏡 RGB 點圖估計光學 Z，連續更新 temporal decoder 的幾何與特徵記憶。GPU 容器沒有網路，每次最多一筆推論，取最新影格。超過一秒的輸入間隔會重設記憶並保留原尺度錨點。`/single_pouch/live/{surface,fixtures,pouches}` 為持續更新的估計表面及類別圖層，尚無深度精度、動態物體或跨場景尺度驗收。

顯示依曝光時戳配對關節與 FK，容許兩者差最多 40 ms。幾何分組區分手臂、已夾袋、已登記放好的袋與遮蔽，這些點不建立新的前景障礙，既有 MoveIt 機體與袋體碰撞持續保留。RViz 仍可顯示已知袋體表面，分組並非語意辨識人手。配對不足標示 `unfiltered`，尺度配準失敗不畫估計障礙，也不供應原生控制場景。橘紅框是 Temporal 前景估計，紅色視線禁區屬預設模式。青色掃掠逐個繪製手部、手指及袋體，圖示移除採樣餘量，控制檢查仍保留完整餘量。

Temporal 控制模式也保留完整 `source_xyz`、`source_uv` 與同曝光 JPEG，供獨立顯示 worker 配對語意遮罩。顯示快取最多 24 筆、2.4 秒；同曝光直接配對，相差不超過 100 ms 時以既有雙向 LK 逐物件對齊，依原質心匹配 ID，配準或對齊失敗不產生新框。尚無控制 context 時使用獨立 preview `World`，其 metric 不送往 `ControlFeed`、不建立控制碰撞盒；已有 context 時沿用原控制配準。`ControlFeed.publish`、最新 RGB 選擇及 450 ms 控制期限未改，語意 `latest` 的 0.48 秒與既有預覽 18 px／2.4 秒限制保留。`Scene.draw` 與藍袋／紅手語意框並列顯示。

domain 188 的原生 active 設定預設顯示 `/single_pouch/t0/surface` 灰色 t0 背景、`/single_pouch/live/surface` 即時估計、URDF／TF，以及 `/single_pouch/preview` 的綠色已驗候選和橘色碰撞盒。盒線完整顯示，最多前十六盒標出 X/Y/Z 毫米尺寸，這是模型包絡。fixtures／pouches 類別圖層仍發布，預設隱藏。

青色手／袋掃掠與紫紅重疊點改到 `/single_pouch/swept`，可在 RViz Displays 開啟，預設關閉。重疊點可能含機器人本體，沒有物體分類或接觸量測意義。預設 RGB 模式的黃色候選與紅色視線禁區仍在 preview。地圖或關節過期會提示，無已驗路徑時隱藏綠線。一般 active 未加 `--temporal-3d` 時只供顯示；`shelf-auto` 或明確選用旗標時，同一推論也供控制端重新檢查，尚未驗收人員防護。

已有同輪資料時可重開顯示。`RUN_DIR` 使用終端印出的回合目錄，此指令透過同一個使用者服務重開相機與關節觀察。重啟時歷史路徑不會重新顯示，之後收到新的已驗路徑才畫綠線。Temporal 模式共用此服務的推論，關閉或重啟期間控制端會因缺少新鮮 3D 資料而停止續發，待新資料及重規劃通過才接續。

```bash
bash hardware/retail_grasp/active/display.sh "$RUN_DIR/active-data"
```

## Temporal MASt3R 原生接線與模擬

`--temporal-3d` 將同一份推論經 `ControlFeed` 接到原生路由。校準後讀胸鏡 RGB 和 joint stamp，原生以 `temporal_context` 宣告目前袋框或已放袋框。工作站只發布相同 capture、曝光晚於該 context 的場景，以 `TEMPORAL` JSON 沿既有 operator stdin、SSH 與 host Docker 送到 `MetricLane`。資料包最多 450 ms，需相同 context 與 capture。已支持的舊占用若遮住或尚未取得三筆獨立清除證據，就以局部保守盒送 MoveIt，按路線是否相交判斷，保留機體與袋體碰撞。地圖封包不續傳人員 heartbeat，過期或影像失效會停止續發，清場須三筆不同時戳，停穩後重新規劃，終點受阻維持等待。

[sim3d 重跑與證據](../sim3d/README.md)則以 Isaac Sim 4.5 獨立驗證 GPU 點圖、相同 `active.worker` 和物理計分。兩個入口都在單胸 t0 深度之後只用 RGB。既有單包場景左臂一開始已擺好，新增三包 `integrated` 會先以剛性腕鏡安裝變換選景，再回停泊位。三包 Temporal 僅監看，放置部分仍使用模擬姿態，尚未完成 RGB-only 避障整合或實體 sim2real 驗收。原生仍保留腕鏡換視角與胸鏡袋面註冊，正常速度不變。

```mermaid
flowchart LR
  subgraph SIM["Workstation / isolated simulation"]
    ISAAC["Isaac Sim 4.5 / network none / measured q + carry profile"]
    BRIDGE["sim3d/bridge.py / supported rays + retained local boxes / save scene before evaluation"]
    HAND["interaction.py / optional MediaPipe or SHA-bound HOI JSON / simulation only"]
    BRIDGE <-->|"Same RGB sequence / 2D hand-route overlap may veto with HOLD / no collision depth"| HAND
    GPU["Temporal MASt3R container / network none / t0 RGB-D then chest RGB"]
    WORKER["Humble container / active.worker / localhost domain 191 / execution disabled"]
    PRINT["Postrelease SIFT/PnP / chest + fixed side RGB / band fallback"]
    REPLAY["hand_demo.py / archived pointmap + scene boxes + geometric sweeps / offline MP4"]
    VIEW["rviz.sh + rviz_view.py / ROS 2 Humble / loopback domains 198-203 / flock"]
    SIMRV["decision.rviz / actual RViz runtime"]
    STOCK["Pinned 3-pouch PhysX reference / stock mode / no Temporal bridge"]
    INTEGRATED["integrated / checked wrist views then park / three-pouch study / MONITOR only"]
    INTEGRATED -->|"Every 24 ticks / frames + aligned telemetry / separate sparse model probes"| VIEW
    STOCK -->|"Independent three-pouch report"| REF["Original PhysX reference score"]
    ISAAC -->|"Cached or growing anchor, samples, scenes and telemetry"| VIEW
    VIEW -->|"/openarm_sim/{cloud,reference,camera,wrist,routes,obstacles,status,executed} / /robot_description / /tf"| SIMRV
    ISAAC -->|"Settled RGB only / placement_inspections"| PRINT
    PRINT -->|"Accepted pose or template fallback / independent PhysX score"| ISAAC
    BRIDGE -->|"Same-sequence archived scenes and decisions / no RViz runtime"| REPLAY
    MG["MoveIt move_group / planning only"]
    WORKER -->|"/apply_planning_scene / /check_state_validity / /plan_kinematic_path"| MG
    ISAAC -->|"anchor.npz / sample-NNN.npz / RGB + joints + simulation tick"| BRIDGE
    BRIDGE <-->|"Stamped pointmap + temporal labels / fixed chest"| GPU
    BRIDGE <-->|"JSON request_id / temporal_scene + validate, refine, connect"| WORKER
    BRIDGE -->|"sample-NNN.json / proceed, hold, reroute / simulation only"| ISAAC
  end
```

Isaac 的 Temporal 觀察及重規劃接搬運與固定障礙下的放後空手整理及返回，進場採預設肩部弧線。3 倍與 4 倍用於指定路段，等待推論時模擬不推進物理步數，無整輪加速或實機即時控制結論。新分支在放後停穩檢查點，用胸鏡及固定左側相機的印花 SIFT／PnP 修正校準七段範本位姿，失敗沿用範本或上次放後估計，未校準分支以該估計圈 ROI 重新觀察。保存的人手完成回合有兩筆胸鏡 PnP 讀值，PhysX 仍獨立核對放袋與接觸。原生袋面註冊沿用既有實拍 RGB。

活動人手試驗另見 [sim3d 重跑與限制](../sim3d/README.md#活動人手試驗)。LibHand 骨架動畫搭配逐指碰撞代理，未建立真實人手力學。既有 MediaPipe 的 2D 判停閘目前只在模擬 bridge，HOI-DETR 即時 checkpoint 尚未執行，原生硬體模式仍待驗證。

## 可核對證據與重跑

本批索引為 `~/.local/state/openarm-readiness/integrated-stock-20261207-1110`，[三包與連續腕鏡顯示](../sim3d/README.md#三包與連續腕鏡顯示)及去重影稽核集中在 sim3d。先前結果保留於 `rviz-stock-20261206-2247` 與 `placement-recovery-20261206-2154`。`World` 保留有幾何支持的占用射線及不確定度，三筆獨立清除證據後才解除，遮蔽期間保留局部盒。sim3d bridge 將成功生成的場景在每次路線評估前保存，HOLD 也能核對當時點圖、數值尺寸與手／袋幾何。

`83911-3x-cHTmDmTu` 在三次人手伸入後完成放袋，兩筆 RGB 袋面定位接受，並通過獨立 PhysX 計分。另有同 seed 及 seed 83912 因貨架前遮住舊占用而 HOLD 的失敗回合。原生 GenericSystem 的 `generic-system.log` 通過 275 項測試並完成 `cycle_complete`，仍是合成幾何流程。

模擬 RViz 以鎖分配 localhost domains 198–203，與原生 domain 188 分開。`integrated` 在同一 process 提供胸／腕 JPEG 和同 tick 關節更新，模型探測較稀疏，結果標為 MONITOR，HOLD 不會制動三包參考流程。原 `stock` 的 3／3 並非此模式的驗收。腕鏡先抬起選景再停泊，沒有全程維持抬手。試次 1 已釋放兩包，第二包退爪後倒下，第三包沒有 feed，整體未通過。

顯示修正每像素只畫一面，使用 RGB 匹配的 t0 支撐並隱藏未驗證的後方點。指定花瓶曝光中的後方錯點從 2,606 個降為 0，原碰撞盒不變，獨立量測深度只供 audit。這項 sim3d 顯示處理沒有改寫 native domain 188 的模型輸入。實機仍暫停，原生速度、停止距離及實體三包效果未驗收。

<details>
<summary>先前版本的驗證紀錄</summary>

前版資料根為 `~/.local/state/openarm-readiness/approach-light-20261206-1826`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `trial-2.log` | 第 15 輪保存的三張觸發前後畫面加六十張停止後取樣，63 張中的 62 次舊警報經原基準平移複查後為 0。以同輪量測起姿重驗 1,890 個指令曲線樣本，約 0.75 秒。取樣無法涵蓋完整等待期間 |
| `separate-geometry.log` | 原差分區域直接套用幾何時 62 筆都含路線相交或不確定範圍，平移複查與路線幾何分開驗證。另加四個 10×10 合成區域，三個視線體在掃掠外，一個與路線相交仍停止 |
| `cube.log` | 40 mm 虛擬立方體擋住原攜袋曲線，在相同終點下改道，751 次檢查、2.308 秒，屬 MoveIt 模型結果 |
| `online-gpu.log` | 4060 Ti 連續推論 20 張 RGB，每張 237.2–247.9 ms，每張回傳 19,200 個表面點及更新的類別體素。t0 錨定 16,912 個對應，尺度擬合殘差中位 16.6 mm、90 百分位 30.6 mm，只描述同筆 t0 擬合，不是後續深度精度 |
| `ros-live.log` | localhost domain 188 的真實唯讀觀察可收到持續改變的三層點雲、兩路 RGB、模型、TF 與路徑狀態。發布者為本機 `single_pouch_viewer`，觀察圖中沒有控制 topic。12 秒內各收到 39 組不同的三層點雲，約 3.20 Hz。每次 TF 含 27 個變換，約 17.25 Hz。上一輪已中斷，當時未顯示執行路徑 |
| `unit-contact.log` | 219 項測試通過，包含 RouteSweep 失效、新場景作廢、袋體及腕鏡幾何與獨立侵入保留。單包觀察、交付、復原測試另通過 33、4、15 項 |
| `trial-confirm.log`、`overlay.log` | 同一接近曲線重驗 1,890 個姿勢，會記錄可能重疊的連桿與視線區間。測試區域之一與右臂 link3 的包絡相交。以 ROS 訊息離線核對 24 個路徑點、240 個掃掠框線端點、候選及禁區各 480 個端點，中斷後清除 |
| `demo.log`、`繞路重播.html` | 再次規劃相同的 40 mm 方塊，1.712 秒、782 次檢查。互動重播使用本次的規劃、實際起始點雲、關節 FK 和袋體包絡，播放進度並非實機速度 |
| `end-to-end.log` | 隔離分支 219 項、工作目錄 263 項測試通過。兩輪無網模擬各完成三次自動恢復、單包夾取、放袋與回位。模擬暫停和錄製畫面重播分別執行 |

本批控制修改以錄製 RGB、合成障礙與虛擬回授驗證，真實 ROS 觀察只驗證顯示通路。尚無新控制版本實機取放、停止距離或避人成效。原始影像及輸出保持私有。

前版資料根為 `~/.local/state/openarm-readiness/approach-rgb-20261206-1755`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `first-replay.log`、`guard-final.log` | 保存的前／觸發／後影格加三十張後續樣本，共 33 張由 9 次原警報變為 0 次，首警報 60→0、下幀 186→6。204／204 高對比合成變化仍觸發，包括 20×3 區域與影像邊界。30 張事後影像沿用觸發遮罩，取樣無法涵蓋整段一分鐘 |
| `variants.log`、`detour-final.log` | MoveIt 在模型中加入合成障礙，原回程手指與禁入體碰撞，改道後驗完整曲線。初次密集採樣 772 點。加入已放袋模型後，六節點指令曲線通過 801 個樣本檢查，移除障礙後原路可用 |
| `cone-pick.log`、`pickup-info.log` | 取料重建保留全部必要點，碰到指端、腕鏡或目標的 ROI 仍拒絕。本輪在回程模型中驗證改道，實機尚未重跑 |
| `observed-detour.log`、`detour-visibility.log` | 在原尺寸胸鏡影像加入高對比方塊，以模擬時戳及固定關節回授重播。實際監看流程量到 60 像素變化，改道後檢查 568 個曲線樣本，清場後自動重驗原路。另一次規劃的 101 個抽樣姿勢均能看到合成物 |
| `closure-final.log`、`through-rgb.log` | 保持合成物位置 (130,10,8,8) 時，閉爪前檢查 58 個樣本、提袋 648 個、搬運與放置及回程規劃 5,795 個、下降 581 個。其他位置會擋到腕鏡、袋體或必要姿勢 |
| `實機測試回顧.md`、`historical-reviews.json`、`historical-inputs.sha256` | 工作站保存 14 輪實機對照與 56 份輸入檔案的雜湊，另有錄製 RGB 和模擬驗證資料 |
| `unit-third.log`、`end-to-end.log` | 首批單元紀錄 209 項通過，補強後 PR 213 項、工作樹 257 項通過，兩輪 GenericSystem 均完成三次恢復、單包取放及回位 |

上述包含錄製 RGB、合成障礙與模擬回授。自動恢復、靜態障礙延續到接觸及持袋自動重看尚未實機重跑，不能解讀為已驗收即時避人。

前版資料根為 `~/.local/state/openarm-readiness/foreground-20261206-1733`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `visibility.log`、`prepared-first.log`、`blind-replay.log` | 使用當輪抬臂實測起點，在本機 MoveIt 檢查調整左肩後，印花可見及不可見兩種模擬情境的路線，右臂命令固定。81.26% 為原位搬運遮罩預測，64.56% 為調整左肩後預測，不能解讀成 119 px 警報的原因 |
| `final-replay-ok.log`、`final-replay-zero.log` | 使用者工作樹以印花分數 0.82 或全 0 的假設重播，調整左肩後預估遮罩比例為 64.56%，重新規劃後搬運遮罩分別為 63.08%／62.96%。仍為保存起姿與合成影像分數的路徑驗證 |
| `guard-test.log` | 單色矩形經實際監視程式的模糊、投影遮罩及連通區檢查觸發 119 px，合成清場並確認後恢復。120 組生成影像對的新舊偵測數值一致 |
| `unit-code.log`、`rehearse-pr-final.log`、`rehearse-work-final.log`、`end-to-end.log` | PR 199 項、原工作樹 243 項測試通過，兩輪 GenericSystem 各完成三次中斷恢復、單包取放及回位 |
| `實機測試回顧.md`、`historical-reviews.json`、`historical-inputs.sha256` | 工作站保存 13 輪測試對照與 44 份原始檔雜湊。第 13 輪的程式指紋與修正前工作檔一致 |

上述驗證均在離線環境完成。腕鏡印花分數為模擬輸入，矩形用於測試畫面變化。舊回合缺少觸發影像，實機變化來源及新版改善效果仍待確認。

前版資料根為 `~/.local/state/openarm-readiness/carry-20261206-1708`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `before-virtual.log` | 從三組歷史停穩狀態各自重算完整放置與回程，分別耗時 4.323／4.186／4.052 秒。舊版實機只執行前兩次重算 |
| `first-repair.log` | 從同三組關節量測各自接回原觀察點，三次局部 `refine` 各 0.949／1.155／1.152 秒，另逐條驗證 spline。原回合沒有保存完整 OMPL 路點。合成後續終點及兩種袋框偏移均重新完成放置規劃 |
| `obstacle.log` | 靜態 40 mm 虛擬方塊擋住原攜袋路徑，改道後 669 次狀態檢查通過，耗時 1.222 秒 |
| `unit-third.log` | 當次單元測試通過，涵蓋三次搬運偏差、修正總量與進展限制、trim 驗碰、未更新結果作廢及 RGB 變化時停止續發軌跡 |
| `rehearse-pr-final.log`、`rehearse-work-final.log`、`end-to-end.log` | 隔離 PR 191 項、原工作樹 235 項測試通過。兩輪 GenericSystem 各完成三次中斷恢復、單包取放及雙臂回位。持袋調整左腕 0.12 rad 期間右臂命令不變 |
| `實機測試回顧.md`、`historical-reviews.json`、`historical-inputs.sha256` | 12 輪實機測試對照與 33 份原始檔雜湊，早期缺失欄位保留未知 |

上述計時為本機保存狀態的新解，包含合成回授與終點，不能等同 NUC 實機速度。尚未驗收新版實機放袋或人手即時避讓。

前版資料根為 `~/.local/state/openarm-readiness/startup-20261206-1645`。16:41、16:42 的左 J3 均超界 0.717°。16:43 的右 J5 超界 0.0178°，校正期間 72 筆讀值皆停在 1.571107 rad，舊流程誤判到位。

| 紀錄 | 驗證範圍 |
|---|---|
| `three-scans.log`、`replay-final.log` | 16:43 完整胸鏡與編碼器預檢通過。前兩輪只存一筆取樣，雙臂案例以 16:42 取樣複製成一對、配 16:43 胸鏡重建。兩者皆有取放、退爪與回程候選 |
| `virtual-work-final.log` | 右 J5 及雙臂校正案例配模擬回授，入界後重新規劃。固定右 J5 讀值時沒有抬臂 |
| `end-to-end.log` | 隔離 PR 179 項、本機 223 項通過。兩輪 GenericSystem 演練各完成三次中斷恢復及單包取放回位。新版實機校正與取放待驗收 |

前一版資料根為 `~/.local/state/openarm-readiness/encoder-20261206-1628`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `replay.log` | 16:07 影像配合 16:27 相同 URDF，合成 J3 小超界及邊界案例通過路徑預檢，含 4 mm 包絡間隙、退爪與兩臂回程。合成 1.579526 rad 超過 0.5° 上限仍拒絕 |
| `unit2.log` | 隔離 PR 169 項測試通過，含原始角度保存、兩組讀值穩定性、實測交接差異，以及校正軸未回界內時禁止提交 `recheck_start` |

以上測試使用保存影像與合成 J3 讀值，無法還原 16:27 當時角度。下列隔離演練未驗收實體校正或接觸。

| 紀錄 | 後續驗證 |
|---|---|
| `transport.log`、`pty.log` | 以本機替代 SSH，拒絕第一次超限讀值時仍保留 16 顆馬達資料。另一輪以保存影像預檢後，過期資料沒有送到實機 |
| `virtual.log` | 模擬校正後 1.571106 rad 仍超界，沒有送出抬臂路徑。回到 1.570726 rad 時，MoveIt 的 `recheck_start` 完成 9,306 次狀態檢查 |
| `rehearse-pr-final.log`、`rehearse-work-final.log`、`end-to-end.log` | 隔離 PR 169 項、原工作樹 213 項測試通過。GenericSystem 兩輪各完成三次中斷恢復、單包取放及回位。持袋換視角時，左腕調整 0.12 rad，右臂命令差異小於 1e−6 rad |

前一版資料根為 `~/.local/state/openarm-readiness/rgb-20261206-1612`。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `live-reader.log` | 相同 RGBReader 在 NUC 兩路真相機唯讀 15 秒，823 次主迴圈取樣、14 次 350 ms 主迴圈暫停，兩鏡均零次超過 220 ms，未涵蓋完整驅動負載 |
| `observed-replan.log` | 本輪實測起姿與抬臂資料加合成回授重播，左肩偏 0.055 rad 後完整重算 9,389 次檢查，預估胸鏡遮罩 80.02%→66.71%，另通過模擬提袋後換視角及兩種手中袋偏移規劃 |
| `baseline.log` | 同批基準重播的預估遮罩為 80.56%→66.60%，與上一列為不同重算結果 |
| `pty.log` | 真正終端入口與 prepare／MoveIt 依序讀 15:53、16:07 存檔，只輸入 READY，確認自動封存與重算，最後因資料過期拒絕啟動 |
| `unit4.log`、`rehearse-early.log` | 158 項單元測試通過，早期完整 mock 已驗提袋後左腕換視角與重規劃，三次中斷／恢復後完成放袋及回位 |
| `rehearse-pr-final.log`、`rehearse-work-final.log`、`end-to-end.log` | 最終隔離 PR 158 項、原工作樹 202 項測試通過，兩輪完成三次中斷與整輪 mock。另稽核持袋時左腕換角 0.12 rad，右臂命令差異小於 1e−6 |

真相機測試只驗接收程序，其他結果使用保存資料與合成回授。新版尚未完成實機取放或接觸驗收。

起姿修正的私有資料根為 `~/.local/state/openarm-readiness/start-20261206-1554`。

| 起姿修正紀錄 | 已完成結果與範圍 |
|---|---|
| `new-blocked0/plan.json`、`probe.log` | 15:53 保存資料重播確認 4.41 mm 模型交疊，保持 HOLD，沒有路徑或動作權 |
| `rechecked.log` | 模擬左腕起姿外移 37.3／37.4／37.5 mm，三例通過完整規劃，含 4 mm 包絡間隙及兩臂回程。外移 10.7 mm 的案例仍 HOLD |
| `known-good.log` | 15:22 起姿的離線重播通過整段路徑檢查，此項單獨測試不檢查存檔時效 |
| `unit2.log` | 143 項測試通過，含支撐建議不代換量測起姿、其他碰撞拒絕，以及 RECHECK 保存舊資料和重新取樣的終端測試 |
| `pty.log` | 實際 CLI 與 prepare／MoveIt 依序讀取 15:53、15:22 存檔，確認首筆歸檔、第二筆重算，最後因存檔過期拒絕啟動 |
| `rehearse-pr-final.log`、`rehearse-work-final.log` | 隔離 PR 143 項、原工作樹 187 項測試通過，兩輪 mock 均完成三次恢復、取料、放袋及雙臂回位，記錄 `cycle_complete` 與 `finished` |

現場支撐調整與重測後的實機動作仍待驗收。模擬位移僅供參考，現場間隙與接觸情形尚未量測。以下保留前一版搜尋與手中袋修正資料，根目錄為 `~/.local/state/openarm-readiness/wrist-20261206-1525`。

| 本次紀錄 | 已完成結果與範圍 |
|---|---|
| `held-unit4.log`、`rehearse-pr-final.log`、`rehearse-work-final.log` | 隔離 PR 135 項、原工作樹 179 項測試通過，兩輪最終 mock 均在進場、搬運、回位三次中斷後完成一包放置、回位與 `finished` |
| `rehearse-held1.log` | 先前隔離演練完成三次中斷與回位，手中袋偏移使用 mock 注入 |
| `coverage-replan.log` | 實測起姿加合成偏移重解，胸鏡預估最大遮罩由 81.14% 降至 67.74%，完整預測含下降、退爪及兩臂回程 |
| `no-wrist.log` | 起姿重播將全部腕鏡分數設為 0，原位輔助取料預測及四組手中袋偏移的完整規劃仍通過 |
| `calibrated-primary.log`、`calibrated-other.log` | 15:22、14:56 兩次初始化資料均通過印花比例估算和完整路徑預檢。除新增的印花比例外，規劃輸入與舊紀錄相同 |
| `synthetic-occlusion.log` | 實拍背景上投影合成持袋影像，再以右手模型遮住約 21% 至 27% 的袋面。三組偏移與一組無偏移對照均取得平面內估計 |
| `obstacle.log` | 40 mm 虛擬障礙擋住原路徑，改道後通過 750 次狀態檢查，耗時 1.326 秒 |

以上使用保存的起姿、合成偏移及 GenericSystem，尚無新版實機手中袋影像或接觸成功證據。以下保留先前有用的重放結果。

補償資料根為 `~/.local/state/openarm-readiness/correction-20261206-1508`。`route.log` 與 `workspace.log` 對同一筆 14:56 資料合計通過 5/5。原槽 x=0.29341 m 的 `route0/plan.json` 記錄初始下降步殘差 3.66 mm／2.41°，角度適配後最終下降步殘差為 0.006 mm／0.004°。兩者來自不同下降步，屬模型求解紀錄，無法當作硬體精度或接觸證據。

| 最新紀錄 | 已完成結果與範圍 |
|---|---|
| `pulse.log` | 以同一份 URDF、貨架和 MoveIt 模型，分別在搬運與靠架階段對右臂第一關節注入 ±0.042 rad 和 ±0.030 rad 的短暫偏差。持續 0.12 秒的四例均到達模擬下放位置，沒有觸發額外緩停 |
| `robust-repeat.log` | 改成持續偏差後，兩例重規劃並到達模擬下放位置，終點誤差 3.52 mm、1.33 mm。兩個反方向案例的候選包含袋體與架面碰撞，未找到完整路徑，保持 HOLD |
| `rehearse-pr-final.log`、`rehearse-work-final.log` | 隔離 PR 114 項、原工作樹 158 項測試通過，兩輪 mock 均在注入中斷後完成一次放袋、回位及 `finished` |
| `nuc-final.log`、`obstacle.log` | localhost domain 191 純規劃重放完成，40 mm 虛擬障礙改道後 904 次密檢通過，耗時 1.356 秒 |

上述偏差注入使用虛擬編碼器，未測實體手臂或袋底接觸。四種偏差各測短暫和持續兩種情況，實機可容許的方向與幅度仍待驗收。以下保留前版下降預檢證據。

下降修正的私有資料根為 `~/.local/state/openarm-readiness/descent-20261206-1457`。同一筆 14:56 影像與關節資料在 `lifted.log` 通過 3/3，`workspace.log` 再通過 2/2，合計 5/5，皆含約 4 mm 間隙、15 個退爪路點與兩臂回程。`oldercase.log` 的舊案例也通過。`views.log` 的七個幾何候選通過六個，第 3 個候選（索引 2）超出 V10 關節限位，已被拒絕。實機抬手後仍須從新取得的腕鏡畫面辨識包裝印花。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `rehearse-pr.log`、`rehearse-workspace.log` | 隔離 PR 105 項、原工作樹 149 項測試通過，兩輪 GenericSystem 均完成注入中斷、重規劃、一次放袋及回位 |
| `nuc-plan.log` | NUC localhost domain 191 以保存資料完成純規劃重放，含下降、退爪及兩臂回程 |
| `obstacle.log` | 40 mm 虛擬方塊擋住原攜袋路徑，改道後 675 次密檢通過，耗時 1.32 秒 |

上述為保存資料重放與假硬體證據，實機成功、接觸及煞停距離仍待驗收。原始影像與紀錄不納入 Git。以下保留 `~/.local/state/openarm-readiness/active-20261206-1422` 的先前結果，須按各次程式版本閱讀。

| 紀錄 | 已觀察到的結果 | 驗證範圍 |
|---|---|---|
| `rehearse-final2.log` | 隔離 PR 的 100 項測試通過，carry 中斷後重規劃，完成一次抓放與雙臂回位 | GenericSystem，包含 OMPL 零速分段修正 |
| `rehearse-actual-final.log` | 原工作樹的 144 項測試通過，同樣完成中斷、重規劃與一包回位 | 原工作樹的測試集合，仍為假硬體 |
| `rehearse-2.log`、`rehearse-3.log` | 早期完整循環與注入中斷後恢復完成 | 舊版 mock 紀錄，無現場障礙或人工反應時間量測 |
| `obstacle-final.log` | 40 mm 虛擬立方體擋住原路徑，改道後以 0.008 rad 間距做 873 次檢查通過，耗時 1.725 秒 | `replay/` 的 13:56 t0 資料、離線模型與攜袋包絡 |
| `new/camera.log` | 現場兩包佔位，沒有可承托候選槽位，規劃拒絕 | 新胸鏡資料與靜止關節，沒有動作 |
| `nuc-plan.log` | view、pickup、transfer、refine、connect 與回程規劃完成 | NUC localhost domain 191，重用先前資料，沒有實時煞停證據 |
| `test-single.log` | 29 項單包離線測試通過 | 原有預覽入口與資料檢查 |

</details>

`rehearse` 會在具備 ROS 的隔離容器內執行控制套件單元測試，再演練整輪。單包預覽測試與虛擬障礙的獨立重跑如下。

```bash
python3 -m unittest discover -s hardware/retail_grasp/single -p 'test*.py'
./hardware/retail_grasp/active/replay-obstacle "$HOME/.local/state/openarm-readiness/descent-20261206-1457/workspace0"
./hardware/retail_grasp/active/replay-obstacle "$HOME/.local/state/openarm-readiness/active-20261206-1422/replay"
```

障礙重播需要同一回合的 `native.urdf`、`request.json`、`plan.json` 與 `data.npz`，會核對 capture SHA。可改用具備這四份輸入的 `RUN/active-data`。輸入唯讀掛載到無網 Docker 與 domain 189，沒有 CAN 裝置。早期 `probe/obstacle.log` 的 752 次檢查屬另一份舊資料。

早期 active RViz 的 14:35:28 t0 與六項訂閱者紀錄屬快照版顯示驗證。本批連續 RGB 估計與模型通路以 `approach-light-20261206-1826` 紀錄為準。

一般執行結果存入終端印出的 `~/.local/state/openarm-cod-grasp/` 回合目錄。保留 `events.log`、`tracking.jsonl`、`active-data` 的快照、模型與規劃紀錄，實機回合另保留 NUC 收回的 CAN 與控制器紀錄。`cycle_complete` 只能證明對應回合的控制流程完成，實品是否穩定留在架上仍由現場驗收。

固定貨架在實拍點圖仍會有局部深度偏差。本輪用同一張起始深度量測做尺度錨定，再用周邊有參考的三維殘差估計緩變偏差。這項校正只影響前景選點，保留實際送給 MoveIt 的點座標。18:26 保存的 60 張靜止胸鏡 RGB 與配對編碼器，舊點圖分支 60 張都有掃掠重疊，新分支 60 張都沒有重疊。這份回放只涵蓋當時的起姿、照明和已看見的範圍。
