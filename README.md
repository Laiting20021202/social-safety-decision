# Social Safety Decision

碩論 **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation** 的 OpenArm ROS 2 工作區。

## 目前的研究與工程入口

| 要找的工作 | 從這裡開始 |
|---|---|
| 選研究基準、重跑實驗、查驗收證據 | [研究索引與資料位置](research/README.md) |
| 查看示教、IK、Temporal MASt3R 與 MoveIt 的共用運動架構 | [架構圖、可編輯檔與素材來源](results/motion_architecture/README.md) · [圖稿重生與研究版依據](research/motion_architecture/README.md) |
| 查看分區模型圖、雙語圖說與完整訓練設定 | [Motion A–D／Temporal A–F 架構圖](results/motion_architecture/details/README.md) · [英文／繁中圖說與參數表](results/motion_architecture/details/captions.md) · [RBF、IK 與 MoveIt 詳解](research/motion_architecture/details/motion.md) · [Temporal 詳解](research/motion_architecture/details/temporal.md) |
| 規劃初始化一次深度、工作期間只用 RGB 的三包上架與障礙重規劃 | [接續順序、文獻取捨、資料流與驗收條件](research/rgb_only_restock/README.md)（研究計畫，尚未實作或部署） |
| 讀取 Molmo3、BAVO-Bench、抓取與 diffusion 原文 | [10 份 PDF 的版本、校驗碼與 BibTeX](參考資料/README.md)（PDF 為本機忽略副本，乾淨 checkout 可依索引重取） |
| 規劃胸口與左夾爪後方相機外參、免現場校正的主動觀測 | [相機配置與啟動感知設計](research/camera_extrinsics/README.md)（提案，實機驗證待完成） |
| 錄製雙 RGB-D 與關節示範、檢查同步、取回回合 | [示教採集與回看](hardware/hand_guided/README.md) |
| 下載 OpenArm 三包取放權重、原生控制參考、新版軟袋 USD 與示範影片 | [OpenArm 夾取模型](results/three_bag_imitation/README.md) |
| 第一包示教取放與人手暫停 | 每輪人工復位至支撐垂姿。左臂觀察後，右臂沿示教路線取袋、上架、退爪，最後雙臂回垂姿。給料可用已驗證的腕鏡續走，手擋住夾口時暫停。RViz 顯示雙鏡影像、貨架袋面、雙鏡三角定位的手與隨右爪移動的持袋框。未送出的持袋路徑有碰撞時，工作站依碰撞對重驗高度或縮小補償。離線回放保留 22／22 個示教搬運點，袋底峰值由 165.19 降至 59.00 mm。實機上架待驗。[grasp-test 固定工位單包夾取](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| 白桌第一包自動續走與放袋 | [shelf-auto 固定工位自動上架](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [手動控制器與 Thor 感知](hardware/retail_grasp/active/README.md#手動控制器與-thor-感知)：沿用 `openarm-dev` 的原生驅動；Temporal MASt3R 程式預設 Thor 優先，本工作站依時效實測設定為本機 GPU。一般路段停穩、風險解除及重驗通過後續走；抬袋終點保留雙鏡連續 5 秒無手。新版待實機驗收。 |
| 白桌第一包沿示教路線上架，遇手部風險鎖定停送 | [shelf-stop 固定工位上架](hardware/retail_grasp/README.md#shelf-stop-固定工位上架)使用啟動時的胸鏡深度量測。三筆封存資料都保留 22／22 個搬運點，尚未驗證實機取放或停距。 |
| 查實體貨架取放、隔離演練與現場條件 | [auto-pick 取放預檢](hardware/retail_grasp/README.md#auto-pick-取放預檢) · [實機偵手資格前測](hardware/retail_grasp/README.md#實驗性雙鏡偵手鎖定) · [唯讀手部投影實驗](hardware/retail_grasp/README.md#唯讀手部投影實驗)（動態偵測只查人手，包裝對齊獨立處理。搬運起點有 113／115 個合成框樣本隨外參假設改判。腕鏡跨輪反向重定位 0／11，外參仍未合格。[示教搬運與中斷重播](hardware/retail_grasp/active/README.md#示教搬運與中斷重播)涵蓋取料保留節點與搬運延後重接。合成手盒近端保持暫停，另一位置能繞行重接。僅查首個預測窗與全段靜態掃掠，未驗證線上投影或實機繞手。固定架面另有 19.2 mm 預測交疊。實機夾取、停臂與續行尚未驗收） |
| 單包胸鏡抬手預覽、Temporal RViz 與左臂 mock 演練 | [終端入口、Isaac 觀察位與驗證證據](hardware/retail_grasp/single/README.md)（無實機使能或移動、不放袋） |
| 單包路線、抬腕三包模擬與物件融合 | [active](hardware/retail_grasp/active/README.md) · [本機 Isaac／Thor／RViz](hardware/retail_grasp/sim3d/README.md) · [融合、真人第二手框與雙目探測](research/object_scene_fusion/README.md)（seed 24 抬腕三包 PhysX 通過，Temporal 為 MONITOR，真人手框局部修正僅離線驗證） |
| 雙鏡人類語意、三維候選與路徑可觀測性 | [Temporal joint head、有界背靠修正與診斷](research/object_scene_fusion/README.md#雙鏡感知診斷批次)（第五輪 PhysX／MONITOR，雙鏡 head 已接回，三包閉環與實機未驗收，持袋盒的尺寸與真值比較已記錄） |
| Isaac 上架、手部追蹤與環境重建 | [可編輯整合圖](hardware/retail_grasp/sim3d/tracking-reconstruction.drawio) · [伸手停等、上架與 RViz 全程回放](https://drive.google.com/file/d/172rfX7Wysuh256Qb7fTmhrAQmqED2Hwl/view) · [100 Hz 空場上架與 RViz 全程回放](https://drive.google.com/file/d/1SMYrsZrljAckx4a3UsXl93tr4d5KoArD/view) · [V2 上架與 RViz 點雲回放](https://drive.google.com/file/d/1K8Mj6KuU8I5ajZEE2jka3BjP5chMi68j/view)（舊版 500 Hz 模擬時間完成上架，90／90 筆超時） · [新版 100 Hz、非同步追蹤與驗證](hardware/retail_grasp/sim3d/README.md#ros-2-上架與手部追蹤)（[單包鱈魚香絲驗證](hardware/retail_grasp/sim3d/README.md#單包鱈魚香絲驗證12-月-9-日)。[遮擋、相機校正與三包接觸](hardware/retail_grasp/sim3d/README.md#短暫遮擋相機偏差與三包接觸)。1× 空場嚴格測試及原生假硬體演練各完成一包。單次伸手撤離後恢復上架，Isaac 物理檢查 11／11，右臂回位。尚未驗證實機上架或主動繞手。） |
| 同曝光 SAM3 手／袋遮罩、Temporal 幾何與時序路線 | [雙鏡搬運正式重跑、恢復計時與失敗證據](research/object_scene_fusion/README.md#雙鏡搬運正式重跑與恢復計時) · [模擬入口](hardware/retail_grasp/sim3d/README.md)（同種子單手恢復延遲 7.83→0.20 模擬秒、仍 0 新鮮觀測，雙手兩場均碰到左臂，其中一場完成擺放，非即時／真機驗收） |
| 提交變更、更新 README、合併與清理分支 | [版本控制與歷史分支](docs/BRANCHES_AND_PROGRESS.md) |

21:06 空手觀察的三尺度印花回放取得 252 個背景匹配及 3,523 次 MoveIt 檢查，取放另維持同輪新鮮多幀重驗與嚴格單例條件，這些回放沒有完成新版實機驗收。

新工作由 `research_scout` 查核既有實驗、可重用基線及當期一手來源；編輯後由 `project_steward` 整理檔案、更新 README 與流程圖。兩個角色隨此專案提供。新 checkout 可執行 `python3 scripts/install_research_skills.py --install` 補齊固定版本的 19 個研究與 Isaac Sim 技能，再用同一指令省略 `--install` 核對。提交前用 `python3 scripts/check_delivery.py --staged` 檢查文件是否與更新同一個提交。[代理設定](.codex/agents/) · [技能版本](.agents/skills/skill-sources.lock.json)

[技能停用清單](.codex/config.toml)記錄本專案盤點的項目。這版 Codex 桌面程式從使用者設定 `~/.codex/config.toml` 的 `skills.config` 讀取外掛技能開關，會套用到該使用者在本機開啟的專案。

### 示教與場景更新的運動架構 · 2026-12-07

![OpenArm 共用感知、動作參考與 MoveIt 規劃流程，最後分為 Isaac／PhysX 與實機 JointTrajectoryController 執行端](results/motion_architecture/openarm-unified-motion.png)

示教動作與 IK 提供候選軌跡，Temporal MASt3R 在 t0 一次 RGB-D 初始化後用胸鏡 RGB 更新場景；MoveIt 檢查剩餘路線，受阻時嘗試改道並重新驗碰，最後送往模擬或實機執行端。這張圖整理開發中研究版本的共用邏輯；素材來自不同時間的紀錄，並非同一個同步成功回合，原生 Temporal 端到端取放仍待實機驗收。[完整圖說、draw.io／SVG 下載與適用範圍](results/motion_architecture/README.md) · [固定版本的程式依據與重生方式](research/motion_architecture/README.md)

總圖的兩個模組另有[論文模型架構圖與可編輯檔](results/motion_architecture/details/README.md)，沿用總圖的底色分區、標題與實錄圖片：Motion A–D 對應訓練、動作推論、MoveIt 與執行；Temporal A–F 對應相機、雙影格 backbone、幾何與特徵、記憶、3D 網路與碰撞場景。層數、維度、激活函數、訓練設定與部署假設集中在[英文／繁中圖說與參數表](results/motion_architecture/details/captions.md)。兩張 PNG 已目視檢查，XML、文字重疊與線穿文字檢查通過，draw.io 應用程式原生渲染仍未驗證。本輪只改圖稿呈現，沿用既有來源與訓練紀錄；RGB-D 訓練指標不能直接當成 t0 後 RGB-only 部署精度。[詳細方法與離線重生](research/motion_architecture/details/README.md)

### 貨架取放的感知與回授

`shelf-auto --start` 直接沿用操作者在 NUC `openarm-dev` 手動啟動的唯一原生 V10 實機控制器；執行命令即本輪授權，預設雙鏡偵手與 Temporal，通過即時檢查後開始，不再輸入 `READY`／`GREEN`。互動終端仍可用 `RED`／Ctrl+C 停止續送；沒有現有控制器時在取像前退出。舊 `--verify-led --hand-stop` 保留 `READY`／`GREEN` 流程。由 `/proc` 讀取其實際 ROS domain（未設定視為 0），以 PID、啟動時間、domain、外掛及同輪起點綁定；取像被動讀取已使能的 16 軸回授，回位後由原驅動保持支撐。相機維持 domain 4，關節訂閱與控制命令使用該驅動的 domain；舊互動入口自行新啟動驅動時仍為 4，active viewer／planner 為 188／189、191。此入口以固定版本的 thin-chest Temporal MASt3R 和雙鏡偵手並行監看，場景經 `ControlFeed → MetricLane` 參與驗路。程式無個人設定時為 Thor 優先；本工作站依即時時效實測已選本機 GPU，啟動前會釋放 Isaac Kit。

NUC 現已接受自動上架的 `perception=temporal3d` 完整請求，修正工作站準備成功後仍被拒絕的問題；未知模式與原有 RGB-D 身分、時戳檢查保留。RViz 恢復藍袋／紅手 3D 框及既有場景圖層，顯示配準與光流在獨立 worker 運算，控制場景仍受 450 ms 時限。476 項隔離 Humble 測試通過，同輪封存資料已通過真實 NUC 前置驗證及 `Native check-existing`，沒有送出運動或電源命令，尚未完成取放。[請求與框線驗證](results/shelf_restock/20261209-request-box/README.md)

前批直接啟動的 471 項隔離 Humble 測試通過。現有 domain 0 驅動的被動 16 軸取像與 `Native check-existing` 通過；新鮮完整預檢核對 353 個固定點、8,038 個狀態，保留 22／22 個示教搬運點及完整退爪、雙臂回程，未送運動或電源命令。補齊私有取像目錄缺少的 `candump`；左爪小幅閉合殘差只正規化私有規劃幾何，原始回授保留。[直接啟動與精選驗證](results/shelf_restock/20261209-manual-start/README.md)

前批 domain 接線修正以 461 項隔離 Humble 測試驗證，含 control domain 0 下的相機 context 4、domain 0／4 關節訂閱與未設定 domain 的 `stop-all` 身分票證。實機唯讀曾確認 domain 0 的五個 active 控制器與 16 軸遞增回授；操作者退出驅動後，後續取像走閒置狀態的兩筆編碼器查詢，尚未完成新的控制器接管或運動驗收。[本批接線與證據](results/shelf_restock/20261209-manual-domain/README.md)

工作站、NUC 與 Thor 的本機憑證查找方式見 [Secret Service 鑰匙圈](hardware/retail_grasp/LOCAL_ACCESS.md)，專案檔案不保存密碼。

12/09 已恢復工作站時鐘同步，與 NUC／Thor 的五次 SSH 量測偏差為 7.8–11.2 ms。Thor 的 312 幀即時結果，曝光至結果 P50／P95 為 446.4／513.7 ms，162 幀在 450 ms 內；本機 151 幀為 396.1／457.1 ms，因此目前選本機。前批隔離 Humble 測試 458 項通過。短暫地圖過期仍停送，停穩證據由新鮮關節與相機獨立維持；來源曝光斷續仍重置。兩個 GPU 後端均完成唯讀實測；手動控制器接管、實機運動、取放與停距尚未驗收。[啟動與限制](hardware/retail_grasp/active/README.md#手動控制器與-thor-感知) · [精選驗證結果](results/shelf_restock/20261209-manual-thor/README.md)

貨架搬運使用有時間戳的編碼器回授。中度且仍有實測進度的落後會預先降低後段速度，於下一個指令視窗與煞車尾段之後的首個零速路點生效。末端偏差由既有逐軸補償修正，送出前重驗補償後的軌跡。12/09 07:54 的 NUC 唯讀檢查確認雙路 CAN 已啟用、當時沒有驅動。現場測試仍待上電後查詢兩路各八顆編碼器。[回授辨識與實機順序](hardware/retail_grasp/NOTES.md#起點等待關節回授)

[shelf-auto 啟動量架](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架)需要複核胸鏡旋轉時，以雙向背景光流補足深度配對，再分區檢查背景與貨架。假設底座、工位與胸鏡光學中心固定。12/08 21:50、21:52 的封存資料修正後分別有 400、414 個匹配點通過複核。21:50 至 21:53 的四筆封存資料均通過隔離 MoveIt 驗路並保留 22／22 個示教點，ROS 2 Humble 隔離測試共 430 項通過。尚待實機取放驗收。

NUC [相機發布者確認](hardware/retail_grasp/active/README.md#相機發布者確認)與取像共用原有 10 秒。首次查詢編碼器前，先確認各影像來源唯一且身分正確。五次胸鏡 RGB-D 唯讀測試均通過，未查詢編碼器或移臂。

胸鏡初始化的三種參考尺度都沒有可用印花投影時，畫面通過靜止檢查才在同一張深度配對影像改試 305、355、390 px。三種投影各須至少 40 個匹配點，並經至少三張後續影格及中心與重疊率複核。12/08 21:53 實拍離線重播的三種尺度分別得到 87、92、95 個匹配點，通過印花比對。[印花比對規則與重播](hardware/retail_grasp/active/README.md#胸鏡印花比對)

[active 支撐起姿](hardware/retail_grasp/active/README.md#終端指令與現場順序)核對獨立支撐上的雙臂。使用 `shelf-auto` 時，右肘 J4 兩筆起始讀值與校正前實測均在 [−0.0025, 0) rad 時，通過 `GREEN` 與掃掠檢查才可微彎一次。自行啟動新驅動的流程若兩筆均落在上次校正無位移位置的一格內，先保持停用並自動重測；持續相同則等待排查。沿用手動驅動時以本輪被動回授檢查，仍須實測入界及重驗全程。12/08 20:52 三次取像的六筆右肘讀值相同，驅動未啟動；12/03 的首次過零發生在多軸 `taught_start`，支撐微彎仍未證實能入界。[支撐位的關節限位修正](hardware/retail_grasp/NOTES.md#支撐位的關節限位修正)

工作站的 `./hardware/retail_grasp/openarm-cod-test stop-all` 依實際 domain 辨識 NUC `openarm-dev` 手動啟動的 stock 或已驗證 `fe99c8d3458d` 診斷版雙臂驅動。雙臂及手中物品的全重在目前高度由獨立支撐承接後，依提示輸入 `SUPPORTED`，再以兩路各 8/8 個停用回報及左右關節紅燈確認卸力。[貨架取放的卸力步驟](hardware/retail_grasp/NOTES.md#結束所有取放任務並確認紅燈)

從工作站執行 `./hardware/retail_grasp/openarm-cod-test rviz` 可同時查看胸口、固定左側與 Thor 點雲。NUC 透過 SSH 傳兩台 D415 的原始 JPEG，每台最多 5 fps，工作站在 ROS domain 4 發布給 RViz。Thor 另從 domain 88 接收胸口的連續 RGB-D 影格，以 temporal MASt3R 重建表面、設施與包裝候選。固定左側提供側視及示教影像。[相機序號、RViz 話題與復原步驟](hardware/retail_grasp/NOTES.md#工作站的-temporal-mast3r-點雲)

```mermaid
flowchart TB
    subgraph NUC["OpenArm NUC · openarm-dev"]
        Chest["Chest D415 · 319522065801"] -->|"/camera/camera1 · domain 4"| Sender["Chest RGB-D relay · domain 4 to 88"]
        Chest -->|"/camera/camera1/color/image_raw/compressed"| RGBSender["JPEG preview sender · domain 4"]
        Left["Fixed left D415 · 241222061342"] -->|"/camera/fixed_left/color/image_raw/compressed"| RGBSender
        Driver["ros2_control · domain 4"] -->|"/joint_states"| Grasp["Retail grasp node"]
    end
    subgraph Thor["Jetson Thor · openarm-teach-temporal"]
        Model["Temporal MASt3R"]
    end
    subgraph Station["Workstation"]
        Relay["Thor input relay"]
        RGBViewer["RViz preview publisher"]
        Bridge["Temporal bridge"]
        Viewer["Encoder viewer"]
        RViz["Retail RViz · domain 4"]
        Bridge -->|"/cod_grasp/temporal/*"| RViz
        RGBViewer -->|"/cod_grasp/preview/{chest,left}/image_raw/compressed"| RViz
        Viewer -->|"/cod_grasp/live_robot"| RViz
    end
    Sender -->|"/camera/d415 · domain 88 over SSH"| Relay
    Relay -->|"RGB-D over SSH"| Model
    Model -->|"Three cloud layers over SSH"| Bridge
    RGBSender -->|"JPEG over SSH · up to 5 fps per camera"| RGBViewer
    Grasp -->|"/cod_grasp/encoders"| Viewer
    classDef sensor fill:#efe5f3,stroke:#8e68a0,color:#242338
    classDef node fill:#e5eefb,stroke:#6886ad,color:#1b2940
    class Chest,Left sensor
    class Sender,RGBSender,Driver,Grasp,Model,Relay,RGBViewer,Bridge,Viewer,RViz node
    style NUC fill:#edf5e9,stroke:#779775,color:#243929
    style Thor fill:#fff4e3,stroke:#aa8858,color:#392d20
    style Station fill:#f1f2f5,stroke:#818892,color:#202b3b
```

## 單胸口相機的人手侵入實驗 · 2026-11-26

固定底座 OpenArm 在桌前重複抬放右臂。唯一一顆 D415 固定在胸口，向前下方看桌面與夾爪。模擬人手從桌子另一側伸入時，本機從 RGB-D 辨識人手並保持當下肘角。人手撤離且工作區持續淨空後，MoveIt 從最新關節回授重規劃，完成剩餘動作。這次驗證採用軟體停臂與恢復，實驗平台為 **Isaac Sim 4.5 + 實體 Jetson Thor**。

[![同步錄影截圖，左側為胸口 RGB，右側為 RViz 機器人與點雲，下方為角度、間距和時間](results/isaac_chest_curl_2026-11-26/demo-hold.jpg)](results/isaac_chest_curl_2026-11-26/openarm-chest-demo.mp4?raw=1)

**[28 秒示範影片](results/isaac_chest_curl_2026-11-26/openarm-chest-demo.mp4?raw=1)**　·　[81 秒原速全程](results/isaac_chest_curl_2026-11-26/openarm-chest-realtime.mp4?raw=1)　·　[逐步量測與重算方式](results/isaac_chest_curl_2026-11-26/README.md)

| 模擬量測 | 錄影場次 | 用 repo 模型重跑 |
|---|---:|---:|
| 完成抬起、放下 | 2 回合 | 2 回合 |
| 右肘實際角位移／夾爪上升 | 35.28°／18.69 cm | 35.23°／18.65 cm |
| 手與袖口至整台機器人的最短網格距離 | 5.44 cm | 5.58 cm |
| PhysX 手臂接觸事件／網格接觸步數 | 0／0 | 0／0 |
| 逐步檢查的物理步數 | 19,340 | 19,371 |

錄影中人手在最深處停留 3.20 秒。進入保持後，撤手前沒有新的抬放軌跡段。畫面的 RViz 是同一顆相機的三維觀察視角。人手動畫的位置和網格真值只供事後量測，線上停臂使用相機影像、深度、關節回授與點雲狀態。

## 三台主機與 Docker 配置

![三台主機與容器。控制 NUC 發布感測和關節，Thor 建立點雲，工作站辨識、規劃並送回軌跡。下方附本次 Isaac 替代配置。](docs/figures/chest-curl-architecture.svg)

| 主機 | 實機部署容器／映像 | 本次模擬分工 |
|---|---|---|
| OpenArm 控制 NUC | `laiting-openarm-gateway`、`laiting-openarm-d415` 皆用 `laiting-openarm-robot:humble`。前者用 SocketCAN 讀雙臂、控制右肘，後者獨立綁定胸口 D415 的 USB、V4L2 裝置 | 由本機 Isaac 取代 NUC 的相機、編碼器與致動器 |
| Jetson Thor | `laiting-openarm-thor` 使用 `laiting-openarm-mast3r:jazzy`。NVIDIA GPU 執行 MASt3R，以 D415 對齊深度驗證點圖並融合 | `laiting-isaac-thor` 使用 `laiting-isaac-mast3r:jazzy`。獨立容器，6 CPU、16 GiB 記憶體 |
| 本機工作站 | `laiting-openarm-station` 使用 `laiting-openarm-safety:humble`，負責手部辨識、RViz、MoveIt、控制器切換和短軌跡 | `laiting-isaac-fixed-world` 使用 `social-safety-decision-isaac:4.5.0` 和本機 GPU，`laiting-isaac-curl-station` 使用 `laiting-isaac-curl-control:humble`，把 PhysX 接入相同的 ROS 2 控制介面 |

11 月 26 日的彎舉實驗透過區網、Docker host network 與 Fast DDS 通訊。**Isaac 模擬用 domain 89，彎舉實機 gateway 用 domain 88**。同一批 JPEG、PNG 深度和內參以拍攝時戳配對。工作站的 RViz 使用 X11，Isaac 採 headless 渲染。容器僅掛載各自需要的模型、輸出或裝置。

[11 月 26 日胸口彎舉的英文 ROS 2 資料流圖](docs/figures/2026-11-26-chest-curl-ros2.png)收錄當時 domain 88 的實機 gateway 與 domain 89 的模擬配置。

## ROS 2 實驗流程

| 從哪裡到哪裡 | ROS 2 介面與用途 |
|---|---|
| 胸口相機 → Thor、本機 | `/camera/d415/color/image_raw/compressed`、`/camera/d415/aligned_depth_to_color/image_raw/compressedDepth`、`/camera/d415/color/camera_info`。深度為 16 位元毫米，影像與點雲訂閱使用 Best Effort |
| Thor → 本機 | `/laiting/mast3r/points` 是經獨立深度樣本檢核的 MASt3R 點，`/laiting/mast3r/fused_points` 補入 D415 有效量測，`/laiting/mast3r/status` 提供品質與時戳 |
| 工作站 → RViz、MoveIt | 配準後的 `/laiting/scene/points` 保留光學射線原點。`/joint_states`、`/robot_description`、`/tf`、`/tf_static` 將點雲與雙臂模型放在同一座標系 |
| 停臂與恢復 | `/laiting/safety/state` 回報 `permit`、`reason`。手部深度落入右前臂掃掠區域 18 cm 內即要求保持。RGB-D 過期、缺少配準或點雲失效也會抑制動作 |
| 本機 → 手臂 | 連續淨空至少 1.3 秒後，呼叫 MoveIt `/plan_kinematic_path`，透過 `/right_joint_trajectory_controller/joint_trajectory` 送出 120 ms 的右肘軌跡段。保持期間持續讀取編碼器 |

## 重跑示範

在兩台主機各自的 repo 根目錄執行。以下適用於實驗室已建置映像的環境。首次建置、模型來源、顯示與網路設定見 [Isaac 實驗手冊](hardware/isaac_curl/README.md)。

**Thor**

```bash
bash hardware/isaac_curl/thor.sh up
```

**本機工作站**

```bash
ACCEPT_EULA=Y bash hardware/isaac_curl/demo.sh --cycles 2 --timeout 220
```

腳本會依序啟動模擬、錄製胸口影像與 RViz、檢查逐步間距，再輸出兩種速度的 MP4。執行結果在 `outputs/isaac_guarded/`。

## 接到實際 OpenArm

胸口相機 topic、Thor 的推論程式、本機的手部辨識、MoveIt 與軌跡訊息均可沿用。實機由 NUC 的 RealSense 與 CAN 驅動提供量測及致動。實際安裝的相機外參、工作姿態及可見範圍需在現場量測。模擬的彎舉設定為 36°，實機首測採 18°。NUC 預設從接近垂手的姿勢啟動。若要讓夾爪出現在胸口視野，可使用經現場量測的桌面起始姿態。NUC 和本機會核對同一份姿態檔，並保留抬肩支撐。這條交接路徑已用隔離的模擬關節驗證。實機的追蹤誤差與停臂距離留待現場驗收。[實機接入、校正與被動檢查](hardware/right_curl/README.md)

## 11 月 26 日胸口相機實驗變更

- 加入單胸口 RGB-D、帶皮膚紋理的人手與衣袖，以及固定底座 OpenArm 的可重播桌面場景。
- 接上 Thor 點雲、RViz 與標準 ROS 2 關節控制器，記錄辨識、保持、撤手後重規劃和兩次實際關節抬放。
- 隨版本提供同步影片、驗證 JSON、原始量測包、模型版本及三台主機的建置手冊。手部模型來源與授權見 [LibHand 歸屬說明](hardware/isaac_curl/assets/libhand/ATTRIBUTION.md)。

## ROS 2 工作區

```text
src/
├── realtime_3d_safety_decision/   點雲感知、障礙追蹤與自訂訊息
├── openarm_perception_adapter/    RGB-D、遮罩與量測點雲轉接
├── openarm_safety_bridge/          風險、資料時效及碰撞場景發布
├── openarm_dynamic_avoidance/      軌跡閘控、調速與重規劃請求
├── openarm_sorting_task/           目標、MoveIt 規劃與手臂 action
├── openarm_control_bringup/        共用控制、感知來源與後端選擇
├── openarm_sim/                    場景、相機、機器人資源與模擬設定
├── openarm_isaac_bridge/           Isaac 感測發布與模擬控制器 action
├── openarm_sim_bringup/            模擬 launch、MoveIt 場景與 RViz
├── hand_obstacle_controller/       模擬手部命令與測試情境
└── openarm_sim_evaluator/          模擬事件、真值與實驗量測
```

每個目錄都是有 `package.xml` 的 ROS 2 套件。Docker 透過 `openarm.repos` 取得另外兩個上游套件 `openarm_description` 和 `openarm_bimanual_moveit_config`，並以 `colcon build --base-paths src` 建置整個工作區。主機端可用 `colcon list --base-paths src` 查看套件。

## 既有 Compose 整合測試

此入口使用 domain 87 的既有控制與模擬套件。其節點和 action 關係見[既有工作區系統圖](docs/architecture.svg)。需要 Linux x86-64、Docker Compose、NVIDIA GPU 和 NVIDIA Container Toolkit。依 NVIDIA Omniverse 授權條款選擇 `ACCEPT_EULA`。

```bash
bash docker/build.sh
ACCEPT_EULA=Y docker compose --profile isaac up -d
docker compose exec -T control bash docker/entrypoint.sh python3 docker/verify_isaac.py
```

預設場景以 OpenArm 和程序生成的手部幾何測試 ROS 2 管線，`demo_rgbd` 使用既有的 RGB 顏色篩選與對齊深度。可將感知來源切換成已校正的障礙點雲，供 EdgeTAM、RGB 三維重建或之後的真機介接。

```bash
docker compose --profile isaac down
```

## 文件

胸口相機實驗的校正、被動檢查和實機首測見[實機接入手冊](hardware/right_curl/README.md)。

| 文件 | 內容 |
|---|---|
| [系統介面](docs/ARCHITECTURE.md) | 節點分工、topic 與 Sim-to-Real 資料契約 |
| [Docker 與 Sim-to-Real](docs/DOCKER.md) | 建置、驗收、資料來源設定與真機接入 |
| [程式索引](docs/CODE_MAP.md) | 程式入口、感知模組、ROS 2 節點和實驗工具 |
| [歷史交付](docs/DELIVERABLES.md) | 公開分支、原始操作說明與實驗紀錄 |
| [Docker 驗收](results/docker_isaac_2026-11-24.md) | GPU、感知、規劃及 action 的實測結果 |

現有的 Gazebo、Isaac LAN、Koch 和 Tidybot 主機流程見[歷史操作手冊](docs/history/2026-10-15-host-workflows.md)。
