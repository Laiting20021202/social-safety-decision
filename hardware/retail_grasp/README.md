# OpenArm 鱈魚香絲取放測試

目前工作站預設使用 `taught` 三包示教路線，右爪從白桌側夾鱈魚香絲的下半部，依序上架。空夾和拿包都使用現場 `openarm-dev` 的原生控制器與編碼器回授。現場空夾指令、工位對齊與逐包補料操作見[下半部深夾操作筆記](NOTES.md#白桌逐包補料與下半部深夾)。[示教模型與 Isaac 影片](../../research/three_bag_imitation/README.md)

`openarm-cod-test rviz` 顯示 Thor 的 `thin-chest` temporal MASt3R 點雲。Thor 使用胸口 RGB-D 與前一幀重建，預覽從 domain 88 轉入實機 domain 4。左側固定相機另供 RGB 觀察。工作站使用相機拍攝時間淘汰過期資料。[實機筆記](NOTES.md)
三包示教路線的夾持回授條件、指尖修正與名義軌跡時間見[實機操作筆記](NOTES.md#三包路線的閉爪速度與架面修正)。

## 雙機融合與貨架自動對位

`rviz-fused` 使用工作站 GPU，同步讀取胸口與固定左側 D415 各自的彩色、對齊深度及內參。RViz 的 **Paired D415 measured RGB-D** 是兩機直接回投的彩色測點。**Thin-pair fixture surface** 和 **Thin-pair pouch candidates** 來自雙機位 MASt3R 分割。沿用圖 D 的表面插值，以 6.25 mm 間距顯示 12.5 mm 模型體素的邊界。狀態列中的數量採原始體素計算。啟動時核對權重 SHA-256 前八碼 `96892a3b`。**Fitted SKU** 須兩機對同一印花的尺寸、位置、朝向相符才顯示，色彩取自包裝參考照片。**Measured encoder FK** 須有已核對的基座位置及當下關節量測。[雙機推論與商品配對](fused_model.py) · [RViz 圖層](fused.rviz)

六分圖左下的圖 D 由 `research/shelf_restock/video.py` 繪製，結合插值著色的分割體素邊界、套上產品照片的既有商品外形、編碼器推算的機器人與訪客量測。影片的 `thin=True` 版本省略完整商品外形。工作站 RViz 將原始彩色測點、依表面方向著色的模型候選、符合印花的商品和可核實的手臂分層顯示。換到另一份工作樹時，可用 `MAST3R_WEIGHTS` 指向本機已有的上游 metric backbone，`MAST3R_ROOT` 指向固定版本的原始碼。[工作站視覺模型設定](../../research/three_bag_imitation/MULTIMODAL.md#準備視覺模型)

`auto-visual` 適用於底座已停靠並固定、收貨位與貨架仍在示教範圍的工位。兩機各比對背板與架面紋理，並以未參與擬合的紋理區及實測架面深度檢核。程式將原生編碼器算出的右腕和手掌投影到深度畫面。若兩機同時看清完整右爪，可用另一視角和連續影格獨立核對。另一途徑使用抬起前後多個不同姿態，一組姿態擬合，另一組檢核。指尖深度保留作獨立檢查。抬起完成後，須確認基座到貨架的變換及爪中袋身，才進入搬運。資料不足時保持夾持並停在抬起點。若本輪量到相機或貨架移動，須重新停靠並另開一輪。[架面登錄](optical_docking.py) · [腕部與指尖檢核](tool_alignment.py) · [持袋後的對位](shelf_control.py)

實體示教 `20261201-201708-tubt5d21` 的隔離重播中，RViz 一幀收到胸口 7,106 點、固定左側 5,242 點，共 12,348 個彩色測點，設施和包裝候選圖層也各有輸出。四次示教各抽查 46 對影格，共 184 對，其中 62 對兩機均辨識到貨架。抽查中兩機同時配對到袋身印花的次數為 0，四次均未核實基座位置。另以 `rehearse --route auto-visual --payload package` 提供合成觀測，虛擬控制器完成三次架面張爪並回到起點。實體袋身與基座對位、三包取放及人手偵測的涵蓋範圍仍待現場驗證。[融合驗證數據](../../results/three_bag_imitation/fixed-left-fusion.json) · [重播與實機操作指令](NOTES.md#雙機融合預覽與自動對位)

## 實機視覺放置路線

`--route visual --payload package` 供逐包補料的實物取放。操作員按示教位置放好一包，右爪依原路夾住並搬到架前。工作站從胸口和固定左側 D415 的對齊深度與原包裝印花量得袋身寬、高與朝向。NUC 的 `openarm-dev` 在手臂停穩時，連同編碼器的指尖位置、夾指開度與馬達回授判斷持袋狀態。第一包對齊登錄架面與背板，後續袋子參照已站穩的前包。局部修正涵蓋落架、放開與退爪，平移最多 40 mm、轉角最多 12°。超出範圍時保持當下姿勢，等待可用觀測。[架面控制](shelf_control.py) · [雙機袋身觀測](pouch_camera.py)

鬆爪前須重新看見袋底，與登錄架面高差在 9 mm 內，袋身到本輪目標的中心誤差在 16 mm 內、轉角誤差在 7° 內。兩個機位的串流都要新鮮，每包至少要有三個可辨別且穩定的影格、跨越 0.25 秒。一個機位看清的袋子可提供量測，兩機都看到同一包時還要核對位置、角度與尺寸是否一致。[袋面回授條件](shelf_feedback.py)

退爪後重新檢查前包與新包的站姿。若仍有偏斜且看得到可接觸的袋角，先取兩機七點校正中的最大殘差，再與當下袋面擬合的均方根誤差作平方和開根號。合成誤差須在 3 mm 內才會考慮輕推。每包最多做一次向袋面內 3 mm 的限幅按壓，先用 FCL 核對接近、按壓與撤回的整條路徑，再以相機複查。袋面已正或路徑受阻時會省略按壓。3 mm 表示指尖預定行程，實際接觸力、袋形及放手後的穩定性均待實物驗收。[架前幾何檢查](carry_clearance.py)

畫面過期、人手或工位狀態異常、袋身身分不清或前包傾倒時，控制器保持。既有 `taught` 仍是預設路線。視覺路線使用袋身幾何與原生控制器的即時回授，模擬學得的 ACT／RBF 權重用於研究比較。

要在工作站檢查控制流程，可先執行隔離演練。它在 domain 189 使用虛擬關節、夾爪止擋和合成袋面觀測。現場可在兩臂靜止時，把一包單獨放穩在架上，以 `check-visual --shelf` 驗證袋底與持續站姿，再取回白桌。兩個實體機位仍待完成獨立外參與實物驗收。[雙機校正與視覺上架](NOTES.md#雙機校正與視覺上架)

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route visual --payload package
```

使用 `mock_components/GenericSystem`、合成袋面量測與原生軌跡控制器的隔離演練中，三包都確認張爪，最後回到起點。前兩包已擺正，程式省略按壓。第三包以手腕俯仰增加 10° 的姿勢進場，執行一次限幅輕推、退爪再取像。這份合成觀測將袋面固定，按壓前後偏航都是 8.176°。該回合驗證了控制與複查流程，真實軟袋受推後的角度變化仍待量測。

從舊實機示教抽查 12 組同步 RGB-D，胸口在 5/12 組辨識到原包裝印花，固定左側在 0/12 組辨識到。這項抽查評估錄影中的印花可見度，基座定位誤差與退爪後站姿仍須在現場分別用七點校正與單包 `check-visual --shelf` 驗證。

## 自適應候選的待機驗證

先固定貨架背板，量測胸口 D415（序號 `319522065801`）到 `openarm_body_link0` 的外參。用至少四個已知底座座標的點擬合，再用至少三個未參與擬合的點檢核。兩組標點都須涵蓋工位的兩個方向，所有點的最大誤差須在 15 mm 內。現有胸口勘測檔來自同一標靶，仍缺跨位置的獨立檢核。[現有外參與左側相機的量測誤差](../../research/three_bag_imitation/README.md#相機與實機邊界)

將量得的點對寫入 JSON。`serial` 填字串 `"319522065801"`，`parent` 填 `openarm_body_link0`，`frame` 填 `camera1_color_optical_frame`。`fit` 及 `holdout` 分別裝入擬合與檢核點，每一點都有以公尺表示的 `camera_m`、`base_m` 三維向量。在專案根目錄執行下列離線指令計算外參。

```bash
python3 hardware/retail_grasp/camera_registration.py /absolute/path/to/point-pairs.json /absolute/path/to/validated-d415.json
```

保持手臂靜止。工作站第一個終端以前景執行以下指令，讀取上一步產生的外參 JSON。程式在 ROS domain 4 讀取胸口與固定左側（序號 `241222061342`）的彩色、對齊深度及內參，發布 `/cod_grasp/observations`。

```bash
./hardware/retail_grasp/openarm-cod-test observe /absolute/path/to/validated-d415.json
```

在第二個工作站終端執行唯讀檢查。背板須落在原登錄平面，兩機位畫面須持續更新。報告淨空表示有一個觀測發布者，兩機位連續淨空至少 0.65 秒，且最新畫面的年齡在 0.5 秒內。

```bash
./hardware/retail_grasp/openarm-cod-test check-scene
```

實機啟動前，先在手臂靜止時分別驗證胸口及左側單獨看見手、手被遮住、相機資料中斷和背板移位時的結果，再確認雙視野看得到手已撤離、背板已歸位。另在白桌登錄位置核對實物的紅封口及指尖，抓取和抬離白桌時都要能看到同一袋的紅封口。封口暫時被遮住時，手臂保持靜止夾持，等多筆新深度一致再估計握點及滑移。候選仍需通過獨立模擬場景的回程防碰與上架驗收。待模擬與上述現場條件完成驗證並取得該回合授權後，候選入口是 `./hardware/retail_grasp/openarm-cod-test run --route adaptive --payload package --verify-led`。`--route taught` 仍供人工監督下重現原示教路線。

NUC 的 `openarm-dev` 會在執行 `adaptive` 或 `visual` 前檢查碰撞檢查套件。若提示缺少依賴，可在停機維護時於該容器執行 `python3 -m pip install --only-binary=:all: python-fcl==0.7.0.8 trimesh==4.10.0`。專案的新建測試映像已固定這兩個版本。[測試映像設定](image/Dockerfile)

## 舊收貨盤的一包路線

下列收貨盤座標與單包重播使用 `--route legacy`。

從支撐上的自然垂姿出發，雙臂進入 Isaac 初始姿勢，左手抬起觀察，右手從收貨盤夾起一包鱈魚香絲，搬到貨架、放開、撤手，再回原來的垂姿。每次執行一個循環。這是已知位置的預定路徑，使用關節與夾爪回授。現場要按同一個機器人 `world` 座標系擺放包裝和貨架。

胸口與固定左側 RealSense 同步錄影、用手帶右臂示範三包的操作與資料格式，見[手帶示教錄製](../hand_guided/README.md)。

## 工作站離線演練

```bash
bash hardware/right_curl/build.sh test
hardware/retail_grasp/openarm-cod-test rehearse --route legacy --payload package
hardware/retail_grasp/openarm-cod-test rehearse --route legacy --payload empty
```

建置輸出為 `laiting-openarm-test:humble`。已建好映像時直接執行後兩行即可。建置預設從固定的公開 Git 提交取得原始碼並重建現場差異。若手上已有完整的實驗室 workspace，也可用 `build-image --source /path/to/openarm_dev`，該目錄包含 `environment.sh` 和 `ros2_ws/src`。預設基底為 ROS Humble Jammy；`--base IMAGE` 可選另一個本機 Humble 基底。

`rehearse` 只在工作站啟動獨立容器，使用 Docker `--network none`、ROS loopback、domain 189、原生雙臂 JTC 和 `mock_components/GenericSystem`。包裝演練用止擋模擬右爪的受力，示教三包的單指止擋開度為 9 mm，舊收貨盤單包為 27 mm。空夾演練跑同一條貨架路徑，夾爪閉到底。若特別指定 `rehearse --backend lab`，工作站本機需要已有學弟的容器及其 workspace。接觸模型驗證控制流程；真實摩擦、包裝重量及落架穩定性需要現場確認。

## 實機測試

實機入口固定使用 NUC 上常駐、使用主機網路的 `openarm-dev`，驅動、取放節點及工作站 RViz 都使用 **ROS domain 4**。操作員已實機確認的手動啟動指令、CAN 設定及綠燈紀錄見[實機啟動筆記](NOTES.md)。

舊指令中的 `--backend project`、`--backend lab` 都會導向同一個容器。每回合會印出實際容器 ID 與映像 ID，並存入 `native_container.json`。工作站的 RViz 取用這個容器的雙臂模型，以即時編碼器回授顯示姿態。工作站的顯示容器只負責畫面。

```bash
test_arm=./hardware/retail_grasp/openarm-cod-test
"$test_arm" check
"$test_arm" feedback
"$test_arm" run --route legacy --payload empty --verify-led
```

`check` 在 NUC 被動讀取 CAN 和控制器狀態，並開啟 RViz。新上電、控制器閒置時，馬達可能尚無自發封包。`feedback` 可單獨測試通訊。先確認馬達已通電、急停釋放、雙臂垂下有支撐、路線淨空並有人在急停旁，再輸入 `READY`。程式會在 `openarm-dev` 內查詢兩臂各 8 顆馬達，記錄每路 TX/RX 增量、CAN 狀態與缺少的回覆 ID。成功時右臂 `can0 8/8`、左臂 `can1 8/8`，16 顆皆回報未使能，實測起點也在支撐位置的容許範圍。

`run` 本身會再檢查編碼器。預設為有包裝模式，取放實品請用 `--payload package`。依終端提示確認貨架、收貨盤位置後輸入 `READY`。使用 `--verify-led` 時，等 `awaiting_lamp`，目視雙臂的關節燈號後輸入 `GREEN` 或 `RED`。互動式 `feedback` 與 `run` 僅於兩路閒置且無控制者時，依當次授權復原受影響的 PCAN 介面一次。`--site-ready` 延用原有的動作授權，若需復原 CAN，請使用互動入口。

實機核對現場版本的 180 個來源檔、63 個已安裝設定與模型、硬體外掛及 FIFO 排程優先權 50。原生雙臂驅動為 ROS 2 Humble domain 4、100 Hz、兩組七軸軌跡控制器與兩組夾爪控制器，右臂 `can0`、左臂 `can1`，CAN-FD 仲裁 1 Mbit/s、資料 5 Mbit/s。啟動腳本只在該次私有暫存目錄套用從實測姿勢接手的修改。[實驗室的實機啟動說明](https://github.com/hrc-pme/openarm_dev/blob/5e5de2251f9817b1ea783296e65a52b2ced3dc99/README.md#4-啟動-openarm-實體手臂)

若 `feedback` 顯示兩路 `TX +8 RX +0` 並轉為 `ERROR-PASSIVE`，表示 NUC 記錄到送出查詢，沒有記錄到回覆。先核對馬達端供電及接線。若兩者皆已確認，可在馬達端接獨立的 CAN-FD 分析儀，以 listen-only 模式觀察同次查詢的 `0x7FF` 與對應的回覆 `0x11–0x18`，區分去程和回程中斷的位置。

模擬收貨盤面高度為 **0.130 m**，盤上包裝中心約為 **(0.245, −0.285, 0.214) m**，貨架槽位支撐面中心為 **(0.407, −0.035, 0.205) m**。右指尖中點在取物時約為 **(0.246, −0.279, 0.241) m**，夾持抬升至 z 約 **0.437 m**，放置時為 **(0.401, −0.032, 0.319) m**。包裝須以與模擬相符的方向直立，貨架須在上述位置承托包裝。專案舊實驗手冊記錄的實體桌面比底座高約 0.20 m。若沿用該高度，與模擬盤面相差約 7 cm，需先重新對位才適用這條路徑。此模式沒有相機定位。

## 先前未動、紅燈和舊 RViz 姿勢的原因

11 月 30 日早期記錄顯示舊 gateway 仍列出軌跡控制器，兩個硬體元件卻是 `unconfigured`，命令介面不可用，當時兩條 CAN 都沒有新增回覆。舊 gateway 的左臂使用 `left_calibration_controller`、ROS domain 88，另有相機與工作區核對。RViz 能顯示上次或規劃的姿勢；這項顯示無法證明馬達已使能。部分更早的嘗試也曾停在視覺 HOLD 或追蹤誤差門檻。這些是不同階段的紀錄，無法把所有失敗歸於同一個參數。

學弟的容器 `4e12ec358174` 使用 V10 原生硬體外掛、兩組軌跡控制器與現場重力補償。該 workspace 的 13 個相關檔案和公開提交有差異，涵蓋關節增益、URDF、控制器及驅動。兩次實機都取得左右各八顆馬達的回覆，現場確認綠燈。第一輪空夾、回垂姿與解除使能完成。第二輪夾爪已閉合再張開，回垂姿時兩條 CAN 同時回報 `ERROR-PASSIVE`、各新增一次錯誤狀態計數。該輪沒有最後解除使能的確認，紀錄也無法判定接線、供電或其他根因。[實驗室原生驅動固定版本](https://github.com/hrc-pme/openarm_dev/tree/3eaa3361d84866394ff5fa9865514aed80af4833)

現在，啟動器從鎖定的現場來源編譯單次 overlay，讓原生驅動在支撐位置直接以讀到的關節和指位接手。兩側各八個新鮮 CAN 回覆、正確的控制器與命令介面、實際 CAN-FD 位元率與錯誤計數都會再核對。只有已辨識且不承重的舊專案 gateway 能自動交接。若上次故障留下仍出力的控制者，啟動器會列出擁有者；需先現場支撐並完成交接。每個實機回合只能使能一次。RViz 只顯示當次 CAN 編碼器，回授過期會隱藏手臂並提示等待。

## 夾持及平順控制

先前空夾程式在閉爪後的下一步直接張開，原軌跡也只有進場和撤回。這次使用 Isaac Sim 4.5 成功回合 `cod_snack-persistent-moveit-sYnWm8m8` 的取物、抬升、搬運、落架和離架關節軌跡。該模擬回合量到包裝抬高約 19 cm，最後有貨架接觸。路點依關節名稱提取，來源 SHA-256 與樣本索引保存在 [shelf-route.json](shelf-route.json)。

- 單包 legacy 有包裝模式以單指速度上限 3.5 mm/s 閉爪，以開爪時實測軸扭矩為基線。只在單指開度 8–38 mm、出現閉合受阻與正向扭矩增加至少 0.12 Nm，並穩定 0.40 秒後開始搬運。指位命令最多向內預壓 2.5 mm。載入模式保持辨認到的命令，持續核對寬度及扭矩。這些數值是待真包裝驗收的起始值，軸扭矩不是夾持力感測器。
- 取物和放置都用實測關節與原生 URDF 做正向運動學。取物的平移／姿態容許值為 7 mm／3°。放置要在指尖平移誤差 4 mm、姿態誤差 2° 內停穩 1.20 秒。張爪時繼續監視姿態，確認已張開後才撤手。若夾空、接觸消失、閉迴路持續無法恢復姿態或 CAN 故障，當次循環停止並記錄所在階段。抬高時保留支撐命令。
- 雙臂共用一條五次曲線與絕對時鐘，路點間速度及加速度連續。單包 legacy 路線逐軸限制正常運動速度 **0.035 rad/s**、加速度 **0.014 rad/s²**、加速度變化率 **0.025 rad/s³**，包含終點的小幅修正。編碼器有反應時可分次平滑修正，修正量、無進展時間與總修正時間都有上限。原生重力補償維持 0.6，兩臂的重力前饋限幅各為 ±2 Nm。原生控制器每 0.10 秒取得 0.32 秒的軌跡，更新中斷時使用最長 0.36 秒的緩停尾段。故障煞停有獨立的減速曲線。[ROS 2 Humble 軌跡插值](https://control.ros.org/humble/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html)
- 早上第二輪有 49,284 筆雙臂控制器參考／量測紀錄。故障前最大參考速度為 0.045 rad/s，峰值加速度約 0.024 rad/s²，加速度變化率約 0.092 rad/s³。量到的最大參考位置誤差約 0.064 rad。新版的限制降低命令激振，機構、負載與 CAN 對實際振動的影響仍需用實機量測。以早上支撐姿勢估算，名義路徑約 15 分鐘，另加停穩、取物確認和啟動時間。

## 紀錄與驗收

工作站會印出該次 `~/.local/state/openarm-cod-grasp/` 目錄。`events.log` 記錄各階段到位、接觸開度／扭矩、放置時指尖位置和回程結果。`tracking.jsonl` 約以每側 25 Hz 記錄 JTC 參考位置、速度、加速度、編碼器回授、右夾爪狀態與階段。有包裝時，每包各核對一次 `package_contact`、`release_at_shelf` 及 `gripper_open_verified`，三包回合應看見三次架面張爪。最後核對 `cycle_complete`、`returned_to_rest=true` 及最終 CAN 預檢。自行啟動的驅動會留下左右各一筆 `motor_disable_acknowledged`，每筆列出該臂八顆馬達的回覆，沿用手動驅動則會記錄 `existing_driver_holding_at_rest` 和 `existing_driver_retained=true`。實品驗收需逐包確認退手後仍站穩、背板直立，並註記人工介入。

11 月 30 日晚間的驗證全在工作站進行。以既有成功的 Isaac 接觸紀錄重建路徑，在 3,367 個路徑姿勢檢查自碰及 36 個固定場景物件；已放置包裝的網格亦用於撤手及回程抽樣。在該模型中，離架時手臂與包裝最近約 6 mm，離架後跨回收貨盤最近約 26 mm。這是模擬場景的名義間隙，對位偏差會改變實機間隙。
