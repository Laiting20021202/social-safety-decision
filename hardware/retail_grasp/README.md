# OpenArm 鱈魚香絲取放測試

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

## 實機測試

從工作站擇一執行。預設選專案容器及有包裝模式。`check` 是 NUC 現況讀取，`run` 會開 RViz 並在操作員終端等待 `READY`。使用 `--verify-led` 時，等 `awaiting_lamp` 後親眼核對雙臂並輸入 `GREEN` 或 `RED`。雙臂起點和終點須有穩定支撐、進出路線淨空，人在急停旁。

先開關節馬達電源並釋放急停。想單獨確認通訊時，執行 `./hardware/retail_grasp/openarm-cod-test feedback` 並依畫面輸入 `READY`。程式以 DaMiao 狀態查詢讀取兩臂各 8 顆馬達，列出缺少的回覆 ID，並在輸出結果後結束。驗收值為 `can0 8/8, can1 8/8`、16 顆都回報未使能，且起點在有支撐的垂下範圍內。

互動式 `feedback` 及 `run` 的 `READY` 含當回合授權。若 PCAN 介面已停止、處於通訊錯誤狀態或位元率有誤，啟動器會確認兩路都閒置且沒有控制器占用，再以專案的 CAN-FD 設定復原受影響的介面一次。`run` 會在啟動馬達控制器前驗證雙臂回授。若查詢後又進入 `ERROR-PASSIVE` 且接收數為零，請檢查馬達電源與 PCAN 到兩臂的接線。`openarm-dev` 可以常駐，實機控制器須由單一程序持有。`--site-ready` 只沿用原有的動作授權，介面需要復原時改用互動入口。

```bash
test_arm=hardware/retail_grasp/openarm-cod-test
"$test_arm" check
"$test_arm" run --backend project --payload package --verify-led
```

使用學弟容器時，最後一行改成 `"$test_arm" run --backend lab --payload package --verify-led`。實機全路徑空演練用 `--payload empty`。`--site-ready` 代表該次已完成上述現場交接。兩個後端共用同一套程式、路點與驗收。容器內只允許一個 CAN 控制者。

| 設定 | 專案後端 `project` | 學弟後端 `lab` |
| --- | --- | --- |
| NUC 容器 | `laiting-openarm-test`，從工作站已驗證的映像 ID 建立 | 既有的 `openarm-dev` 與其現場 workspace |
| 首次準備 | `run` 自動傳輸缺少的映像。單獨執行 `install-image` 只傳映像 | 讀取該容器內已安裝環境 |
| 啟動前核對 | 180 個鎖定原始檔、63 個已安裝設定與模型、可載入的硬體外掛、FIFO 排程優先權 50 | 相同 |
| 控制 | ROS 2 Humble domain 0、100 Hz、左右七軸 JTC、左右原生夾爪控制器；右臂 `can0`、左臂 `can1`、CAN-FD 1/5 Mbit/s | 相同 |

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
