# 用胸口與固定左側 RealSense 示教三包鱈魚香絲

一輪依序用右臂取放三包。左臂停在支撐上，胸口與左側固定機位同時錄影。從第一包開始接近到第三包退手，兩路彩色、深度和手臂空間姿態持續記錄，包含兩包之間的移動。另以編碼器的原始訊息頻率記下關節動作。

## 現場準備

- 使用實驗室 **domain 88 的編碼器 gateway**。兩臂和夾爪保留編碼器供電，馬達均已退出驅動。右臂的重量全程由合適的機械支撐或現場人員承擔，左臂有穩固支撐。先在支撐上確認可用手緩慢帶動和停止，清出工作區，安排一人可及實體急停。手感有抗力、突然下沉或夾爪無法手動操作時，把重量交回支撐。
- 右爪同樣沒有動力或自動保持。使用現場確認可從**夾爪外側**操作的手動方式或治具維持夾持；先用空爪確認閉合、張開與編碼器反應。將包裝放穩後才鬆爪，手指避開兩爪之間。如果現場夾爪需要馬達才能夾持，這種全被動方式無法示範實際帶袋搬運。請勿硬扳傳動機構。
- 工作站需有 ROS 2 Humble 的 `rclpy`、`message_filters`、`sensor_msgs`、`controller_manager_msgs`，以及系統 Python 的 NumPy、SciPy、OpenCV。NUC 需可用專案 SSH 別名 `tidybot_openarm` 執行 Python 3；若在 CAN 主機直接操作，傳入 `--can-host local`。相機主機、工作站與 NUC 的系統時鐘需已同步。預設資料存到工作站的 `~/openarm-demos/`，可用 `--output` 選有足夠空間的位置。
- 程式接入已運行的編碼器和相機。若沒有回授，請依實驗室既有流程，在手臂支撐、CAN 所有權和現場授權確認後準備 encoder gateway。啟動自動取放、切換控制器或停掉正在承重的 gateway 都會改變手帶條件。[專案 gateway 操作說明](../right_curl/README.md)

## 在工作站開啟點雲與示教

```bash
cd '/home/david/Desktop/laiting/碩論'
hardware/hand_guided/teach rviz
hardware/hand_guided/teach check
hardware/hand_guided/teach record --preview
```

`teach rviz` 接上 NUC 的 D415 影像、Thor 的 GPU 推論與工作站的 `/teach/temporal.rviz`。它會沿用運行中的程序，在工作站收到來源時間戳相符的表面及兩種分類點雲後印出點數。工作站以 SSH 接收完整推論，再於示教 domain 88 發布到 `/openarm_demo/view/temporal/` 的三個顯示圖層。彩色點來自胸口對齊深度，藍色是模型推定的貨架與固定障礙，橘色是包裝候選。OpenArm 模型使用示教 gateway 的即時關節與 TF。

現場胸口 D415 序號為 `319522065801`，固定左側 D415 為 `241222061342`。兩台都要先提供 RGB、對齊深度與內參。NUC 的 `openarm-dev` 在 domain 4 發布 `/camera/camera1` 與 `/camera/fixed_left`。影像轉送程序保留來源時間與光學座標框，在示教 domain 88 發布為 `/camera/d415` 與 `/camera/fixed_left`。若各機位本來就直接在 domain 88 發布，錄製可用 `--chest-camera`、`--left-camera` 指定前綴；兩台都有原始影像話題時可選 `--transport raw`。

Thor 使用 `openarm-temporal-mast3r:thin-chest` 的 temporal MASt3R 權重，依該模型的固定胸口模式處理現在與前一幀 RGB，以及現在的深度。兩台相機都會錄進示範。由於左側固定機位尚無量測外參，點雲重建目前使用胸口，畫面與手臂的相對位置採用胸口既有的量測估計。視覺化輸出位於 `/openarm_demo/temporal/`，保留拍攝時間。分類格數會隨畫面變化。

工作站與 Thor 換回同一 Wi-Fi 後，單獨恢復取放視窗可執行 `./hardware/retail_grasp/openarm-cod-test rviz`。Thor 回覆可接收後，NUC 才會建立一個胸口 RGB-D 來源。SSH 連線中斷或工作站停止心跳約六秒，遠端轉送程序會結束。恢復後以 RViz 的綠色 `MASt3R … surface … fixture … pouch` 及持續更新的點雲確認。三個數字分別是表面點、固定物候選格和包裝候選格。

## 錄一輪

預設在 NUC 啟動獨立的唯讀採集程序，使用目前 `openarm-dev` 容器的映像。它在相機和 CAN 所在主機同步兩台 RGB-D、核對控制器、寫入原始示範。工作站負責顯示壓縮預覽及傳送操作按鍵。按鍵時間記在 NUC 收到按鍵時。啟動時會印出 `NUC 原始資料`。結束時，成功或中斷的回合都從 NUC 複製到該次工作站目錄，原始資料保留在 NUC 的 `~/.local/state/openarm-teach/sessions/`。看到「正在把回合複製」後即可按 Ctrl+C 回到終端錄下一輪，已開始的傳輸會在背景繼續。工作站的 `session.json` 會在完整影像複製完畢後寫入。如網路或磁碟問題使複製中斷，可依終端印出的回合名補傳，傳輸訊息保存在該回合的 `.copy.log`。

```bash
round=終端顯示的回合名
python3 hardware/hand_guided/site_capture.py copy tidybot_openarm \
  ".local/state/openarm-teach/sessions/$round" "$HOME/openarm-demos/$round" record
```

`check` 預設要求連續兩秒雙機與編碼器同步。`hardware/hand_guided/teach check --check-seconds 60` 可量測較長時間，`readiness.json` 會列出完整組數、最大影格間隔及七個時間戳的最大時間差。示教使用標準 UDP 傳送 ROS 影像。現場舊的 1,400 位元組 DDS 設定會讓訂閱端只能收到內參。

1. `check` 在真正的 CAN 主機執行唯讀預檢，在工作站列印報告目錄並寫入 `preview.jpg`。開啟這張並排預覽，分別核對 chest 與 left 的視角、右爪、三包和目標位置。若擺錯機位或同一視角出現兩次，先修正相機前綴與來源。
2. 在執行指令的終端輸入 `SUPPORTED` 並按 Enter，代表現場支撐與手動操作條件已確認。等終端和預覽顯示 **REC**，已存影格數開始增加，再帶動右臂。預覽的上排為兩台彩色影像，下排為各自對齊到彩色的深度。兩張深度圖共用 0.16 到 1.50 m 色尺，黑色表示無深度。十字標示影像中心，數字為附近 7 × 7 像素有效深度的中位數，單位為公尺。
3. 從第一包接近、夾取開始，連續把三包放好，兩包之間的回手也照常做。中途無須按鍵。第三包放穩、右手退出後，在原終端按 **一次 Enter**。看到「三包示範已完成」後等待資料複製到工作站。一輪等於一個完整三包示範，再執行同一條 `record --preview` 就會建立下一輪。
4. 本輪需要中止時，在終端輸入 `quit`，紀錄會保留為未完成。既有逐包標註流程仍可用 `record --preview --per-bag-marks`，每包依序標記開始接近、已夾住、已放開和已退手，`redo` 可重錄當包。

### 錄製時檢查的訊號

程式從 NUC 旁聽原有 gateway 發出的輪詢回覆，核對 `can0` / `can1` 各八個馬達的實際狀態碼為 0。監聽器只有接收呼叫；舊回覆、新的非零狀態或 SSH 斷線會終止採集。ROS 端核對真實 gateway 的硬體外掛、兩臂實測位置介面、唯一的關節狀態廣播器，以及控制器與命令介面的佔用狀態。啟動時會保存 `can-preflight.json`；ROS 端定期重查。程式只停止錄製，手臂的支撐與急停由現場負責。[ROS 2 Humble 控制器查詢](https://control.ros.org/humble/doc/ros2_control/ros2controlcli/doc/userdoc.html)

每一筆保留七個來源時間戳。單台相機 RGB、深度和內參的時間差限為 12 ms，跨兩台相機和編碼器限為 40 ms。錄製中攝影或關節回授過期、同步影格斷層超過 400 ms、校正改變或控制器取得命令權，都會保留未完成回合。整段模式使用操作員最後一次 Enter 確認放完三包，並核對整段右臂與夾爪確有活動。各包接觸和放開的精確時刻可再從同步 RGB-D、指尖軌跡和夾爪開度標註。

## 回看與後續訓練

每次使用獨立目錄。成功時自動產生 `review.jpg`，兩列為胸口與左側視角。整段模式的四欄為沿時間軸取樣的影格，欄名標示相對秒數。逐包模式的四欄為操作者的事件標記。用程式印出的實際目錄重建。加上 `--video` 會另外產生 `review.mp4`，按原始時間戳以 15 FPS 並排回放全程，疊上右指尖底座座標與單指開度。

```bash
hardware/hand_guided/teach review ~/openarm-demos/實際回合目錄 --video
```

| 資料 | 內容 |
| --- | --- |
| `frames.jsonl`、`chest/`、`left/` | 一條連續時間軸。每筆含胸口與左側各一張彩色 JPEG、16 位無損深度 PNG 的路徑，七個來源時間戳、包序、重錄編號、階段及當下關節與空間資料。深度單位為 mm，0 表示缺測。整段模式的所有影格均標為 `continuous`，包含兩包之間的移動。 |
| `joints.jsonl` | 現場確認支撐後，將每筆收到的原始 `/joint_states` 依名稱排列。依序為右 J1–J7、右單指、左 J1–J7、左單指。記錄位置、驅動器回報的速度與力矩。手臂單位為 rad、rad/s、Nm；夾爪為 m、m/s 及有對應介面時的 N。未提供的通道為 `null`。 |
| 每幀的 `links_in_base`、`right_tip_in_left_tip` | 用同一筆實測關節與現場 URDF 做正向運動學。各連桿及指尖相對機身底座 `openarm_body_link0` 的姿態，和右指尖中心相對左指尖中心的姿態，都依 `[x, y, z, qx, qy, qz, qw]` 排列，平移用 m。這些為編碼器推算值。 |
| 每幀的動作細節 | `velocity_from_positions` 為相鄰關節位置除以實際時間差所得的速度。右、左兩爪相對當包起點的位移在 `tip_displacement_from_start_m`，底座座標下的移動速度在 `tip_velocity_base_m_s`。兩者依右、左排序。 |
| `session.json`、`robot.urdf`、`camera.json` | 格式 v3 保留整段起迄幀與人工完成確認。逐包標註的 v2 保留四個操作標記與重錄記錄。兩種格式均寫入關節名稱及單位、當次使用的機型描述與 SHA-256、兩台相機各自的內參、畸變和光學座標框。兩台相機相對底座的外參標示為未知；從深度影像反推基座座標抓點時需使用各自的實測外參。 |

訓練讀取器 `training_pairs(Path(...))` 將雙視角、當前關節與手部空間姿態配對到下一幀右臂七軸、右單指與實際時間間隔。整段三包回合產生連續動作對，包含轉往下一包的移動。各包在 v3 的 `bag` 值為空，操作員確認的總數記錄在回合資料中。每輪使用獨立時間軸，讀取器只接受結束時通過回授檢查的完整回合。較早的 v2 資料仍依其已接受的逐包標記讀取。[訓練資料讀取器](dataset.py)

本輪可先檢查影像與關節動作的對齊。後續可改變初始擺位收集多輪，以整輪切分訓練與驗證。自主抓放需用未見過的擺法另外驗證。
