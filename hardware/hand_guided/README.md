# 用胸口與固定左側 RealSense 示教三包鱈魚香絲

一輪依序用右臂取放三包。左臂停在支撐上，胸口與左側固定機位同時錄影。從第一包開始接近到第三包退手，兩路彩色、深度和手臂空間姿態持續記錄，包含兩包之間的移動。另以編碼器的原始訊息頻率記下關節動作。

## 現場準備

- 使用實驗室 **domain 88 的編碼器 gateway**。兩臂和夾爪保留編碼器供電，馬達均已退出驅動。右臂的重量全程由合適的機械支撐或現場人員承擔，左臂有穩固支撐。先在支撐上確認可用手緩慢帶動和停止，清出工作區，安排一人可及實體急停。手感有抗力、突然下沉或夾爪無法手動操作時，把重量交回支撐。
- 右爪同樣沒有動力或自動保持。使用現場確認可從**夾爪外側**操作的手動方式或治具維持夾持；先用空爪確認閉合、張開與編碼器反應。將包裝放穩後才鬆爪，手指避開兩爪之間。如果現場夾爪需要馬達才能夾持，這種全被動方式無法示範實際帶袋搬運。請勿硬扳傳動機構。
- 工作站需有 ROS 2 Humble 的 `rclpy`、`message_filters`、`sensor_msgs`、`controller_manager_msgs`，以及系統 Python 的 NumPy、SciPy、OpenCV。NUC 需可用專案 SSH 別名 `tidybot_openarm` 執行 Python 3；若在 CAN 主機直接操作，傳入 `--can-host local`。相機主機、工作站與 NUC 的系統時鐘需已同步。預設資料存到工作站的 `~/openarm-demos/`，可用 `--output` 選有足夠空間的位置。
- 程式接入已運行的編碼器和相機。若沒有回授，請依實驗室既有流程，在手臂支撐、CAN 所有權和現場授權確認後準備 encoder gateway。啟動自動取放、切換控制器或停掉正在承重的 gateway 都會改變手帶條件。[專案 gateway 操作說明](../right_curl/README.md)

## 確認兩台相機

兩台相機都要提供彩色、對齊彩色的深度與彩色內參。專案胸口 D415 預設為 `/camera/d415`。左側固定機位預設為 `/camera/fixed_left`，可依現場話題改成例如 `/camera/d435`。兩個前綴、發布節點與光學座標框必須可區別。工作站與相機程序使用 domain 88。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=88 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=0
ros2 topic list | grep -E 'color/image_raw|aligned_depth_to_color/image_raw|color/camera_info|^/joint_states$|^/robot_description$'
```

若固定相機還沒有發佈，由插著該 USB 相機、已安裝 RealSense ROS 驅動的主機啟動相機。以下指令只啟動相機；將序號換成機身實際值，整輪保持同一機位。若相機已由其他節點使用，直接沿用其話題。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=88 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=0
read -rp '固定相機機身序號：' RS_SERIAL
ros2 launch realsense2_camera rs_launch.py camera_namespace:=camera camera_name:=fixed_left \
  serial_no:="_${RS_SERIAL}" enable_color:=true enable_depth:=true enable_sync:=true \
  align_depth.enable:=true rgb_camera.color_profile:=640x480x15 depth_module.depth_profile:=640x480x15
```

此配置使用 8 位彩色與 16 位對齊深度，在 RealSense ROS 影像中深度單位為毫米。[RealSense ROS 驅動](https://github.com/realsenseai/realsense-ros)

## 錄一輪

在專案根目錄執行。預設透過 ROS 影像傳輸的 `compressed` 與 `compressedDepth` 接收兩機位，以降低網路流量。若兩台相機都提供原始話題、其中一台缺壓縮發佈者，可對兩行加上 `--transport raw`。圖形工作站可用 `--preview` 看雙鏡即時畫面。

```bash
hardware/hand_guided/teach check  --chest-camera /camera/d415 --left-camera /camera/fixed_left
hardware/hand_guided/teach record --chest-camera /camera/d415 --left-camera /camera/fixed_left
```

1. `check` 在真正的 CAN 主機執行唯讀預檢，在工作站列印報告目錄並寫入 `preview.jpg`。開啟這張並排預覽，分別核對 chest 與 left 的視角、右爪、三包和目標位置。若擺錯機位或同一視角出現兩次，先修正相機前綴與來源。
2. `record` 重新檢查現況。操作員確認支撐與手動操作條件後在終端輸入 `SUPPORTED`。可請助手按 Enter，或使用設定成 Enter 的腳踏鍵，讓帶手臂的人雙手保持支撐。
3. 每包按 **四次 Enter**，每次聽助手確認終端已記下該標記再進入下一段。

   | 次序 | 按鍵時機 | 接下來的動作 |
   | --- | --- | --- |
   | 1 · start | 爪張開、手臂仍在包裝外 | 引導右爪接近包裝並閉合 |
   | 2 · grasp | 已實際夾住，尚未提起 | 維持夾持，托住右臂帶到目標位置 |
   | 3 · place | 包裝已由檯面或貨格承重，爪已張開 | 帶空爪離開，讓固定相機看到結果 |
   | 4 · done | 右爪已退出，已確認包裝留在指定位置 | 保留前面排好的包裝，開始下一包 |

   `redo` + Enter 可捨棄**當前這包**的嘗試並重錄；失敗嘗試會留存。若夾空、掉包或位置不對，請在按第四次 Enter 前輸入 `redo`。第三包退手確認後自動結束。中途 `quit` 或 Ctrl+C 會保留未完成資料。錄製結束或出現停止訊息時，繼續托住手臂並將重量交回支撐。

### 錄製時檢查的訊號

程式從 NUC 旁聽原有 gateway 發出的輪詢回覆，核對 `can0` / `can1` 各八個馬達的實際狀態碼為 0。監聽器只有接收呼叫；舊回覆、新的非零狀態或 SSH 斷線會終止採集。ROS 端核對真實 gateway 的硬體外掛、兩臂實測位置介面、唯一的關節狀態廣播器，以及控制器與命令介面的佔用狀態。啟動時會保存 `can-preflight.json`；ROS 端定期重查。程式只停止錄製，手臂的支撐與急停由現場負責。[ROS 2 Humble 控制器查詢](https://control.ros.org/humble/doc/ros2_control/ros2controlcli/doc/userdoc.html)

每一筆保留七個來源時間戳。每台機身的彩色、深度和內參最大時間差為 12 ms；兩台相機與關節訊息合計最大 40 ms。相機或關節回授過期、校正改變、錄製中影像斷層超過 400 ms、控制器取得命令權，均保留未完成回合。按鍵記在按下之後第一筆同步資料；抓放標記來自操作者。每包至少要量到 1 mm 的單指閉合和再張開，以及 0.01 rad 的右臂關節活動，避免將靜止資料收為示範。包裝確實留在目標位置由操作員在第四個標記確認。

## 回看與後續訓練

每次使用獨立目錄。成功時自動產生 `review.jpg`，每包有胸口、左側兩列，四欄顯示開始、夾住、放開與退手。用程式印出的實際目錄重建。加上 `--video` 會另外產生 `review.mp4`，按原始時間戳以 15 FPS 並排回放全程，疊上右指尖底座座標與單指開度。

```bash
hardware/hand_guided/teach review ~/openarm-demos/實際回合目錄 --video
```

| 資料 | 內容 |
| --- | --- |
| `frames.jsonl`、`chest/`、`left/` | 一條連續時間軸。每筆含胸口與左側各一張彩色 JPEG、16 位無損深度 PNG 的路徑，七個來源時間戳、包序、重錄編號、階段及當下關節與空間資料。深度單位為 mm，0 表示缺測。兩包之間標為 `between_bags`。 |
| `joints.jsonl` | 現場確認支撐後，將每筆收到的原始 `/joint_states` 依名稱排列。依序為右 J1–J7、右單指、左 J1–J7、左單指。記錄位置、驅動器回報的速度與力矩。手臂單位為 rad、rad/s、Nm；夾爪為 m、m/s 及有對應介面時的 N。未提供的通道為 `null`。 |
| 每幀的 `links_in_base`、`right_tip_in_left_tip` | 用同一筆實測關節與現場 URDF 做正向運動學。各連桿及指尖相對機身底座 `openarm_body_link0` 的姿態，和右指尖中心相對左指尖中心的姿態，都依 `[x, y, z, qx, qy, qz, qw]` 排列，平移用 m。這些為編碼器推算值。 |
| 每幀的動作細節 | `velocity_from_positions` 為相鄰關節位置除以實際時間差所得的速度。右、左兩爪相對當包起點的位移在 `tip_displacement_from_start_m`，底座座標下的移動速度在 `tip_velocity_base_m_s`。兩者依右、左排序。 |
| `session.json`、`robot.urdf`、`camera.json` | 保留每包起迄幀、四個操作標記、成功或重錄、關節名稱及單位、當次使用的機型描述與 SHA-256、兩台相機各自的內參、畸變和光學座標框。兩台相機相對底座的外參標示為未知；從深度影像反推基座座標抓點時需使用各自的實測外參。 |

[dataset.py](dataset.py) 的 `training_pairs(Path(...))` 讀出同一包內的雙視角、目前關節狀態、空間姿態，以及下一幀右臂七軸與右單指的實測位置、時間間隔。只有整輪三包完成且結尾回授仍有效才可讀為訓練資料。重錄、轉場及未完成回合不會產生跨界的動作標籤。人手、夾爪和包裝接觸的實際結果可用雙鏡回看；關節力矩回授無法直接量到包裝夾持力。

本輪可先檢查影像與關節動作的對齊。後續可改變初始擺位收集多輪，以整輪切分訓練與驗證。自主抓放需用未見過的擺法另外驗證。
