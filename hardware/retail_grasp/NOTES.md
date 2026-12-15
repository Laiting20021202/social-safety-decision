# OpenArm 實機啟動筆記

## 停機排查與手部停止驗收

預口試與下週 demo 前，用同一套紀錄確認停機原因，並驗證當天示範路線的手部停止能穩定重現。實機動作前依當輪接線與 live URDF 做唯讀 CAN 預檢，確認承重支撐、工作區淨空及現場急停。排查與量測皆保留原始時間戳及部署版本。

### 關節停機與 J4

1. **先問熟悉這台機器人早期測試的同事。** 確認當時有沒有遇過角度到邊界停機，或 J4 指令更新、實測角度幾乎不動的情況，並找原始紀錄對照。
2. **保存停機前後的資料。** 用同一時間軸記下驅動器原始錯誤碼、各軸命令角度、實測角度、速度與實測電流，以及 MoveIt／控制器第一個拒絕或報錯。按當輪馬達型號和韌體解讀錯誤碼，檢查是關節限位、過電流保護，或其他先發事件。若只取得 `JointState.effort`，把電流欄標為缺測。把這次回報的 J4 命令、回授和軌跡接受／替換時點放在同一時間軸，等證據再判斷是否同一原因。[歷史追蹤與回授紀錄](../../research/field_reliability/README.md#證據與判斷)
3. **核對三層限位。** 逐關節比對 live URDF、MoveIt 實際載入的規劃限位、馬達韌體／驅動器限位與保護設定。先換算到同一關節座標與單位，確認零位和正方向。原因未釐清前，先在 MoveIt 測試配置縮小規劃範圍，避開接近極限的姿勢，並用只規劃預演檢查整段路徑。查明後把觸發條件、根因、證據、處置及重測結果補回實驗室文件。[MoveIt Humble 設定文件](https://moveit.picknik.ai/humble/doc/how_to_guides/moveit_configuration/moveit_configuration_tutorial.html#joint-limits)

### 手部停止量測

1. **同步錄影與事件。** 用 rosbag 錄相機影像、SAM3 結果及其對應影格、實際送出的停止或保持指令事件，以及當輪控制器發布的 `joint_states`。跨主機先確認時鐘可對齊。用影像標出手首次跨入本輪測試區的時間、SAM3 首次回報的時間、停令送出時間，以及所有運動關節達到停穩的時間。停穩以實測關節速度進入測前訂定的近零範圍並持續到指定時間窗判定。保留「進入到偵測」及「偵測到停令」兩段，合計為停令前的延遲，再量「停令到停穩」的停止延遲與「進入到停穩」的總時間。A–F 驗收另記同曝光 3D 手框、剩餘掃掠路線版本與停止原因。[rosbag2 Humble](https://raw.githubusercontent.com/ros2/rosbag2/humble/README.md#recording-data) · [JointState 訊息定義](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/JointState.msg)
2. **量停穩時的最近距離。** 用已校正的點雲與同步夾爪姿態，量手與夾爪表面最近距離。也可用桌面刻度尺搭配同步側拍，在可核對的量測平面估讀。記下量測方法，遮擋或時間無法對齊時標為缺測。
3. **逐條件驗收。** 先用模擬或可辨識的手部替代物走通低速量測。實機依本輪授權執行，由現場人員監看急停。測不同進入方向、至少兩種手臂速度，每個方向與速度組合至少 10 次。測前依現場條件確認允許的停機時間及最小間距。每次保留時間、距離、是否由系統成功停住、失敗原因及證據路徑。漏檢、逾時、接觸或需人工急停均記為失敗，證據缺失標為無法判定。每組彙整各段時間與距離的平均和最大值，另列最小距離、失敗與無法判定次數，供預口試及 demo 前複核。

| 回合 | 方向／臂速 | 進入→偵測（ms） | 偵測→停令（ms） | 停令→停穩（ms） | 進入→停穩（ms） | 停穩最近距離（mm）／方法 | 成功與否／原因 | rosbag／側拍 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |

## 從工作站啟動實物取放

NUC 開機、馬達電源開啟後，保留常駐的 `openarm-dev`。若容器已停止，可從工作站執行 `ssh tidybot_openarm docker start openarm-dev`。相機固定使用 ROS domain 4。取放可沿用已手動啟動的唯一原生 V10 實機控制器，從 `/proc` 讀其實際 domain（未設定視為 0）並釘住 PID／啟動時間／外掛；若閒置時由工作站新啟動驅動，仍使用 4。active RViz 維持 domain 188，接入既有控制器不要求重啟到 4。

已由操作者啟動原生控制器時，在工作站互動終端執行 `./hardware/retail_grasp/openarm-cod-test shelf-auto --start` 即授權本輪，直接以原控制器及現有回授取像／驗路，不再輸入 `READY`／`GREEN`。沒有控制器時在取像前退出。雙鏡偵手、Temporal、回授／碰撞檢查和 450 ms 時限仍生效；保留終端與連線，`RED`／Ctrl+C 停止續送，原控制器保留。此批被動取像與接入核對、完整準備驗路通過，尚未實測取放。[直接啟動驗證](../../results/shelf_restock/20261209-manual-start/README.md)

以下為舊 `--verify-led --hand-stop` 或一般 `run --verify-led` 的互動流程。

1. 將雙臂安置在自然垂下的支撐位。若前一輪中止在半途並仍出力，先由現場承接雙臂與袋子的重量，依實機交接流程卸力並托回。保持通道淨空、急停可及。
2. 將第一包放在登錄的收貨位置，收貨盤與架面對齊，雙手離開。於工作站專案目錄執行下方指令。選 `package` 時以實測開度、正向負載與持續時間確認夾住物品，搬運中持續檢查是否滑脫。選 `empty` 時爪間和取物位都要留空。
3. 核對現場後輸入 `READY`。看到 `awaiting_lamp` 且雙臂所有關節實際亮綠燈，再輸入 `GREEN`。保留這個終端與 Wi-Fi 連線直到 `cycle_complete`。

```bash
cd '/home/david/Desktop/laiting/碩論'
./hardware/retail_grasp/openarm-cod-test run --payload package --verify-led
```

## 更換實驗室 Wi-Fi 後的連線

2026-12-02 在新 Wi-Fi 實測工作站為 `192.168.0.227/24`、Thor 為 `192.168.0.186`、OpenArm NUC 為 `192.168.0.218`。取放、示教與 RViz 從工作站使用 `~/.ssh/config` 的 `tidybot_openarm`、`thor` 別名。若 DHCP 重新配發位址，更新對應的 `HostName`，保留各主機的 `HostKeyAlias` 及已核對的主機公鑰。

在工作站執行下列兩行可獨立驗證連線。Thor 會回報 `hrc`，NUC 會回報 `hrclab-NUC15CRSU9`。相機與既有 legacy RViz 使用 domain 4，active 取放命令使用原生控制器的實際 domain，active viewer 使用 188；既有示教與 Thor 預覽使用 domain 88。

```bash
ssh -T -x -o BatchMode=yes thor hostname
ssh -T -x -o BatchMode=yes tidybot_openarm hostname
```

## 工作站的 temporal MASt3R 點雲

在工作站的專案根目錄執行下列指令，即可準備兩台相機並開啟 RViz。取放也會開啟同一個視窗。

```bash
./hardware/retail_grasp/openarm-cod-test rviz
```

| 機位與 D415 序號 | NUC 原生 RGB-D 前綴（domain 4） | 工作站 RViz 彩色影像（domain 4） |
|---|---|---|
| 胸口 `319522065801` | `/camera/camera1` | `/cod_grasp/preview/chest/image_raw/compressed` |
| 固定左側 `241222061342` | `/camera/fixed_left` | `/cod_grasp/preview/left/image_raw/compressed` |

2026-12-03 胸口相機仍有新的彩色影格，切換深度時卡住。固定左側相機雖已接上 USB，當時沒有原生相機節點。現在程式在 NUC 的 `openarm-dev` 以機位和序號辨識來源，對彩色、對齊深度及內參各檢查至少兩個遞增且新鮮的拍攝時戳。已接上而閒置的相機會按序號啟動。資料停滯時，程式核實相機專用的 launch 和子程序後，正常關閉並重新啟動該機位。終端會分別列出兩個序號的就緒狀態。

兩台相機的 RViz 彩色預覽從 NUC 經 SSH 傳到工作站，沿用原 JPEG 與拍攝時戳，每台最多 5 fps。點雲另走胸口 RGB-D 的路徑。NUC 在 domain 88 轉送到 `/camera/d415`，工作站經 SSH 將胸口的彩色、對齊深度與內參送往 Thor。Temporal MASt3R 用胸口連續兩幀推論，固定左側供側視與示教。這次恢復後工作站已收到 `surface`、`fixtures` 與 `pouches` 三層點雲。

RViz 綠色 `MASt3R … surface … fixture … pouch` 表示有新點雲。即使包裝候選為 0，仍可看到環境。出現橘色 `awaiting Thor RGB-D` 時，先看胸口序號是否已回報資料連續更新。更換 Wi-Fi 後，依上節核對 `tidybot_openarm` 和 `thor` 的 SSH 連線，重跑上述 `rviz` 指令。若胸口 RGB-D 已就緒、Thor 可連線且確認推論程序卡住，可在工作站執行 `ssh thor 'docker restart openarm-teach-temporal'`，再重跑 `rviz` 確認點雲更新。

## 結束所有取放任務並確認紅燈

在工作站的另一個終端執行同一條指令，即使原本的取放終端已經關閉也可以使用。

```bash
cd '/home/david/Desktop/laiting/碩論'
./hardware/retail_grasp/openarm-cod-test stop-all
```

1. 程式會取消本工作站等候啟動或正在執行的取放，並到 NUC 核對目前由 `openarm-dev` 管理的 V10 實機雙臂驅動。已在實驗室以標準指令手動啟動的雙臂也能辨識，domain 由 manager 讀取（未設定為 0），並核對其 launch 使用相同值。
2. 看到支撐提示，先目視動作已停，從目前高度獨立承接雙臂及物品的全重，急停保持可及，再輸入 `SUPPORTED`。程式會正常關閉已辨識的 launch，列出兩路馬達的停用回報。
3. 看到 `can0 8/8` 與 `can1 8/8` 並目視左右關節都轉紅後，現場人員可托回自然垂下的支撐位，重新擺好第一包。若指令顯示目前沒有任務或控制器，請以現場燈號確認狀態。

2026-12-03 的 NUC 唯讀紀錄顯示，手動啟動的雙臂 launch 和控制器都在 domain 4，控制器載入了 `fe99c8d3458d` 診斷版的 `libopenarm_hardware.so`。舊版 `stop-all` 只辨識原廠安裝路徑，因此在顯示 `SUPPORTED` 前退出，當時應視雙臂為仍可能出力。現在卸力時會比對控制器實際載入的檔案與磁碟檔案的裝置編號和 inode，並核對這個診斷版的 SHA-256。這項核對用於辨識要關閉的驅動。

`stop-supported` 省略目錄時也會自動核對現況。指定紀錄目錄只適用於交接該紀錄自行啟動的單一驅動，不會改關另一個手動程序。`stop-all` 在完成上述身分核對後，仍須支撐交接並輸入 `SUPPORTED` 才送 SIGINT。

12 月 9 日唯讀核對曾在 domain 0 發現 PID 2550698、五個 active 控制器與遞增的 16 軸 JointState；12:44:26 的原生 launch 紀錄顯示操作者 Ctrl+C 後正常退出。其後成功取像使用閒置狀態的兩筆編碼器查詢，沒有完成手動驅動接管或實機運動驗收。接線將相機 context 固定在 4，`Native` 使用原控制 domain，影像 relay 為 `/joint_states` 另建唯讀 context，不建立控制橋。

## 2026-12-01 現場確認的啟動方式

實體 V10 雙臂使用 NUC 上常駐的 `openarm-dev`，ROS 2 Humble，**`ROS_DOMAIN_ID=4`**。右臂接 `can0`、左臂接 `can1`，兩路皆為 CAN-FD，仲裁 1 Mbit/s、資料 5 Mbit/s。

### 進入容器並檢查 CAN

在 NUC 的終端進入既有容器。

```bash
docker exec -it openarm-dev bash
```

以下保留 12 月 1 日選 domain 4 的啟動示例。現場使用已載入 ROS 環境的互動 shell，執行了 `export ROS_DOMAIN_ID=4`。新 shell 可用下列第一行同時載入實驗室 workspace 和設定 domain，第二行應印出 `4`。查這個示例的 ROS 控制器時使用 4；12 月 9 日後，取放接入程式會直接使用既有手動控制器的實際 domain，`source ... 4` 是新 shell 的可選設定。

```bash
source /root/openarm/environment.sh 4
echo "$ROS_DOMAIN_ID"
ip -details link show can0
ip -details link show can1
```

如果兩路都顯示 `UP`、`ERROR-ACTIVE`、`<FD>`、`bitrate 1000000` 與 `dbitrate 5000000`，可直接進行原生啟動。對已經 `UP` 的介面重設位元率，這台 NUC 會回報 `RTNETLINK answers: Device or resource busy`。

對處於 `DOWN` 的介面，執行對應的一行。

```bash
sudo ip link set can0 type can bitrate 1000000 dbitrate 5000000 fd on && sudo ip link set can0 up
sudo ip link set can1 type can bitrate 1000000 dbitrate 5000000 fd on && sudo ip link set can1 up
```

若介面已 `UP` 但處於 `ERROR-PASSIVE` 或位元率有誤，先確認雙臂有支撐、路線淨空、兩路閒置且無控制器占用，再把受影響的一路設為 `down`，重設該路位元率並設為 `up`。從工作站執行 `./hardware/retail_grasp/openarm-cod-test feedback` 可完成這個流程並列出兩臂各八顆馬達的回覆。健康且正在工作的介面應維持運行。

### 原生雙臂與 RViz

雙臂有支撐、回零及夾爪路徑淨空、人在急停旁，並確認沒有其他實機控制器後，在已設定 domain 4 的容器終端執行以下指令。

```bash
ros2 launch openarm_bringup openarm.bimanual.launch.py arm_type:=v10 use_fake_hardware:=false
```

這個原生 launch 會使能馬達、送出雙臂回零與夾爪命令，並開啟 RViz。用另一個已載入同一環境及控制器實際 domain（此例為 4）的終端執行 `ros2 control list_controllers` 與 `ros2 topic echo /joint_states --once`，可查看控制器與關節回授。手臂回到有支撐的位置後，才在啟動終端按 `Ctrl-C` 結束。要執行預定貨架取放循環，使用[取放測試入口](README.md#實機測試)，每次由一個控制器持有 CAN。

### 本次核對結果

- 約 17:58，兩路在 `UP` 時重設位元率都回報 `busy`。在閒置狀態依序停用、重設、啟用後，兩路均回到 `ERROR-ACTIVE`。對各 8 顆馬達查詢一次，兩路都是 `TX +8 / RX +8`，16 顆皆回報未使能。當下取放程式另量到右夾爪單指 46.30 mm，高於其啟動上限 46.00 mm。
- 17:59，現場操作員在 `openarm-dev` 設定 `ROS_DOMAIN_ID=4` 後執行上述原生 launch，目視關節亮綠燈。紀錄顯示左右硬體都完成 `activate`，左右軌跡控制器、左右夾爪控制器和 `joint_state_broadcaster` 共五個都啟用。開頭的兩個 `busy` 發生在 CAN 已設定完成時。
- 操作員按 `Ctrl-C` 後，兩個硬體元件都完成停用，`ros2_control_node` 正常退出。原生 RViz 在結束時另外回報 `exit code -11`。這次驗證了原生啟動、控制器上線與停止。貨架取放循環須另行驗收。

ROS domain 決定 ROS 節點彼此能否發現。SocketCAN 的馬達封包由 CAN 介面直接傳送，可分別用 ROS 控制器清單及各路編碼器回覆定位問題。[實驗室上游啟動說明](https://github.com/hrc-pme/openarm_dev/blob/5e5de2251f9817b1ea783296e65a52b2ced3dc99/README.md#4-啟動-openarm-實體手臂)

## 從工作站執行夾取測試

先進入本機專案。

```bash
cd "/home/david/Desktop/laiting/碩論"
```

**純軟體模擬夾取**用虛擬雙臂及包裝接觸模型，涵蓋夾起、搬到貨架、張爪與回到垂姿。此模式使用隔離的 ROS domain 189。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --payload package
```

**實體雙臂空夾**走同一條路線，右爪不放包裝。從支撐上的垂姿開始，由下列指令啟動工作站 RViz 及 NUC 的控制器。若另一個終端已手動啟動唯一原生控制器，取放入口會沿用它的實際 domain；`check` 可先查看現況。核對現場後輸入 `READY`，看到 `awaiting_lamp` 時再依關節燈號輸入 `GREEN` 或 `RED`。

```bash
./hardware/retail_grasp/openarm-cod-test run --payload empty --verify-led
```

## Wi-Fi 操作與斷線紀錄

若固定左側相機的原生彩色話題改名，可用 `OPENARM_LEFT_RGB_TOPIC` 指定 NUC 上的來源，例如 `/camera/fixed_left/color/image_raw`。工作站 RViz 訂閱上表中的 `/cod_grasp/preview/left/image_raw/compressed`。

操作心跳由工作站透過 SSH 傳往 NUC。超過 1.8 秒沒有新心跳或輸入連線關閉，取放程式會停止送出後續短軌跡。雙臂可能在中途出力保持。先核對實體姿態及原驅動，支撐承接兩臂全重後再進行卸力交接。下一輪從已確認的垂下起點開始。

本輪工作站目錄內的 `nuc-run.txt` 保存 NUC 紀錄位置，`events.log` 保存工作站收到的輸出。NUC 另外保存 `nuc-events.log`，執行結束後寫入 `host-exit`。工作站會重新嘗試讀取傳輸失敗的紀錄。網路稍後才恢復時，可在工作站執行下列指令，將引號內的路徑換成終端印出的本次目錄。

```bash
./hardware/retail_grasp/openarm-cod-test collect '/本次紀錄目錄'
```

`collect` 只讀取該輪的 NUC 檔案。SSH 中斷後若 NUC 的寫入程序也已結束，取回內容可能只有最後一部分證據。釐清中斷原因時，先看 `nuc-events.log` 裡的 `STOP`，再對照 `tracking.jsonl` 的階段、目標與實測位置。

## 起點等待關節回授

啟動時用獨立的 ROS 接收節點讀取最新關節資料。看到 `awaiting_startup_feedback` 或 `waiting_for_joint_stream` 時，雙臂留在支撐位。正常操作使用同一個 120 秒啟動期限，期間持續核對工作站心跳、控制器、兩路 CAN 與支撐位置。綠燈確認可在等待期間輸入。出發前必須有兩筆時間向前且各自未滿 0.25 秒的量測、與 16 顆馬達相符，雙臂也須停穩。真正斷訊或超過啟動期限會結束取放，終端保留原因。

12 月 9 日 07:54 在 NUC 的 host network 與 domain 4 唯讀確認，`can0` 與 `can1` 為 `ERROR-ACTIVE`、1／5 Mbit/s，兩秒內 TX／RX 增量皆為零，核心日誌無讀取權。常駐 `openarm-dev` 有雙鏡節點，未見 ROS 2 控制器服務或 `/joint_states` 發布者。這個待機狀態要等馬達收到查詢才有編碼器回覆。工作站已核對 NUC 原生驅動和 Humble JTC 2.53.1 的安裝。到場確認電源、獨立支撐、淨空及急停後，可先用下列現有入口查詢編碼器。依提示確認後預期取得 `can0 8/8` 與 `can1 8/8`。這個入口有閒置 CAN 修復能力，只有現場同意修復才依提示繼續。完整試跑使用現有 `shelf-auto` 入口，`READY` 後沿用唯一手動驅動，或在閒置時新啟動 domain 4 驅動，現場確認燈號並輸入 `GREEN` 後，程式出發前還會核對兩筆新鮮且向前的 ROS／CAN 回授。

```bash
./hardware/retail_grasp/openarm-cod-test feedback
./hardware/retail_grasp/openarm-cod-test shelf-auto --verify-led --hand-stop
```

搬運時若右臂有 0.030–0.066 rad 的落後，且同一軸有連續更新的回授與同向進度，下一個指令視窗與煞車尾段之後的第一個零速路點開始，後段改按原速度的 75% 執行。軌跡點、限位、100 Hz JTC、夾持及手部閘控沿用同一套檢查。持續的關節或 TCP 偏差由原有煞停尾段、逐軸修正及重新驗路處理。掉回授仍停止續送。終端記錄 `tracking_retimed` 或 `endpoint_trim`，`tracking.jsonl` 另保存同一則 ROS 訊息的關節角和速度。發布前仍以獨立 CAN 回覆核對。

工作站隔離對照用相同 V10 控制器 YAML，100 Hz JTC 2.50.2 和可重播的虛擬馬達。右 J2 途經 0.32、0.66、1.00 rad。第一個零速點之後，兩段峰值誤差從 0.0374 降到 0.0281 rad，兩組均到位。NUC 的套件為 2.53.1，實機迴路與新 Isaac 貨架全程仍待各自驗證。

### 支撐位的關節限位修正

12 月 3 日 12:49 和 12:50 兩輪都在 `natural_rest` 停止。右肘 J4 的模型下限是 0 rad，編碼器最低讀到 −0.002480 rad。12:56 和 12:58 的起點同時量到左 J3 為 1.57225147 rad（上限 1.570796 rad），右 J4 為 −0.002098 rad。四輪都是 `can0 8/8`、`can1 8/8`。舊版把實測角度直接當作返程目標，路線檢查因此在取物前拒絕了整輪。

使用 [active 路線](active/README.md) 時採專用的向內校正及入界檢查。下列 0.5° 起點條件適用於既有 taught／legacy 路線。新版保留編碼器原值。CAN 啟動檢查從已安裝的 V10 雙臂 xacro 讀取限位，原生控制器再用當前的機器人描述核對。雙臂有支撐且靜止、兩筆回授都新鮮時，14 個旋轉關節各可偏出限位最多 0.5°。超界關節的兩筆角度差須在 0.0025 rad 以內，程式才將它的自然垂姿命令設在模型限位。示教路點與夾爪另依原有範圍核對。

使用 `--verify-led` 時，看到雙臂綠燈並輸入 `GREEN` 後，若需修正會出現 `supported_rest_recovery`。軌跡控制器以 2 秒為目標時間移向邊界。最大的實測超界量連續 0.30 秒都在 0.0025 rad 以內，才會出現 `supported_rest_recovered` 並進入取物。5 秒內仍未收斂、手臂離開支撐姿態或回授異常，就停止這輪。四輪紀錄在 `taught` 和 `legacy` 的離線重播均通過起步與返程目標檢查，完整實機取放仍待驗收。

13:10 的實機回合在 `GREEN` 後完成左 J3 與右 J4 的起點修正，最大剩餘超界量為 0.002480 rad（0.142°）。紀錄接著顯示已到達 `taught_start`，並開始第一包的右臂接近動作。
