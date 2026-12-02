# OpenArm 實機啟動筆記

## 2026-12-01 現場確認的啟動方式

實體 V10 雙臂使用 NUC 上常駐的 `openarm-dev`，ROS 2 Humble，**`ROS_DOMAIN_ID=4`**。右臂接 `can0`、左臂接 `can1`，兩路皆為 CAN-FD，仲裁 1 Mbit/s、資料 5 Mbit/s。

### 進入容器並檢查 CAN

在 NUC 的終端進入既有容器。

```bash
docker exec -it openarm-dev bash
```

以下指令在容器內執行。現場使用已載入 ROS 環境的互動 shell，執行了 `export ROS_DOMAIN_ID=4`。新 shell 可用下列第一行同時載入實驗室 workspace 和設定 domain，第二行應印出 `4`。之後開啟的 ROS 終端及工作站 RViz 也使用 4。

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

這個原生 launch 會使能馬達、送出雙臂回零與夾爪命令，並開啟 RViz。用另一個已載入同一環境、domain 4 的終端執行 `ros2 control list_controllers` 與 `ros2 topic echo /joint_states --once`，可查看控制器與關節回授。手臂回到有支撐的位置後，才在啟動終端按 `Ctrl-C` 結束。要執行預定貨架取放循環，使用[取放測試入口](README.md#實機測試)，每次由一個控制器持有 CAN。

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

**實體雙臂空夾**走同一條路線，右爪不放包裝。從支撐上的垂姿開始，由下列指令啟動工作站 RViz 及 NUC 的控制器。若已在另一個終端手動啟動原生控制器，用 `check` 可先查看現況，兩次啟動須分開。核對現場後輸入 `READY`，看到 `awaiting_lamp` 時再依關節燈號輸入 `GREEN` 或 `RED`。

```bash
./hardware/retail_grasp/openarm-cod-test run --payload empty --verify-led
```

## Wi-Fi 操作與斷線紀錄

工作站 RViz 使用 D415 已發布的 JPEG 彩色影像。胸口預設為 `/camera/camera1/color/image_raw/compressed`，左側預設為 `/camera/fixed_left/color/image_raw/compressed`。換左側機位時，可用 `OPENARM_LEFT_RGB_TOPIC` 指定該相機的彩色話題。相機保留原有的資料擷取設定。

操作心跳由工作站透過 SSH 傳往 NUC。超過 1.8 秒沒有新心跳或輸入連線關閉，取放程式會停止送出後續短軌跡。雙臂可能在中途出力保持。先核對實體姿態及原驅動，支撐承接兩臂全重後再進行卸力交接。下一輪從已確認的垂下起點開始。

本輪工作站目錄內的 `nuc-run.txt` 保存 NUC 紀錄位置，`events.log` 保存工作站收到的輸出。NUC 另外保存 `nuc-events.log`，執行結束後寫入 `host-exit`。工作站會重新嘗試讀取傳輸失敗的紀錄。網路稍後才恢復時，可在工作站執行下列指令，將引號內的路徑換成終端印出的本次目錄。

```bash
./hardware/retail_grasp/openarm-cod-test collect '/本次紀錄目錄'
```

`collect` 只讀取該輪的 NUC 檔案。SSH 中斷後若 NUC 的寫入程序也已結束，取回內容可能只有最後一部分證據。釐清中斷原因時，先看 `nuc-events.log` 裡的 `STOP`，再對照 `tracking.jsonl` 的階段、目標與實測位置。
