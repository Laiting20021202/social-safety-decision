# OpenArm 實機啟動筆記

## 從工作站啟動實物取放

NUC 開機、馬達電源開啟後，保留常駐的 `openarm-dev`。若容器已停止，可從工作站執行 `ssh tidybot_openarm docker start openarm-dev`。這套操作由工作站啟動 RViz、在 NUC 使用 ROS domain 4，並在閒置時啟動一組原生驅動。

1. 將雙臂安置在自然垂下的支撐位。若前一輪中止在半途並仍出力，先由現場承接雙臂與袋子的重量，依實機交接流程卸力並托回。保持通道淨空、急停可及。
2. 將第一包放在登錄的收貨位置，收貨盤與架面對齊，雙手離開。於工作站專案目錄執行下方指令。選 `package` 時以實測開度、正向負載與持續時間確認夾住物品，搬運中持續檢查是否滑脫。選 `empty` 時爪間和取物位都要留空。
3. 核對現場後輸入 `READY`。看到 `awaiting_lamp` 且雙臂所有關節實際亮綠燈，再輸入 `GREEN`。保留這個終端與 Wi-Fi 連線直到 `cycle_complete`。

```bash
cd '/home/david/Desktop/laiting/碩論'
./hardware/retail_grasp/openarm-cod-test run --payload package --verify-led
```

三包示教路線是這個工作站的預設，也可以明確加上 `--route taught`。白桌每次只放一包，長邊著桌、紅封口朝底座正 Y、袋面靠邊。前一包站穩、右爪退出且出現 `awaiting_refill` 時，放下一包，手離開後依序輸入 `NEXT2`、`NEXT3`。

軟袋搬運會同時讀取右爪編碼器及馬達軸扭矩。當袋身受壓、夾持負載持續下降，控制器會在已有接觸的前提下小幅補夾。16:50 那輪停在第一包搬運階段，尚未進到架面張爪。新模型會從爪距變化扣除已經下達的補夾行程。手臂中途短暫落後時，也會看關節是否仍向目標移動。實際失去夾持時，請依終端的停留提示目視處理。[模擬比較與三包影片](../../research/three_bag_imitation/README.md#以實機紀錄校正軟袋夾持)

## 雙機融合預覽與自動對位

在工作站的圖形終端、專案根目錄執行。先把底座停靠在示教工位並固定，兩台相機都要看到木紋背板與泡棉架面。下列指令啟用胸口 `319522065801` 和固定左側 `241222061342` 的 RGB-D，僅啟動觀測與 RViz。畫面中的 `RGB-D` 是兩機實測點數，`pouch` 是包裝候選點數，`SKU-fits` 是兩機對上同一件商品的數量。看到候選且 `SKU-fits=0` 時，先檢查兩機是否看得到同一包裝的印花。獨立預覽可在沒有關節回授時看貨架點雲。`FK=pending` 表示還缺取放節點的即時編碼器、可核對的腕部與指尖深度，或兩者皆缺。[各圖層代表的量測](README.md#雙機融合與貨架自動對位)

```bash
./hardware/retail_grasp/openarm-cod-test rviz-fused
```

要在手臂靜止或實機關機時核對以前的錄影，可改用下方指令。它只讀本機示教目錄，在本機 ROS domain 187 顯示 `RECORDED`。即時預覽使用 domain 4。獨立預覽看完後，在該預覽終端按 `Ctrl+C` 釋放工作站 GPU。實物取放指令會開啟只顯示當輪融合結果的 RViz。

```bash
./hardware/retail_grasp/openarm-cod-test rviz-fused --replay "$HOME/openarm-demos/20261201-201708-tubt5d21"
```

**實物測試**使用下列一條指令。它會為這一輪啟動工作站雙機融合、RViz 和 NUC `openarm-dev` 取放流程，免手量七點。先依上節確認支撐、通道與急停，放好第一包，手離開後輸入 `READY`，雙臂燈實際轉綠後依提示輸入 `GREEN`。固定底座和架面直到該輪結束。每次只補一包，等到 `awaiting_refill` 再補料並依序確認 `NEXT2`、`NEXT3`。

```bash
./hardware/retail_grasp/openarm-cod-test run --route auto-visual --payload package --verify-led
```

雙機實測貨架穩定後，手臂依示教路線夾住並抬起。系統以同步編碼器、腕部及獨立的指尖深度核對底座，並確認現有袋身。缺少證據時保持在抬起點，作業終端與每輪的 `fused.log` 可用來區分缺少貨架、基座或袋面資料。人手偵測仍有遮擋及漏檢的可能，操作員須保持通道淨空及可及急停。若要中止或調整工位，先由現場承接當下雙臂及袋子的重量，再依卸力流程操作。[結束任務並確認紅燈](#結束所有取放任務並確認紅燈)

## 雙機校正與視覺上架

指定 `--route visual` 時，在**工作站的專案根目錄**執行以下校正與觀測指令。先固定背板、收料位及兩個相機機位，確認胸口 `319522065801` 和固定左側 `241222061342` 的彩色、對齊深度與內參都在 ROS domain 4 更新。可用現有的 `./hardware/retail_grasp/openarm-cod-test rviz` 準備相機。校正與待機檢查期間讓手臂保持靜止。[雙機來源與 RViz](#工作站的-temporal-mast3r-點雲)

**首次校正或移動相機後**，用同一個白盒上原有的 AprilTag 25h9、ID 0。選七個兩台相機都能清楚看見的不同位置，前四個擬合，後三個獨立檢核，每組都要橫跨工位的兩個方向。七個位置都須由現場人員獨立量得標記**中心**相對 `openarm_body_link0` 的 `X Y Z`。每次放穩、手離開後，依提示輸入該點的實測值，單位是**毫米**。程式從兩台相機各取三個穩定畫面，將各自量到的點與人工測值配對。包裝直接使用原有印花。[白盒取點](survey_camera.py) · [外參擬合與獨立檢核](camera_registration.py)

```bash
./hardware/retail_grasp/openarm-cod-test calibrate-camera both
```

核對每台相機列出的七點最大誤差均在 15 mm 內。校正結果存入本機 `${XDG_CONFIG_HOME:-$HOME/.config}/openarm/retail/` 的 `chest.json` 與 `left.json`。固定機位與底座的相對位置維持原樣時，下次可從 `observe-visual` 開始。只移動一台時可指定 `calibrate-camera chest` 或 `calibrate-camera left` 重新量測該機。覆寫前會提示輸入 `REPLACE`。目前現場兩機位的獨立實測外參仍待建立。

**第一個終端**啟動觀測，保持前景執行。袋身觀測器會讀回兩份校正檔的實測點列，重新擬合外參並核對指紋。此終端同時發布人手與背板的 `/cod_grasp/observations`，以及袋面與袋底的 `/cod_grasp/pouch_poses`。

```bash
./hardware/retail_grasp/openarm-cod-test observe-visual
```

**第二個終端**執行唯讀檢查。兩個 topic 各須有一個發布者，胸口外參指紋相符、資料持續更新且工位淨空。輸出的胸口與左側數字是當幀印花候選數。若袋子已放好但兩處持續為零，先看原印花是否入鏡、袋面是否有對齊深度。通道就緒後，各袋的身分、袋底與架上站姿仍須在動作各階段用新影格確認。

```bash
./hardware/retail_grasp/openarm-cod-test check-visual
```

**靜止架面測試**用一包實物核對放手前要用的量測。讓手臂繼續靜止，將這一包單獨放在背板前的登錄架面，按上架姿勢靠穩、印花可見，手離開後在第二個終端執行下列指令。驗證架面區的印花、實測袋底與多幀站姿後，終端會列出袋底高度、架面高度與袋身傾角。檢查結束後可手動取回這包，再放到白桌補料位準備第一包。

```bash
./hardware/retail_grasp/openarm-cod-test check-visual --shelf
```

**實物取放**須先依上節確認支撐、通道與急停。第一包以長邊著桌、紅封口朝底座正 Y、袋面靠邊，印花留在相機可見處。觀測終端保持開啟，在第二個終端執行下方指令。按提示輸入 `READY`，目視雙臂綠燈後輸入 `GREEN`。每次只補一包，到 `awaiting_refill`、前包已在架上且右爪退出後才補下一包，手離開後依提示輸入 `NEXT2` 或 `NEXT3`。原示教入口是 `--route taught`。[視覺修正與按壓條件](README.md#實機視覺放置路線)

```bash
./hardware/retail_grasp/openarm-cod-test run --route visual --payload package --verify-led
```

在本次紀錄中查 `optical_seat_target` 可看每包的平移、轉角及實測袋身尺寸。`optical_release_verified` 是放手前的袋底、中心及角度量測，`gripper_open_verified` 是編碼器確認張爪，`optical_row_standing` 是相機重新看到架上袋子的站姿。`visual_facing_press` 記錄進入限幅按壓，`visual_facing_result` 可比較按壓前與退爪後的袋面偏航，`visual_facing_skipped` 會列出省略原因。結束時核對 `cycle_complete` 的三次鬆爪、回位，並目視袋子仍在架上。

## 三包路線的閉爪、速度與架面修正

12 月 2 日中午，操作員觀察到第一包留在白桌。程式在單指開度 21.13 mm、軸扭矩 0.173 Nm 時提前結束閉爪。現在取物以單指 0.20 mm 為閉合目標。從張開處至少合入 3 mm、實測軸扭矩達 0.50 Nm、相對張開基線也增加 0.50 Nm，並持續受阻 0.40 秒後才能搬運。速度上限 3.5 mm/s，指令最多超前實測 5.6 mm，軸扭矩達 0.75 Nm 便暫停進一步閉合。空手合到底會停在白桌。到架面放開前持續檢查持物開度與負載。

示教路線的接近、抬升、搬運、退出及返程關節速度上限由 0.1225 提到 0.18375 rad/s。架面下放上限為 0.070 rad/s，閉爪上限為每指 3.5 mm/s。加速與減速採平滑曲線。用 16:50 的起姿和相同路點計算，第一包接近從 53.1 秒縮到 37.8 秒，搬運從 37.9 秒縮到 27.7 秒。三包名義軌跡合計由 15.2 分鐘縮至 12.4 分鐘。補料、驗夾、停穩與實際追蹤修正時間另計。

關節短暫落後時，控制器完成已發出的煞停段，用編碼器確認位置並補償，再從下一個未執行的路點續行。第一次恢復使用該段原速上限的 75%，若再落後會逐次降速。偶發的軌跡更新延遲也沿用這個流程。正常放置依序出現 `seat_on_shelf` 到位、`release_at_shelf`、`gripper_open_verified`、`withdraw_from_shelf`。張爪前要求指尖在登錄架面目標 4 mm 和 2° 以內。張爪後以夾指編碼器確認實際開度，再退手。現場仍須目視軟袋是否站穩。

本輪最後的關節誤差 0.0171 rad 在關節容許值內。依實機 URDF 回算，指尖到目標仍差 7.11 mm，其中側向差 6.76 mm。新版對準取物或架面時會用實測指尖位置及方向做小幅逆運動學修正。放開仍要求架面誤差在 4 mm、2° 以內。若受阻，終端會列出剩餘的指尖距離和角度。

## 更換實驗室 Wi-Fi 後的連線

2026-12-02 在新 Wi-Fi 實測工作站為 `192.168.0.227/24`、Thor 為 `192.168.0.186`、OpenArm NUC 為 `192.168.0.218`。取放、示教與 RViz 從工作站使用 `~/.ssh/config` 的 `tidybot_openarm`、`thor` 別名。若 DHCP 重新配發位址，更新對應的 `HostName`，保留各主機的 `HostKeyAlias` 及已核對的主機公鑰。

在工作站執行下列兩行可獨立驗證連線。Thor 會回報 `hrc`，NUC 會回報 `hrclab-NUC15CRSU9`。取放與工作站 RViz 使用 ROS domain 4，示教與 Thor 的 temporal MASt3R 使用 domain 88。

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

1. 程式會取消本工作站等候啟動或正在執行的取放，並到 NUC 核對目前由 `openarm-dev` 管理的 V10 實機雙臂驅動。已在實驗室以標準指令手動啟動的雙臂也能辨識。
2. 看到支撐提示，先目視動作已停，從目前高度獨立承接雙臂及物品的全重，急停保持可及，再輸入 `SUPPORTED`。程式會正常關閉已辨識的 launch，列出兩路馬達的停用回報。
3. 看到 `can0 8/8` 與 `can1 8/8` 並目視左右關節都轉紅後，現場人員可托回自然垂下的支撐位，重新擺好第一包。若指令顯示目前沒有任務或控制器，請以現場燈號確認狀態。

2026-12-03 的 NUC 唯讀紀錄顯示，手動啟動的雙臂 launch 和控制器都在 domain 4，控制器載入了 `fe99c8d3458d` 診斷版的 `libopenarm_hardware.so`。舊版 `stop-all` 只辨識原廠安裝路徑，因此在顯示 `SUPPORTED` 前退出，當時應視雙臂為仍可能出力。現在卸力時會比對控制器實際載入的檔案與磁碟檔案的裝置編號和 inode，並核對這個診斷版的 SHA-256。這項核對用於辨識要關閉的驅動。

`stop-supported` 省略目錄時也會自動核對現況。指定紀錄目錄只適用於交接該紀錄所啟動的單一驅動。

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

## 白桌逐包補料與下半部深夾

工作站的 `openarm-cod-test run` 預設執行 `taught` 路線。它從通過接觸檢查的三包 Isaac 錄影匯出右臂參考，實機在 NUC 的 `openarm-dev`、ROS domain 4 執行。工作站可直接沿用已手動啟動的原生驅動，空夾與拿包都先核對該程序身分、16 個編碼器及控制權。正常回到支撐位置後，由既有驅動保持姿勢。

在地面與貨架位置固定的前提下，先在相同位置放一包。把袋子的長邊靠在白桌，紅色封口朝底座正 Y，印刷面保持接近垂直，袋身有靠邊。程式會列出袋中心、架面及背板的底座座標。上一版的目標距直立袋底 145 mm、距最近長側邊 27 mm。本版分別為 58 mm 與 41 mm。為了讓右爪能在這個角度取放，白桌補料點相對上一版模擬沿底座正 Y 移了 87 mm。第一包錄影的袋中心是 (0.055, −0.216, 0.100) m，架面 z=0.127 m、背板 x=0.368 m。RViz 顯示泡棉、半透明袋形與綠色抓點。兩指夾在填充區，提起前需量到持續的夾爪受力與位移。實機使用固定工位參考和即時編碼器，桌面、擱板或進料方向變動時須重新對位。

從工作站啟動離線演練可執行第一段。它使用隔離的本機 Docker 與虛擬硬體。

```bash
cd '/home/david/Desktop/laiting/碩論'
./hardware/retail_grasp/openarm-cod-test rehearse --route taught --payload package
```

實體手臂有支撐、路徑淨空、操作員在急停旁時，可以在工作站執行下列空夾。依終端提示輸入 `READY`，親眼確認雙臂關節都亮綠燈後輸入 `GREEN`。

```bash
./hardware/retail_grasp/openarm-cod-test run --route taught --payload empty --verify-led
```

確認空夾的指尖位置、下探深度和上架位置後，有實物時執行下列指令。第 1、2 包在登錄的架面位置鬆爪，右爪移出補料區並停穩後，程式分別等待補料。請目視確認前一包已站穩。前一包倒下時可輸入 `RED` 保持。放好下一包且手離開後，按當次提示輸入 `NEXT2` 或 `NEXT3`。三包完成後回到啟動時量到的支撐姿勢。新版示教路線的名義時間與實機回授條件見本頁上方。舊收貨盤的一包路線可明確指定 `--route legacy`。

```bash
./hardware/retail_grasp/openarm-cod-test run --route taught --payload package --verify-led
```

兩次舊紀錄都在 `fold_and_raise` 結束時剩下 0.0531 rad 的左肘誤差。舊版只補償一次，14 秒到期就中斷。新版在移動期間發現手臂落後，會讓目前已送出的短軌跡平滑減速，以即時編碼器修正，再從尚未走過的路點接續。到站後依各軸實際反應分次補償，每次最多 0.020 rad，累積補償與命令相對實測的修正幅度均限制在 0.105 rad 內。暫時落後幅度超出可往前送的範圍時，控制器持住已緩停的參考，等編碼器跟上再續行。某軸沒有量到同方向的位移時，停止增加該軸補償。維持原速度、加速度與躍度上限，夾取和鬆爪仍須達到實測工具位置。編碼器中斷、驅動故障、掉包或持續卡住時，紀錄指出停止階段。用兩次實測末端偏差初始化有負載偏移的虛擬關節，以實機的軌跡限速在虛擬時鐘上重播，兩次各補償兩輪、約 9.4 秒，最大偏差分別降到 0.0153 與 0.0157 rad。實體機構的反應須在現場確認。

工作站以 12 組未參與調整的不同軟袋場景驗證。33 個實際供入的袋子皆從下半部夾起。10 組走完三次取放，6 組符合三包站穩且排齊的全部條件。兩組因前包未穩而提前結束。這是固定工位的受監督測試版本，實機驗證仍待現場執行。[模擬影片與逐回合結果](../../research/three_bag_imitation/README.md)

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

## 右爪搬運軟袋時的夾持力

15:46 那輪第一包離桌時已夾住。單指目標固定在 4.22 mm，軸扭矩從 0.510 Nm 降到 0.271 Nm，暫停之後降到約 0.100 Nm。操作員確認袋子在半空掉落。這些數值來自加裝爪尖軟墊前的回合。

示教路線從每包已持續確認的抓取量測取得保力目標，最高 0.60 Nm。取物、抬起與搬運時，若仍有夾持證據且扭矩比目標低 0.045 Nm 達 0.16 秒，右爪每指最多以 0.8 mm/s 補回。到架面時維持最後爪寬。自動補償和現場確認後的重新驗夾合計每指最多 4.5 mm，沿用 5.6 mm 的指令超前上限與 0.75 Nm 的軸扭矩上限。若夾持證據消失、負載未回升或扭矩過高，先停在原處。加墊後的第一包仍由操作者從外側確認是否隨爪離桌、搬運途中是否滑移。軟墊互壓也能產生扭矩。

16:45 第一包的操作員目視確認袋子仍夾在兩指中。程式補夾 2.5 秒後量到 0.476 Nm，該包起始為 0.501 Nm。現在會先停止收爪，在原本允許的扭矩帶內、指寬穩定且維持至少 3.5 mm 受力變形時，用 0.40 秒的新回授驗證。額外觀察最多 0.65 秒。偵測滑移時會扣掉控制器已送出的補夾行程。16:50 搬運中實測縮小 3.01 mm，扣掉已命令的 2.85 mm 後只差 0.17 mm。

若終端要求 `RESUME-xxxx`，緩衝煞停完成後才會顯示確認碼。若短暫速度波動、手臂仍在該停穩位置，程式繼續保持、取消舊碼，重新停穩後才出新碼。目視袋子仍在、雙手已離開路徑，才輸入當前確認碼。真正的位置偏移、過載或回授失效仍會中止。已收到 `STOP` 的舊回合已結束。

## 搬運中包裝在爪內移位

三包示教路線會監看右爪開度、指令與實測的差值，以及軸扭矩。接觸訊號持續不足時，終端會顯示 `package_contact_hold`。控制器走完已收到的短煞停段並保持爪寬。等終端顯示「手臂已停穩」，從外側目視確認包裝仍在兩指之間、人手已離開路徑後，在原終端輸入當次顯示的 `RESUME-XXXX`。袋子已掉落或位置看不清時輸入 `RED`。

確認後右爪在原處低速重新驗夾，單指比第一次夾取目標最多再收 4.5 mm。持續量到有效夾持後印出 `package_contact_restored`，從同一包的停留處續行。60 秒內未完成現場確認、7 秒內未恢復夾持、回授中斷或驅動故障，程式會結束取放並留下原因。
### 支撐位的關節限位修正

12 月 3 日 12:49 和 12:50 兩輪都在 `natural_rest` 停止。右肘 J4 的模型下限是 0 rad，編碼器最低讀到 −0.002480 rad。12:56 和 12:58 的起點同時量到左 J3 為 1.57225147 rad（上限 1.570796 rad），右 J4 為 −0.002098 rad。四輪都是 `can0 8/8`、`can1 8/8`。舊版把實測角度直接當作返程目標，路線檢查因此在取物前拒絕了整輪。

新版保留編碼器原值。CAN 啟動檢查從已安裝的 V10 雙臂 xacro 讀取限位，原生控制器再用當前的機器人描述核對。雙臂有支撐且靜止、兩筆回授都新鮮時，14 個旋轉關節各可偏出限位最多 0.5°。超界關節的兩筆角度差須在 0.0025 rad 以內，程式才將它的自然垂姿命令設在模型限位。示教路點與夾爪另依原有範圍核對。

使用 `--verify-led` 時，看到雙臂綠燈並輸入 `GREEN` 後，若需修正會出現 `supported_rest_recovery`。軌跡控制器以 2 秒為目標時間移向邊界。最大的實測超界量連續 0.30 秒都在 0.0025 rad 以內，才會出現 `supported_rest_recovered` 並進入取物。5 秒內仍未收斂、手臂離開支撐姿態或回授異常，就停止這輪。四輪紀錄在 `taught` 和 `legacy` 的離線重播均通過起步與返程目標檢查，完整實機取放仍待驗收。

13:10 的實機回合在 `GREEN` 後完成左 J3 與右 J4 的起點修正，最大剩餘超界量為 0.002480 rad（0.142°）。紀錄接著顯示已到達 `taught_start`，並開始第一包的右臂接近動作。
