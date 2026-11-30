# OpenArm 鱈魚香絲空夾測試

工作站上的啟動器會打開實機 RViz，透過 SSH 到 `tidybot_openarm`，使用 NUC 現有 `openarm-dev` 容器的 ROS 2 Humble 雙臂驅動。右臂接 `can0`，左臂接 `can1`。這個回合使用 domain 0、原生雙臂軌跡控制器及右夾爪，依事先錄下的關節路徑執行。包裝、相機、點雲與 MoveIt 都可以離線。[實驗室原生驅動](https://github.com/hrc-pme/openarm_dev)

## 執行

在工作站的專案根目錄執行。測試時雙臂從有穩定支撐的自然垂姿出發，操作員在急停旁，兩臂的進場和回程都需要淨空。

```bash
hardware/retail_grasp/openarm-cod-test check
hardware/retail_grasp/openarm-cod-test run
```

`check` 開啟 RViz 並讀取 NUC 的 CAN-FD 狀態與控制端。當匯流排閒置時，會顯示尚待馬達回授。`run` 在終端確認 `READY` 後執行一次，已取得當次現場確認的呼叫可用 `run --site-ready`。若要核對燈號，使用 `run --site-ready --verify-led`，等終端顯示 `awaiting_lamp`，看見實機關節亮綠燈後輸入 `GREEN`。輸入 `RED` 或等候逾時，程式會在支撐位置解除使能。這項核對需要互動終端。

`rehearse` 在 NUC 另開一個沒有網路和 CAN 裝置的容器，載入同一套實驗室 launch、控制器 YAML 與 GenericSystem 完整演練。`rviz` 可單獨開啟實機顯示視窗。RViz 的模型只在試驗程序持續收到兩條 CAN 上全部 16 個馬達的有效回覆時顯示。畫面使用 NUC 現場 URDF 與 CAN 核心收包時間，回授過期後隱藏模型。試驗結束解除使能、離開程式後，視窗會顯示等候資料。

## 動作與控制

1. 檢查 NUC 控制程序、實際 CAN-FD 位元率、封包與錯誤計數。若舊的專案 gateway 仍在執行，只有在它已無控制權占用、16 個馬達均回報解除使能、雙臂角度符合垂姿時，才自動停止它。若舊 gateway 的兩個硬體元件都尚未配置、命令介面均不可用，程式會確認兩條匯流排靜默後清除該 gateway 的殘留狀態。已有其他控制端或承重中的手臂會保留並列出原因。
2. 從容器內已安裝的 `openarm_bringup/openarm.bimanual.launch.py` 產生原生啟動配置，選擇 V10、`use_fake_hardware:=false`、實驗室的重力前饋比例 0.6，以及該安裝的預設前饋限幅。兩組七軸 JTC 的名稱為 `left_joint_trajectory_controller` 與 `right_joint_trajectory_controller`。左右夾爪控制器由實驗室原本的 spawner 啟動。
3. 上游啟動函式會送七軸零位。本測試將現場版本的原始檔核對 SHA-256 後，在本次專屬的暫存目錄編譯 `measured-start.patch`。它先讀取各馬達回覆，在確認馬達未使能、靜止且支撐姿勢符合條件後，以讀到的手臂角度與夾爪開度接手。原生工作區和原安裝套件可供其他人照常使用。
4. 紀錄實際垂姿，分段抬臂到 Isaac 初始位置。左臂先到另一個觀察角度，右臂沿記錄的接近路徑前進，右指由 44 mm 合向 0.2 mm 一次並重新張開。依反向路點撤回，在原垂姿確認靜止，再解除兩臂控制器與馬達使能。接收兩條 CAN 各八個解除使能回覆後，關閉本次的原生 launch。
5. 雙臂共用時間軸，每 0.10 秒更新涵蓋後續 0.40 秒的五次樣條，包含位置、速度和加速度。中間路點保持連續，緩停尾段最長 0.24 秒。若更新或心跳中斷，手臂走完已收到的短尾段後保持。設定七軸峰值每秒 0.045 rad、單指每秒 8 mm。每階段核對實測關節誤差、夾爪開度與穩定時間，左手換視角停穩 1.35 秒，右爪閉合停穩 1.20 秒。健康回授下可沿已走過的路點撤回，高處失去可信回授會保留支撐力。每個實機回合的識別目錄只能啟動一次。

路點取自 Isaac Sim 4.5 的 `cod_snack-persistent-moveit-sYnWm8m8` 成功回合（seed 7303），依關節名稱對應。右臂使用 `approach`，左臂使用第一次 `inspect_hold`。進出支撐位置的銜接路點針對實機增加。原始 `geometry-trace.npz` 的 SHA-256 是 `9985d8c95e53aa98e87321491dd65e5139221befb901ea3098bbd82d02b693af`。

## 回合紀錄

工作站每次啟動會印出 `~/.local/state/openarm-cod-grasp/` 下的本次目錄。`events.log` 保留每階段的到位角度、夾爪行程與回程結果。同一目錄的 JSON 是 NUC 控制端切換前後的 CAN 預檢。成功結束會出現 `cycle_complete`、`empty_pinches=1` 與 `after_native`。失敗時記錄會印出 NUC 容器內該次 `launch.log` 的路徑。韌體的運作由每顆馬達的狀態位元與編碼器回覆核對，程式不會改寫馬達零點或韌體。
