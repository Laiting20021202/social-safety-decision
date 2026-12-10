# 單包胸鏡抬手預覽、RViz 與 mock 演練

[single-pouch](../single-pouch) 取得觀測、推論地圖並規劃候選。**本批沒有實機使能或移動，尚無抬起後影像，所有入口不放袋。** `motion_authority=false`、`release=false` 與 `report.json` 的 `hold` 持續有效。現有實機啟動器會一起接管兩臂，本工具只向隔離容器的模擬控制器送出測試軌跡。

## 終端入口

從專案根目錄執行。先用新胸鏡紀錄重算抬手路徑，不加虛擬障礙。

```bash
export SINGLE_TRIAL="$HOME/.local/state/openarm-readiness/single-20261206-1301/left-isaac-1338"
./hardware/retail_grasp/single-pouch replay "$SINGLE_TRIAL/chest" --lift-only --no-gpu
```

`--lift-only` 只用胸鏡與編碼器，輸出 `left_view`、`observe_again`。它不讀取或要求腕鏡、雙鏡配準、可放槽位，也不預演右臂。相機互相看不到不會阻擋這個入口。新擷取命令為 `./hardware/retail_grasp/single-pouch scan --encoders --lift-only`，需本次查詢授權、雙臂停用與獨立支撐，程式沿用 CAN 獨占檢查。

在工作站圖形終端載入 ROS 2 Humble，選擇重播快照或加入即時 RGB。一次啟動一個視窗，關閉視窗後會結束該次監看。

```bash
source /opt/ros/humble/setup.bash
./hardware/retail_grasp/single-pouch rviz "$SINGLE_TRIAL/chest" --live-rgb
# 僅重播本機快照時省略 --live-rgb
```

RViz 的實彩是 t0 D415 測點，藍色是模型設施，橘色是模型袋體，綠色是候選左手軌跡。點雲維持原快照，現場 RGB 可持續更新。此入口沒有即時建圖或安全停機功能。沒有腕鏡快照的紀錄也可顯示胸鏡地圖，現場兩路 RGB 由既有 NUC topic 讀取。

只對假硬體重播左臂候選。

```bash
./hardware/retail_grasp/single/rehearse-left.sh "$SINGLE_TRIAL/chest"
```

演練使用 `laiting-openarm-test:humble`、GenericSystem 與左側 JTC，移除右臂控制元件，不接 CAN 裝置。4 倍 rate 僅用於 mock，不能當實機加速或負載驗收。

| 其他入口／選項 | 用途 |
|---|---|
| `replay DIR --plan`、`scan --encoders --plan` | 完整雙鏡資料的左臂先抬與右臂候選，左臂終點代入後續 entry、原輔助取料、新搬運與約 4 mm 包絡接近 |
| `survey --encoders` | CHECK 只查起姿，使用者依已驗證的停用驅動支撐示教取得抬起視角後，VIEW 取像與規劃 |
| `--challenge` | 額外虛擬障礙測試，與完整 `--plan` 搭配，不能搭配 `--lift-only` |
| `--no-gpu` | 省略 Temporal 診斷 |
| `--out NEW_DIR` | 新私有輸出目錄，省略時自動建立 |
| `--mount FILE` | 相機與 URDF 指紋匹配的安裝擬合檔，用於新觀測的幾何核對與必要對準 |

`survey` 在 VIEW 後檢查左手升高至少 80 mm、右側未變、雙鏡共同特徵與同一包的 3D 一致性，再由新腕鏡影像估計偏心。3° 是影像置中容差。超出時須有實測 mount 才產生對準候選，並要求再次觀測。此流程不自動抬臂。原輔助取料保留先把袋放到登錄進料處、雙手撤出後再受控取料的順序，**禁止把袋遞給移動中的夾爪**。遠端原包是占用參考，新袋候選在前方已量到支撐的區域。

完整單包預覽保留後方參考包位置，另找有架面支撐的前方目標。輔助取料先把包裝放到登錄位置，手離開工作區後才進入取料流程。不要將包裝遞給移動中的夾爪。

## 觀察位與隔離資料流

左臂目標保留工作站未發表 `research/shelf_restock/d415_cell.py` 的 `OBSERVER_JOINTS`，來源 rig 為 `d415-column-forward-wrist-v1`。本入口複製數值，不在執行時依賴該研究目錄。依左臂 joint1 至 joint7，單位 rad。

```text
[0.2836, -0.7569, 0.3997, 1.5028, -0.0468, -0.6946, -0.3661]
```

先到這個觀察位，再由真正抬起後的新影像對準同一包。左臂規劃對模型架面額外留 20 mm，直接路與繞路都以關節 L1 間距不超過 0.005 rad 密檢。這些是離散模型檢查，支架、線材、胸口外參與實際工位仍待獨立驗證。

```mermaid
flowchart LR
  subgraph NUC["OpenArm NUC / openarm-dev / domain 4"]
    C["Chest camera1"]
    W["Left wrist / legacy fixed_left"]
    E["Disabled-drive encoder refresh"]
    S["Chest-only snapshot or CHECK / VIEW survey"]
    C -->|"/camera/camera1/color/image_raw/compressed + /aligned_depth_to_color/image_raw/compressedDepth + /color/camera_info"| S
    E -->|"Exposure-bracketing joint samples"| S
    W -->|"Paired scan or VIEW /camera/fixed_left"| S
  end
  subgraph WS["Workstation"]
    P["single-pouch / private evidence"]
    subgraph GPU["openarm-single-temporal:local / network none / RTX 4060 Ti"]
      T["Recorded t0 RGB-D + previous RGB / thin-chest"]
    end
    subgraph PLAN["MoveIt / network none / localhost domain 189"]
      L["Isaac observer lift / dense collision checks"]
      R["Optional right pickup and transfer forecast"]
      L -->|"--plan / candidate left endpoint"| R
    end
    subgraph MOCK["laiting-openarm-test:humble / network none / localhost domain 189"]
      J["GenericSystem + left JTC / mock only"]
    end
    V["RViz / localhost domain 187 / t0 map + candidate"]
    P -->|"data.npz"| T
    P -->|"request.json + native.urdf"| L
    T -->|"TEMPORAL_LABELS + capture hash / gpu.log"| A["map_viewer.py"]
    A -->|"/single_pouch/t0/surface, fixtures, pouches"| V
    L -->|"plan.json / left_view + observe_again"| P
    P -->|"Checked lift path / rehearse-left.sh"| J
    P -->|"plan.json + data.npz"| A
    A -->|"/single_pouch/preview + /single_pouch/rgb/*"| V
  end
  S -->|"SSH -T -x -o BatchMode=yes / tidybot_openarm"| P
  C & W -->|"Optional color/image_raw/compressed via SSH"| A
```

NUC 胸鏡序號 `319522065801`，左腕序號 `241222061342` 沿用 `/camera/fixed_left` namespace。`--live-rgb` 只訂閱既有彩色 topic，經 SSH 接到本機 `/single_pouch/rgb/{camera1,fixed_left}`。模型的 t0 圖層為 `/single_pouch/t0/{surface,fixtures,pouches}`，候選標記為 `/single_pouch/preview`。兩份資料以 capture SHA-256 核對，不把不同快照的模型與路徑混在一起。

Temporal 與 MoveIt 使用不同無網容器。MoveIt 停用軌跡執行，只用 `/apply_planning_scene`、`/get_planning_scene`、`/check_state_validity`、`/plan_kinematic_path`。本機 RViz 使用 187，規劃與 mock 各自在無網容器內用 189，均與實機 domain 4 分開。

## 本機依賴與證據

GPU 需要 `laiting-retail-station:gpu` 及與 [runtime.json](runtime.json) 指紋一致的原始碼、backbone、`OPENARM_STUDY_CACHE/<runtime_sha256>` 快取。MoveIt 需要 `laiting-isaac-verified-control:humble`。模型依 [MASt3R 上游](https://github.com/naver/mast3r#checkpoints) 條款取得，本批不下載或打包。首次以既有依賴離線建置模型容器。

```bash
export OPENARM_STUDY_CACHE="$HOME/.cache/openarm-multimodal"
export MAST3R_ROOT="$OPENARM_STUDY_CACHE/mast3r-python"
export MAST3R_WEIGHTS=/absolute/path/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
bash hardware/retail_grasp/single/build.sh
```

私有證據保存在 `$SINGLE_TRIAL`，不隨 Git 提交。

| 紀錄 | 結果與範圍 |
|---|---|
| `chest/report.json`，13:56:52 | 新 `scan --encoders --lift-only` 有 0 個腕鏡欄位、103 個印刷內點、額外障礙空。直路 994 樣本中 347 個模型碰撞，繞路 1,031 樣本通過。左手 FK 預計升 214.07 mm，胸鏡手中心覆蓋為 0/149。只產生抬手預覽，`observation_after_lift_required=true`。 |
| `chest/gpu.log` 與 RViz | 4060 Ti 暖前向中位 193.97 ms、峰值 allocated 2,860 MiB，t0 有 4,371 設施體素、46 袋體素及 49,596 D415 測點。這組延遲只涵蓋固定輸入的模型前向。 |
| `buffer/plan.json` | 13:49 雙鏡快照的直路 348/994 樣本碰撞，繞路 1,074 樣本通過。左手 FK 升約 214 mm，胸鏡覆蓋 0/155。架面額外留 20 mm，沒有實機移動。 |
| `virtual/report.json` | 額外虛擬障礙堵住原搬運，回報 `HOLD`。現場快照沒有這個虛擬物。 |
| `mock.log`、`mock-chest.log` | GenericSystem 的左 JTC 到達候選兩段目標，回報殘差 0。4 倍 rate 限假硬體，沒有負載、制動或實體接觸驗證。 |
| `auto_visual_old_gate.log`、`current/auto_gate.log` | 原工作樹舊固定雙鏡雙臂 auto-visual 的兩次特徵檢查均未取得足夠獨立特徵。另有舊 taught 起點的幾何檢查，均未構成外參或實機放行。舊入口不在本 worktree，本頁不提供其執行指令。 |

早期 `replay2` 的暖前向中位 187.79 ms 與 `scan3` 虛擬障礙 HOLD 仍保存在上一層私有紀錄。候選數及時間隨觀測與 OMPL 路徑改變。`simulated_seconds_by_carry_velocity_multiplier` 僅為搬運與接近折線的保守五次曲線估時，不含左臂取景、entry、取料、最後貼架下降及接觸。

抬起後共同視野、腕鏡安裝與線材尚未現場驗收。約 4 mm 是保守袋體模型的離架距離，袋底承重、放手及退爪待測。靜止 RGB change 只標記畫面變化與逾時，人員安全與移動時避障閉迴路尚未驗證。

離線回歸入口為 `python3 -m unittest discover -s hardware/retail_grasp/single -p 'test*.py'`。29 項單包測試通過。實體控制器尚未驗證只接管左臂、在途停止與承重交接。
