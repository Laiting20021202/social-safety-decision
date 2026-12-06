# 單包觀測與左臂先抬的規劃預覽

[single-pouch](../single-pouch) 取得觀測並輸出 MoveIt 候選路徑。**本入口不主動驅動手臂、不放袋。全部實機測試由使用者自行在終端機執行。** `motion_authority=false`、`release=false` 與 `report.json` 的 `hold` 持續有效，退出碼 0 表示分析完成。

## 終端入口

在專案根目錄、下方依賴已備妥時，先重播現有紀錄。預設保留觀測到的場景，不加虛擬障礙。

```bash
./hardware/retail_grasp/single-pouch replay "$HOME/.local/state/openarm-readiness/single-20261206-1301/scan3" --plan
```

`replay DIR --plan` 與 `scan --encoders --plan` 先規劃左臂抬起，把候選終點代入右臂進場、第一包輔助取料與新搬運路線，再下放至保守袋體包絡離架約 4 mm。這是離線姿態假設。真正抬手後要重新取像與 FK，才能驗證右臂後續條件。

使用者要取得抬起後的真實觀測時，執行下列入口。

```bash
./hardware/retail_grasp/single-pouch survey --encoders
```

1. 在已獨立支撐兩臂、驅動停用、現場淨空且本次准許編碼器查詢時輸入 `CHECK`。程式只查起姿。
2. 使用現場已驗證的停用驅動支撐示教程序取得左腕抬起視角。保持右臂原姿，讓腕鏡看見遠端包與架面。此工具不自動抬臂。
3. 左臂停穩並妥善支撐、人員撤出後輸入 `VIEW`。程式取一次 RGB-D 與後續靜止 RGB，檢查左手上升至少 80 mm、右臂/夾爪未變、雙鏡共同特徵及同一遠端包，再以實測抬起姿態規劃右臂。

**目前沒有真正抬起後的實機觀測資料，也沒有自動抬臂或放袋指令。** `--encoders` 會發送 refresh 查詢訊框，要求既有獨占檢查通過。它不送使能或運動命令。

| 選項 | 用途 |
|---|---|
| `scan --encoders --plan` | 一次新觀測與離線左臂先抬預覽 |
| `replay DIR --plan` | 只讀已存資料並重算，不 SSH、不查 CAN |
| `--challenge` | 額外插入虛擬障礙，測試原路否決後的 `REPLAN` 或 `HOLD` |
| `--no-gpu` | 省略 Temporal 推論診斷 |
| `--out NEW_DIR` | 指定尚不存在的輸出目錄，省略時自動建立私有目錄 |
| `--mount FILE` | 使用與相機、URDF 指紋匹配的安裝擬合檔，仍需獨立驗證 |

遠端原有那包是已占用參考。新袋目標在它前方，須有量到的架面支撐。原輔助取料保留操作員先放袋在登錄進料位置、雙手撤出後再受控取料的順序。**禁止把袋遞給正在移動的夾爪。**

## 本機依賴與資料流

需已存在 `laiting-retail-station:gpu` 與 `laiting-isaac-verified-control:humble` 映像。GPU 模式需要與 [runtime.json](runtime.json) 指紋一致的 MASt3R 原始碼、backbone 及 `OPENARM_STUDY_CACHE/<runtime_sha256>` 解壓快取。快取包含該 manifest 列出的 config、src 與 thin-chest head，本批不下載或打包模型。backbone 取得方式見 [MASt3R 上游](https://github.com/naver/mast3r#checkpoints)，Python 來源樹仍須符合 manifest 的釘選版本。

```bash
export OPENARM_STUDY_CACHE="$HOME/.cache/openarm-multimodal"
export MAST3R_ROOT="$OPENARM_STUDY_CACHE/mast3r-python"
export MAST3R_WEIGHTS=/absolute/path/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
bash hardware/retail_grasp/single/build.sh
```

`build.sh` 從工作站 Python 環境複製依賴並離線建置 `openarm-single-temporal:local`。兩個工作站容器均使用 `--network none` 與唯讀輸入掛載。MoveIt 執行關閉，只在 localhost domain 189 提供場景與規劃服務。

```mermaid
flowchart LR
  subgraph NUC["OpenArm NUC / openarm-dev / domain 4"]
    C["Chest camera1 + left wrist / legacy fixed_left"]
    E["Disabled-drive encoder refresh"]
    S["CHECK baseline / VIEW snapshot and RGB tail"]
    C -->|"/camera/{camera1,fixed_left}/color + aligned_depth + camera_info"| S
    E -->|"Exposure-bracketing joint samples"| S
  end
  subgraph WS["Workstation"]
    P["single-pouch / private evidence"]
    subgraph GPU["openarm-single-temporal:local / network none / GPU"]
      T["Temporal MASt3R thin-chest"]
    end
    subgraph PLAN["laiting-isaac-verified-control:humble / network none / localhost domain 189"]
      M["MoveIt / execution disabled"]
      L["Left lift forecast or measured raised pose"] --> R["Right entry, pickup, transfer, 4 mm approach"]
      M --> L
    end
    P -->|"Recorded RGB-D + previous RGB"| T
    P -->|"request.json + native.urdf"| M
    T -->|"TEMPORAL_RESULT / gpu.log"| P
    R -->|"PLAN_RESULT / moveit.log"| P
    P --> O["report.json + plan.json + preview.jpg / no actuation"]
  end
  S -->|"SSH -T -x -o BatchMode=yes / tidybot_openarm"| P
```

NUC 沿用 `openarm-dev`、domain 4。胸口 D415 序號 `319522065801`，左腕 D415 序號 `241222061342` 沿用舊 `/camera/fixed_left` namespace，須按實際安裝解釋其 FK。GPU 容器只執行模型 Python。MoveIt 使用 `/apply_planning_scene`、`/get_planning_scene`、`/check_state_validity` 與 `/plan_kinematic_path`，`allow_trajectory_execution=false`。

## 2026-12-06 的證據與範圍

原始紀錄在本機 `$HOME/.local/state/openarm-readiness/single-20261206-1301`，不隨 Git 提交。

| 紀錄 | 結果 |
|---|---|
| `leftfirst/report.json` | 同一組 `scan3` 輸入，先求左手抬高 163.8 mm 的候選，再用其終點規劃右臂。3,822 次狀態檢查，實測起姿 entry、接近/下降/收爪/抬升幾何及最終 4 mm 包絡間距均有記錄。`observation_after_lift_required=true`，仍待真實抬起後重取像。 |
| `leftfirst` 時程比較 | 搬運與接近的估時由 32.097 s 變為 24.475 s，速度倍率 3、4 得相同數值。逐段靜止到靜止五次曲線受加速度/jerk 限制。估時不含左臂取景、entry、取料、最後貼架下降及接觸，未量實機加速。 |
| `replay2/report.json` | 早期 `scan2` 重播，2,016 次狀態檢查，額外虛擬障礙重規劃 0.298 s。4060 Ti／PyTorch 2.5.1+cu118 的 5 次暖前向中位 187.79 ms，峰值 allocated 2,860 MiB。每次重設記憶，僅量固定輸入前向。 |
| `scan3/report.json` | 早期虛擬障礙測試回報 `HOLD`，1,475 次狀態檢查。暖前向中位 184.95 ms。 |
| `scan1`、`scan2` | 快照後胸口/腕鏡 RGB 各 30/30、29/30 格，曝光差 40.48、26.28 ms。`scan2` 的早期左腕候選因包絡碰撞保持。 |

該 `leftfirst` 快照沒有辨出額外障礙。腕鏡仍使用未驗證方向估計，候選左手中心在胸口畫面內為 0/194 個採樣。支架、線材、機座、胸口外參、完整工位邊界與夾持/制動均待驗證。相機及袋體使用保守暫定包絡，4 mm 是模型間距，袋底承重、放手及退爪尚未驗證。

快照後的靜止 RGB change 用來標記畫面變化與逾時。移動手臂/腕鏡的閉迴路、人手辨識與人員安全尚未驗證。OMPL 重播可產生不同路徑或保持結果。

離線回歸入口為 `python3 -m unittest discover -s hardware/retail_grasp/single -p 'test*.py'`。目前所有入口保留 `hold`、不驅動手臂、不放袋。
