# 單包 active 取放路線

`--route active` 將左臂觀察、腕鏡印花搜尋、第一包輔助取料、右臂重新規劃、放袋與回位接到既有原生夾持及控制套件。**本批尚未實體抬手、驗收閉環真機速度或測試包裝接觸。** [single-pouch](../single/README.md) 的入口維持觀測與候選預覽。

## 終端指令與現場順序

從專案根目錄先執行工作站隔離演練。需要已建置的 `laiting-openarm-test:humble` 與 `laiting-isaac-verified-control:humble`，演練建置入口見[取放說明](../README.md#工作站離線演練)，規劃與顯示依賴見[單包本機依賴](../single/README.md#本機依賴與證據)。

```bash
./hardware/retail_grasp/openarm-cod-test rehearse --route active --payload package
```

演練使用 Docker `--network none`、domain 189、GenericSystem 與雙臂 JTC，沒有 CAN 裝置。carry 中人工注入的干擾由 mock 自動模擬撤除與確認，再重新規劃、放袋和回位。

實機由操作者在工作站的互動終端執行。先保留架上後包作參照，將前包放回白桌已登錄的取料處。沿用第一包進料擺法，長邊著桌、紅色封口朝底座正 Y、袋面靠邊，放好後撤出人員。起步需 CAN 介面健康且無其他控制者，兩臂馬達停用、自然垂下並由獨立支撐完全承重。路線、支架與線材淨空，有人守在實體急停旁。禁止把包裝遞向移動中的夾爪。供電、支撐及既有控制器交接依[實機筆記](../NOTES.md)核對。

```bash
./hardware/retail_grasp/openarm-cod-test run --route active --payload package --verify-led
```

實機請明確指定 `--route active`。此路線只接受 `package`，需要互動終端與 `--verify-led`，不能使用 `--site-ready` 跳過現場確認。

1. 輸入 `READY` 授權本輪查詢編碼器、使能及單包取放。active 不執行 CAN 復原。初始化只取一次胸鏡 RGB-D，後續監看使用 RGB。空槽、起姿、資料時效、下降、退爪及兩臂回程都需通過預檢，缺失時在驅動啟動前停止。
2. 等待 `awaiting_lamp`，目視核對兩臂關節燈號後輸入 `GREEN` 或 `RED`。確認綠燈後才進入左臂抬起與腕鏡搜尋，右臂沿用既有第一包輔助取料，再依實測關節重算搬運。
3. 放袋前依終端提示目視確認包底確實受支撐、槽位空且雙手已撤出，輸入本輪 `PLACE-XXXX`。模型約 4 mm 的保守包絡間隙仍需這項現場接觸確認。
4. 影像變動或監看失效時，停止後續正常軌跡，等待障礙清除並停穩。操作者確認路線與夾持狀態後輸入本輪 `RESUME-XXXX`，程式由量到的關節重規劃。再次變動會撤銷確認碼。

`XXXX` 由當輪終端產生。`RED` 會中止後續指令，危急時使用實體急停。短軌跡窗的真機停止時間、距離及承重保持尚未驗收，不能據此承諾避人。卸力需先支撐承重，依實機筆記確認停用回報與紅燈。

## 感知與規劃範圍

左腕沿用 `/camera/fixed_left` namespace。抬起後以新 RGB 的印花特徵數、面積與置中程度選視角，分數只反映印花可見度。胸鏡仍使用歷史 [chest-survey.json](../../hand_guided/chest-survey.json) 外參投影模型來排除機器人與袋體的影像變動，支架、線材、安裝幾何與外參尚待實機驗收。投影遮罩可能同時遮住人手，腕鏡與胸鏡也各有盲區。

工作期間的 RGB 差分、相機來源與時戳檢查提供中斷條件。現行流程需先停止、清除進場物、人工確認，再依實測關節重算，沒有持續更新障礙物的三維地圖。架上後包保持佔位。若前包也在架上而沒有空槽，需先依上述方式放回白桌，重新初始化。

OMPL 路點間採零速分段，再檢查實際送出的曲線與攜袋包絡，避免平滑曲線偏離已檢查路徑。原第一包進料及新的夾持回授沿用現有套件，仍需真包裝驗收摩擦、重量、袋底接觸與放置穩定性。

若先前看到 `no checked descent`，可在該輪的 `active-data/plan.json` 檢查 `right_transfer.final_descent.hold`。active 會搜尋偏航候選，必要時將下降從四步細分為八步一次。8 mm／5° 內的初始下降逆解殘差可觸發原槽位的傾角與偏航適配，再重新求解。最終逆運動學誤差上限維持 3 mm、2°，袋底包絡與架面的目標間隙為 4 mm，沿途至少留 2 mm。候選須通過支撐、下降、退爪及兩臂回程檢查，預檢失敗原因寫入 `plan.json`，找不到完整路徑仍停止。

左臂直線抬升或回程受阻時，規劃器依本輪起點與終點產生肩關節繞行候選，檢查關節限位與整條路徑的碰撞風險。若這條路不可行，仍可由 OMPL 尋找其他路徑。

右臂進場、抬升、搬運及下放時，程式以編碼器和正向運動學（FK）估算夾爪位姿，與未補償的目標比較。最快每 40 ms 檢查一次新回授。移動中超過 14 mm 或約 6°（靠架下放為 8 mm 或約 4°），持續至少 0.25 秒、取得至少三筆新樣本且沒有明顯改善，才觸發夾爪偏差修正。原本的關節、夾持、影像與操作者停止條件仍各自生效。

程式先讓已送出的短軌跡停穩，再依量測做有限度的關節補償。可從 `events.log` 的 `active_tracking_recovered` 查看觸發時的偏差與停穩修正後的誤差，兩者參考的路徑位置不同。進入最後下降前若需要改道，`active_tracking_replan` 會記錄重規劃次數，最多兩次。規劃器依實測關節和補償量重算搬運、下降、退爪及回程，同時檢查原路徑與補償後的指令。進入最後下降後會保留未走完的路點。缺少完整可行路徑時停止。編碼器無法直接量出袋體在爪內的滑移或變形。

## 部署與 RViz

`run` 透過 SSH 別名 `tidybot_openarm` 接到 NUC 常駐 `openarm-dev`，控制與相機沿用 domain 4。規劃服務在同容器獨立的 localhost domain 191 執行，沒有軌跡執行能力，與控制程序交換 JSON。工作站預檢規劃使用無網容器與 domain 189。

```mermaid
flowchart LR
  subgraph WS["Workstation"]
    CLI["openarm-cod-test / active prepare"]
    PRE["laiting-isaac-verified-control:humble / MoveIt / network none / domain 189"]
    DISP["display.sh / user systemd service"]
    GPU["openarm-single-temporal:local / Temporal MASt3R / network none / RTX 4060 Ti"]
    MAP["map_viewer.py / localhost domain 188"]
    RV["Active RViz / domain 188"]
    CLI -->|"t0 request.json / collision checks"| PRE
    PRE -->|"plan.json / lift + pickup + descent + withdrawal + both returns"| CLI
    CLI -->|"active-data / events.log"| DISP
    DISP -->|"single-pouch rviz DIR --live-rgb --active-run"| MAP
    MAP -->|"Recorded t0 data.npz"| GPU
    GPU -->|"gpu.log / capture SHA-256"| MAP
    MAP -->|"/single_pouch/t0/{surface,fixtures,pouches}"| RV
    MAP -->|"/single_pouch/preview / /single_pouch/rgb/{camera1,fixed_left}"| RV
  end
  subgraph NUC["OpenArm NUC / openarm-dev"]
    C["Chest D415 / camera1 / domain 4"]
    W["Left wrist D415 / fixed_left / domain 4"]
    E["Disabled motor encoder query / can0 + can1"]
    RUN["Native active session / RGB monitor / domain 4"]
    FK["Fresh encoder FK monitor / bounded joint trim"]
    subgraph PLAN["Localhost domain 191 / planning only"]
      WK["active worker"]
      MG["MoveIt move_group"]
      WK -->|"/apply_planning_scene / /check_state_validity / /plan_kinematic_path"| MG
    end
    JTC["Left and right JTC / domain 4"]
    GRIP["Right gripper controller / domain 4"]
    HW["Native V10 driver / can1 left / can0 right"]
    C -->|"/camera/camera1/color/image_raw/compressed"| RUN
    W -->|"/camera/fixed_left/color/image_raw/compressed"| RUN
    RUN -->|"Measured joints vs untrimmed TCP target"| FK
    FK -->|"Finish brake / settle / trim / request replan"| RUN
    RUN <-->|"JSON / measured q + trim / checked replan or HOLD"| WK
    RUN -->|"/left_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_joint_trajectory_controller/joint_trajectory"| JTC
    RUN -->|"/right_gripper_controller/commands"| GRIP
    JTC & GRIP -->|"ros2_control position interfaces"| HW
    HW -->|"/joint_states"| RUN
  end
  C -->|"SSH / t0 RGB-D + camera_info"| CLI
  E -->|"SSH / exposure-bracketing joint samples"| CLI
  CLI -->|"SSH / current capture + GREEN / RED / site codes"| RUN
  RUN -->|"SSH / checked active_path events + capture hash"| MAP
  C & W -->|"SSH / existing compressed RGB topics"| MAP
```

初始化深度使用 `/camera/camera1/aligned_depth_to_color/image_raw/compressedDepth`，內參為 `/camera/camera1/color/camera_info`。active RViz 由 `active/display.sh` 啟動獨立的 user service，顯示本機 4060 Ti 從 t0 快照推論的圖層、雙路即時 RGB，以及該輪 `events.log` 與 capture SHA 綁定的已檢查手部規劃軌跡。綠線是候選軌跡，點雲維持 t0 快照。顯示程序獨立於硬體控制，原 `single-pouch rviz` 的 domain 187 查看器可持續運作。

## 可核對證據與重跑

最新補償資料根為 `~/.local/state/openarm-readiness/correction-20261206-1508`。`route.log` 與 `workspace.log` 對同一筆 14:56 資料合計通過 5/5。原槽 x=0.29341 m 的 `route0/plan.json` 記錄初始下降步殘差 3.66 mm／2.41°，角度適配後最終下降步殘差為 0.006 mm／0.004°。兩者來自不同下降步，屬模型求解紀錄，無法當作硬體精度或接觸證據。

| 最新紀錄 | 已完成結果與範圍 |
|---|---|
| `pulse.log` | 以同一份 URDF、貨架和 MoveIt 模型，分別在搬運與靠架階段對右臂第一關節注入 ±0.042 rad 和 ±0.030 rad 的短暫偏差。持續 0.12 秒的四例均到達模擬下放位置，沒有觸發額外緩停 |
| `robust-repeat.log` | 改成持續偏差後，兩例重規劃並到達模擬下放位置，終點誤差 3.52 mm、1.33 mm。兩個反方向案例的候選包含袋體與架面碰撞，未找到完整路徑，保持 HOLD |
| `rehearse-pr-final.log`、`rehearse-work-final.log` | 隔離 PR 114 項、原工作樹 158 項測試通過，兩輪 mock 均在注入中斷後完成一次放袋、回位及 `finished` |
| `nuc-final.log`、`obstacle.log` | localhost domain 191 純規劃重放完成，40 mm 虛擬障礙改道後 904 次密檢通過，耗時 1.356 秒 |

上述偏差注入使用虛擬編碼器，未測實體手臂或袋底接觸。四種偏差各測短暫和持續兩種情況，實機可容許的方向與幅度仍待驗收。以下保留前版下降預檢證據。

下降修正的私有資料根為 `~/.local/state/openarm-readiness/descent-20261206-1457`。同一筆 14:56 影像與關節資料在 `lifted.log` 通過 3/3，`workspace.log` 再通過 2/2，合計 5/5，皆含約 4 mm 間隙、15 個退爪路點與兩臂回程。`oldercase.log` 的舊案例也通過。`views.log` 的七個幾何候選通過六個，第 3 個候選（索引 2）超出 V10 關節限位，已被拒絕。實機抬手後仍須從新取得的腕鏡畫面辨識包裝印花。

| 本輪紀錄 | 已完成結果與範圍 |
|---|---|
| `rehearse-pr.log`、`rehearse-workspace.log` | 隔離 PR 105 項、原工作樹 149 項測試通過，兩輪 GenericSystem 均完成注入中斷、重規劃、一次放袋及回位 |
| `nuc-plan.log` | NUC localhost domain 191 以保存資料完成純規劃重放，含下降、退爪及兩臂回程 |
| `obstacle.log` | 40 mm 虛擬方塊擋住原攜袋路徑，改道後 675 次密檢通過，耗時 1.32 秒 |

上述為保存資料重放與假硬體證據，實機成功、接觸及煞停距離仍待驗收。原始影像與紀錄不納入 Git。以下保留 `~/.local/state/openarm-readiness/active-20261206-1422` 的先前結果，須按各次程式版本閱讀。

| 紀錄 | 已觀察到的結果 | 驗證範圍 |
|---|---|---|
| `rehearse-final2.log` | 隔離 PR 的 100 項測試通過，carry 中斷後重規劃，完成一次抓放與雙臂回位 | GenericSystem，包含 OMPL 零速分段修正 |
| `rehearse-actual-final.log` | 原工作樹的 144 項測試通過，同樣完成中斷、重規劃與一包回位 | 原工作樹的測試集合，仍為假硬體 |
| `rehearse-2.log`、`rehearse-3.log` | 早期完整循環與注入中斷後恢復完成 | 舊版 mock 紀錄，無現場障礙或人工反應時間量測 |
| `obstacle-final.log` | 40 mm 虛擬立方體擋住原路徑，改道後以 0.008 rad 間距做 873 次檢查通過，耗時 1.725 秒 | `replay/` 的 13:56 t0 資料、離線模型與攜袋包絡 |
| `new/camera.log` | 現場兩包佔位，沒有可承托候選槽位，規劃拒絕 | 新胸鏡資料與靜止關節，沒有動作 |
| `nuc-plan.log` | view、pickup、transfer、refine、connect 與回程規劃完成 | NUC localhost domain 191，重用先前資料，沒有實時煞停證據 |
| `test-single.log` | 29 項單包離線測試通過 | 原有預覽入口與資料檢查 |

`rehearse` 會在具備 ROS 的隔離容器內執行控制套件單元測試，再演練整輪。單包預覽測試與虛擬障礙的獨立重跑如下。

```bash
python3 -m unittest discover -s hardware/retail_grasp/single -p 'test*.py'
./hardware/retail_grasp/active/replay-obstacle "$HOME/.local/state/openarm-readiness/descent-20261206-1457/workspace0"
./hardware/retail_grasp/active/replay-obstacle "$HOME/.local/state/openarm-readiness/active-20261206-1422/replay"
```

障礙重播需要同一回合的 `native.urdf`、`request.json`、`plan.json` 與 `data.npz`，會核對 capture SHA。可改用具備這四份輸入的 `RUN/active-data`。輸入唯讀掛載到無網 Docker 與 domain 189，沒有 CAN 裝置。早期 `probe/obstacle.log` 的 752 次檢查屬另一份舊資料。

本機 active RViz 已用 14:35:28 t0 開啟，兩路 RGB、三層點雲及軌跡標記共六項都有訂閱者。這項檢查只驗證顯示通路。

一般執行結果存入終端印出的 `~/.local/state/openarm-cod-grasp/` 回合目錄。保留 `events.log`、`tracking.jsonl`、`active-data` 的快照、模型與規劃紀錄，實機回合另保留 NUC 收回的 CAN 與控制器紀錄。`cycle_complete` 只能證明對應回合的控制流程完成，實品是否穩定留在架上仍由現場驗收。
