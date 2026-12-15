# Isaac 伸手與剩餘搬運路徑實驗

在 X9 貨架場景用 OpenArm V10 完成取袋、上架與退回。胸鏡與左腕鏡以同一回授時戳發布 RGB，工作站使用對應校正與曝光時刻的關節 FK，交由 Thor 產生 E 模組的手部體素與 3D 手框。F 以 MoveIt 驗證過的剩餘手臂、夾爪與持袋掃掠判定是否相交。[使用者指定的 A–F 資料流](../../results/motion_architecture/details/temporal-mast3r-runtime-reference.png)

修正版的 `voxel_only_stop` 只在 Isaac 的 E 模組 voxel profile 啟用。F 先用新鮮 E 的 3D 手框篩選部件，再以機座座標的三個軸排除必然與占用格分離的候選。其餘候選沿用完整的 15 軸分離軸測試（SAT）確認相交。逐格確認使用半邊長 6.25 mm 的原始體素、會移動的手臂及夾爪部件定向包圍盒、依配準姿態建立的袋體定向包圍盒與路徑取樣裕量。額外 20 mm 的手框擴張保留於候選初篩及沿用的原判定。Isaac 的手部停令以實際占用格確認相交為準。相機健康且手部尚無確認交集時，單鏡 2D 偵測保留為觀測證據。相機配對失效、時序失步及既有控制故障可暫停發送軌跡。[Isaac 模式選擇](../../hardware/retail_grasp/grasp_test.py) · [手部判定](../../hardware/retail_grasp/active/hand_stop.py) · [掃掠檢查](../../hardware/retail_grasp/active/sweep.py)

正式版以 Bernstein 速度係數的凸包給出每個取樣間隔的位移上界。採用 2 m 的部件可達長度上界和夾指開度變化換算空間位移，再取最近樣本一側的半段上界。同一樣本取前後間隔較大值，最多 12.5 mm。這筆裕量用於已規劃路徑的逐格確認。當下量測姿態直接檢查，內插裕量為零。[軌跡取樣與上界](../../hardware/retail_grasp/active/client.py) · [逐格檢查](../../hardware/retail_grasp/active/sweep.py)

停等後若手仍可見，工作站在實測停穩後累積足夠的獨立新鮮 E 觀測，確認占用體素與剩餘路徑已分離，再從當前量測姿態重驗路徑。重驗通過後可在手仍可見時續行。[停等與續走](../../hardware/retail_grasp/active/hand_pause.py)

Isaac 的 RViz 主場景保留最後一筆非空的 `/cod_grasp/cloud`，使用原曝光時戳。點雲超過 2 秒或 Thor 推論中斷時，RViz 以琥珀色 **STALE THOR** 顯示點雲年齡。若推論中斷時尚無有效場景，則顯示 **NO THOR SCENE**。手框、夾具點雲與袋體圖層各依原時效規則更新。E/F 停臂仍依新鮮的同曝光手部證據及剩餘路徑判定。[Isaac RViz 發布程式](../../hardware/retail_grasp/grasp_test.py)

## 條件與觸發

v4 正式批次 `formal-80-moveit-fixed-v4` 使用同一版程式、模型與場景。正式排程以左／右伸手、區內／區外、來手 1×／2× 組成八組，每組十輪。每輪前往同一放置工位，使用固定 1.5× 的搬運段設定。每八輪涵蓋全部組合，次序由固定亂數種子生成。工作站以量測起點與名義路點建構搬運段，驗證完整剩餘路段並保存每版掃掠的取樣及識別碼。

1.5× 倍率適用於 `carry_to_shelf` 中夾指開度指令固定的示教搬運軌跡，將名義時間、命令窗與緩衝煞停時間縮為原本的三分之二。取袋至抬升使用原速度設定，放袋及退回依後述 MoveIt 流程驗路。[搬運段設定](../../hardware/retail_grasp/motion.py) · [軌跡與命令窗](../../hardware/retail_grasp/trajectory_profile.py)

訪客在 Isaac 收到 `checked_carry` 且右爪 TCP 進入觸發窗後伸手。TCP 由即時掌位姿沿局部 z 軸偏移 80 mm 得出。正式 80 輪共用 **x ≥ 0.140 m、y = −0.233 ± 0.035 m、z = 0.378 ± 0.040 m**。切換前的 0.180 m 試跑保留原條件。用已封存的 1× 臂速回授比較達到兩個 x 門檻的實際經過時間，0.140 m 在所核對路段早約 6.22–6.60 秒。訪客出場時戳、觸發位置和掃掠識別碼保存在模擬日誌。Isaac 的手網格與物理接觸供事後驗證。

同一側、同一區域條件沿用相同手部路徑。1× 與 2× 分別在名義模擬時間 1.060 秒與 0.530 秒完成伸入段，之後維持原有 2.30 秒停留與 1.19 秒抽回。PhysX 以 120 Hz 步進，首筆到達目標的樣本預期分別在第 128 步與第 64 步。雙鏡曝光另有自己的取樣時序，來手速度以物理步數與手中心真值核對。[訪客動畫](../../hardware/retail_grasp/sim3d/x9_visitor.py) · [觸發與真值紀錄](../../hardware/retail_grasp/sim3d/grasp_device.py)

```mermaid
flowchart LR
    subgraph Workstation["Workstation / ROS 2 Humble localhost domain 198"]
        Launcher["Independent user systemd trial launcher"]
        subgraph Isaac["Isaac Sim 4.5.0 container / X9"]
            Camera["A / chest and left-wrist RGB"]
            Plant["PhysX arm, gripper and pouch"]
            Visitor["Visitor / 1x or 2x approach at the measured TCP trigger"]
            Truth["Exposure-matched hand mesh and contact audit"]
            Visitor --> Truth
            Plant --> Truth
            Plant --> Visitor
        end
        Fold["Exposure alignment / intrinsics and wrist FK"]
        Hand["HandWatch / stage E detections"]
        Scene["Workstation scene assembly and RViz publisher"]
        Sample["Workstation spline sampler / Bernstein velocity bounds"]
        MoveIt["Private MoveIt container / carry state validation"]
        Guard["F / box and 3-axis filters, then exact 15-axis SAT"]
        Motion["grasp_test.py / 1.5x carry_to_shelf, stop and resume"]
        Controller["Humble joint trajectory controllers"]
        Display["RViz / point cloud and boxes"]
        Bag["rosbag2 recorder / native SQLite3 splits"]
        Output["Workstation SSD / raw bag and evidence"]
        Video["Five-pane replay / commanded and measured motion"]
        Camera -->|"/camera/{camera1,fixed_left}/color/image_raw/compressed and camera_info"| Fold
        Plant -->|"/robot_joint_states"| Controller
        Controller -->|"/joint_states / measured joint states"| Fold
        Controller -->|"/joint_states / current pose"| Guard
        Controller -->|"/robot_joint_commands"| Plant
        Launcher -->|"OPENARM_ISAAC_HAND_TRIAL / arm_speed_scale"| Motion
        Launcher -->|"Record and finalize raw bag"| Bag
        Launcher -->|"OPENARM_ISAAC_HAND_TRIAL / condition.json"| Visitor
        Sample -->|"Candidate carry states"| MoveIt
        Sample -->|"Nearest-sample travel bounds"| Guard
        MoveIt -->|"Validated carry states"| Guard
        Motion -->|"Placement precheck and finish_seam / check_return for both unloaded arms"| MoveIt
        Motion -->|"connect / return_replan=true / RRTConnectFine after return-profile rejection"| MoveIt
        Motion -->|"natural_rest / full left Profile from measured joints with the right arm held"| MoveIt
        MoveIt -->|"Unloaded return waypoints in the placed-pouch scene"| Motion
        Hand -->|"/cod_grasp/detections / fresh box and occupied cells"| Guard
        Guard -->|"Actual E cell intersects an oriented moving part"| Motion
        Fold -->|"Observation fault or timing gap"| Motion
        Motion -->|"/{left,right}_joint_trajectory_controller/joint_trajectory and /right_gripper_controller/commands"| Controller
        Motion -->|"/cod_grasp/experiment / checked_carry"| Visitor
        Motion -->|"/cod_grasp/hand_stop / Bool"| Scene
        Motion -->|"/cod_grasp/experiment / motion_state"| Scene
        Camera -->|"Stamped RGB and intrinsics"| Bag
        Hand -->|"/cod_grasp/detections"| Bag
        Motion -->|"/cod_grasp/hand_stop and /cod_grasp/experiment / motion_state and arm_profile"| Bag
        Motion -->|"app.log / motion_state and return evidence"| Output
        Guard -->|"Route samples, pouch OBB and nearest-sample margins"| Output
        Controller -->|"/joint_states, /robot_joint_commands and controller_state"| Bag
        Display -->|"Window capture"| Output
        Truth -->|"Timestamped evidence files"| Output
        Bag -->|"Raw splits and metadata.yaml"| Output
        Output -->|"Hand-stop Bool, joint commands, feedback, app.log and camera recordings"| Video
    end
    subgraph Thor["Jetson Thor / GPU inference container"]
        Estimator["B-D / Temporal MASt3R and voxel memory"]
        Geometry["E / exposure-matched hand voxels and boxes"]
        Estimator --> Geometry
    end
    Fold -->|"SSH / matched pair, calibration and FK"| Estimator
    Geometry -->|"SSH / scene and exposure IDs"| Scene
    Scene -->|"Exposure-matched hand geometry"| Hand
    Scene -->|"/cod_grasp/cloud and /cod_grasp/recognition"| Display
    Scene -->|"/cod_grasp/cloud and pouch tracking"| Bag
```

## 原始資料

正式原始資料只保存在工作站第二顆 SSD 的封存根目錄，Thor 提供推論。此根目錄在下方指令以 `archives` 表示。v4 正式輪錄至 `formal-80-moveit-fixed-v4/<trial-id>/bag`，補測另存 `formal-80-moveit-fixed-v4-supplements/<trial-id>/bag`。試次日誌與同曝光真值位於同輪的 `evidence`。原 `formal-80-carry15` 前兩輪及供料試跑轉存後逐檔通過 SHA-256 核對，清單在 `.migration/first-two-and-pilot.sha256`。其後直接錄至 SSD。較早的 Thor 封存亦已逐檔核對 SHA-256 並搬回，來源副本清除紀錄在 `.migration/earlier-thor-removal.json`，核對清單在 `.migration/earlier-archive.sha256`。

每輪的 `bag/` 包含原始 SQLite3 分卷與 `metadata.yaml`。第 10 輪起直接錄製未壓縮的原生 `.db3` 分卷，錄製方式與本機寫入測試保存在 `.migration/native-recording-mode.json`。光學影像、辨識、判定及控制欄位可用 ROS 時戳對齊。`ros2 bag info` 列出實際 topic 與筆數，`evidence/run.json` 保留缺少的必要 topic、訊息總數與是否退回。

離線讀取器若遇 zstd 資料流提前結束，只接受完整解出的 SQLite 資料。必須同時滿足 SQLite 檔頭的頁數與頁大小相乘等於輸出位元組數、唯讀 `PRAGMA quick_check` 通過、`messages` 筆數與該分卷的 bag metadata 完全一致。右區外對照 `acceptance-02-right-outside-hand-1x` 的 `bag_5.db3.zstd` 符合這三項，共核對 15,475 筆。封存保留原始分卷，修好供 ROS 重播的副本另存。[分卷讀取與完整性檢查](isaac_hand_evidence.py)

第 8、9 輪各有兩個 SQLite 資料區塊共用一個跨分卷 zstd frame。已核對復原後的 SQLite 頁大小、完整性、訊息數和起訖時戳，逐卷紀錄在各輪的 `native-stream-recovery.json`。原始壓縮分卷留在 `bag/`，核對後的可讀副本在 `bag-playback/`。第 9 輪的舊解碼判讀保留為 `metrics-original-decode-error.json`，復原後的量測顯示整輪完成但發生訪客接觸。

| 資料 | 介面 |
|---|---|
| 原始雙鏡 JPEG、曝光與內參 | `/camera/{camera1,fixed_left}/color/image_raw/compressed`、`/camera/{camera1,fixed_left}/color/camera_info` |
| 手部 2D 偵測與 E 模組 3D 證據 | `/cod_grasp/detections` 內的雙鏡偵測、曝光時戳、`hand_voxels` 或 `hand_veto`。Isaac 的占用核對讀取 `hand_voxels.voxel_centers_m` |
| F 判定與停令 | `/cod_grasp/experiment` 內的 `checked_carry`、`hand_sweep`、`stop`。掃掠事件記錄占用格數，F 相交停令引用原始 3D 曝光 `source_ns`、剩餘路徑 `route_id`、相交元件及 `decision_ns`。確認相交時也保留 `voxel_center_m` 與 `route_sample`，若命中當下量測姿態則以 `measured` 標記。布林訊號由 `/cod_grasp/hand_stop` 發布 |
| 臂速與指令狀態 | `/cod_grasp/experiment` 的 `arm_profile` 事件保存倍率、速度上限、時長、命令窗及緩衝煞停時間，`motion_state` 事件保存控制器的等待、規劃、重驗及已送出狀態 |
| 控制命令、關節回授、控制器狀態 | `/robot_joint_commands`、`/joint_states`、`/{left,right}_joint_trajectory_controller/controller_state` |
| 顯示與袋體追蹤 | `/cod_grasp/{cloud,fixture_cloud,pouch_cloud,tracked_pouch,held_pouch,recognition,status}`。錄製器也訂閱 `/tf` 與 `/tf_static` |

`evidence/` 保留命令日誌及 `condition.json`，以及 Isaac 的 `preview-exposures.jsonl`、`hand-triangles.npy`、`physics.jsonl` 和 `sweep-<route_id>.npz`。掃掠檔保存逐格核對用的 `voxel_rotation`、`voxel_half` 與每個樣本的 `voxel_margin_m`。模擬日誌的 `visitor_enter`、`visitor_reach_target` 保留進入與到達時的物理步數及手中心真值。帶訪客手網格的曝光也保留 `physics_step`。物理日誌包括接觸、指尖位置、袋身表面樣點與夾指實測扭矩。共用控制介面的夾指回授提供位置，夾指的速度和 effort 欄位為零。

工作站 SSD 下的 `正式結果/全部原始試次與失敗紀錄.csv` 保留早期各批的條件、停令、接觸、整輪結果與原始 bag 相對路徑。0.180 m 漏停輪列為失敗，連同其他已錄及中斷試次保存。v2 五輪留在 `formal-80-moveit-fixed`，其報告在 `修正後正式結果/`。v3 五輪留在 `formal-80-moveit-fixed-v3`，其報告在 `正式80輪結果/`。v4 正式及補測結果另寫入 `正式80輪最終結果/`。[早期試次與失敗紀錄](https://drive.google.com/file/d/1J54sWZfYWQ9YtvJt5fvozfB_PFYLOnkr/view)

已清理 11 組非正式試跑的 Drive 重複副本，共 141 檔。移除前逐檔與 Thor 原始封存比對 SHA-256。可按 `outputs/isaac-hand-sweep-20261214/非正式試跑Drive清理清冊.json` 查每筆相對路徑及上傳檔的雜湊，SSD 下的副本為 `bundles/drive-cleanup-20261214.json`。

## 判讀方式

- 試驗設定保存 `hand_speed_scale` 與 `arm_speed_scale`。正式結果要求 `hand_approach.timing_verified`，核對來手倍率、非零手中心位移，以及目標到達時間是否落在名義時間至下一個物理步內。報表同時保存模擬時間、實際經過時間，以及手中心首尾直線位移除以模擬時間所得的平均速度。
- `arm_timing` 對照訪客出場前的 `carry_to_shelf` 軌跡和實測回授，保存計畫時長、到觸發點的經過時間、關節速度樣本數、峰值及第 95 百分位。1.5× 批次要求記錄的臂速設定吻合，且實測峰值超過 0.03 rad/s。
- 區內核對第一筆停令引用的 F 相交、原始曝光、命中手框與剩餘路徑版本。比較命中 E 手框在同曝光與 PhysX 真手網格的體積 IoU，並以原掃掠關節樣本的 SHA-256 核對路徑。合格須有重疊證據且在接觸前由實測關節確認停穩。`first_visitor_contact_sample_ns` 記錄第一筆 PhysX 訪客接觸取樣。
- 區外通過要求來手速度核驗通過、搬運段完成、零手部誤停令、零訪客接觸，並有至少一筆 `localized_3d_green_with_motion`。該樣本需同時有新鮮 E、F 判定分離、綠燈與關節實測運動，且 F 引用的原始曝光中，E 手框與 Isaac 手網格的體積 IoU 大於零。雙 RGB 觀測延遲引發的保護暫停記入 `observation_gap_holds` 與 `observation_note`。其餘手部判準滿足時，這類暫停保留區外通過。複核表分別列出手部判準與整輪取放退回，兩項通過才計為整輪成功。[量測程式](isaac_hand_evidence.py) · [離線複核程式](review_isaac_hand_trials.py)
- `exclusive_2d` 逐鏡統計健康相機配對中只有一鏡偵測到手且缺少新鮮 3D 的記錄。`green_with_motion` 與區外 3D 清場樣本都用下節的命令及回授條件核對運動。報表保留整輪計數與一筆範例。
- 停穩使用 14 個臂關節量測，速度絕對值皆 ≤ 0.03 rad/s 且持續至少 100 ms。自動時序保留模擬深度可見性、辨識接收、首筆新鮮 3D 掃掠檢查、發停令與停穩。首次 RGB 入鏡另以原始曝光複核。停穩間隙使用時間最接近的手網格，並保留網格與停穩的時間差。
- 手框與網格在 12.5 mm 體素網格比較體積 IoU 和手部覆蓋率。包裝框以新鮮視覺觀測對照鄰近時刻的 Isaac 袋身表面，報告中心誤差及框的各軸漏包與外擴。夾取與避碰是否可用仍要將誤差與抓取容許差、實際淨空比較。

各輪原始 bag、`metrics.json` 和各批 runner 產生的 `trial-results.csv` 依來源版本封存。複核程式讀取 runner 表和各輪的 `metrics.json`，將現行判準輸出至另一份 CSV。[原臂速 1× 複核表](https://drive.google.com/file/d/1czox-94TZuJDh_kklWeBAlyczDkhMfnQ/view)

```bash
archive=/path/to/formal-80-carry15
python3 research/field_reliability/review_isaac_hand_trials.py \
  "$archive" "$archive/trial-results-reviewed.csv"
```

可加上 `--annotations /path/to/review-annotations.json`。此 JSON 以試次 ID 為鍵，`failure_reason` 填入未成功試次經稽核的失敗原因，`observation` 加入觀測註記。判分仍使用各輪原始量測。

### v4 正式報告

報告程式按正式排程讀取各輪，輸出 `all-attempts.csv` 和 `study-summary.md`。逐輪表保留原始 bag 路徑、TCP 觸發、來手物理步數、路線驗證、同曝光 F 停令與命中框 IoU、停穩距離、各段延遲與失敗原因。區外另記兩鏡同一曝光配對各有手框、E 框與真手相交、F 判定區外及綠燈移動同時成立的樣本。[介入實驗報告程式](isaac_intervention_study.py)

- **整輪取放成功率**以所有正式嘗試和補測為分母，包括伸手前中止。整輪成功須同時符合手部判準與取袋、上架、退回。
- **手部介入通過率**以各組前 10 次有獨立 Isaac `visitor_enter` 證據且倍率相符的試次為分母。來手後的定位、判定、停穩或接觸失敗保留在分母。來手證據不足的缺額在正式 80 次排完後以同版同條件補測。雙 RGB 觀測暫停另列註記。

```bash
archives=/path/to/workstation-ssd/OpenArm-Isaac-20261214
formal="$archives/formal-80-moveit-fixed-v4"
supplement="$archives/formal-80-moveit-fixed-v4-supplements"
output="$archives/正式80輪最終結果"
python3 research/field_reliability/isaac_intervention_study.py "$formal" \
  --supplement "$supplement" --output "$output"
```

要錄製補測，在正式 80 筆都收尾後，以正式封存記錄的程式、模型與設定執行同一指令，加入 `--fill --site "$site" --scratch "$scratch/moveit-fixed-v4-supplements"`。程式會核對 `formal-provenance.json` 後才啟動補測，補測原始資料留在獨立封存目錄。

袋框報告另輸出 `pouch-geometry.csv` 與 `pouch-geometry-report.md`。以相差最多 65 ms 的 PhysX 袋面為真值，分階段列出袋框中心誤差與框局部各軸的漏包、多包量。以 4 mm 的落座公差、獨立夾取點誤差與近層板淨空共同判讀抓取和避碰的適用範圍。

### 原始 RGB 入鏡複核

從原始胸鏡及腕鏡曝光逐幀確認同一隻訪客手，記錄最後一張確定手未入鏡、第一張可辨認手部、第一筆匹配辨識的曝光時戳及接收時間。若第一張可查影格已有手，入鏡時刻標記為左設限，已知它早於該影格。區右試次已發現手在介入前可見的例子。最早可查時戳、未觀測前段、缺幀或辨識丟失的區間另列人工註記。以入鏡為起點的延遲只統計可界定起點的試次，仍保留可核對的辨識至 E/F、停令及停穩時序。手部和整輪判準沿用正式評分。

v2 的 `修正後正式結果/RGB延遲複核/` 保留 `review-rgb-onset.py`、各鏡曝光清單、索引圖和人工 `rgb-review-index.csv`。可用 `review-rgb-onset.py <trial> <review-dir>/<trial-id>` 取出單輪原始影格，依索引記錄最後未見、首見及首次匹配的影格。再以 `summarize-reviewed-rgb.py <review-dir> <cohort-archive>` 產生 `逐輪複核延遲.csv` 和 `RGB複核延遲報告.md`。v4 的人工複核在 `正式80輪最終結果/RGB延遲複核/` 另存，原始取樣與自動深度可見性時戳各自保留。

## 影片狀態與運動證據

`/cod_grasp/hand_stop` 的 Bool 記錄手部停令狀態。區內的幾何停臂由 `/cod_grasp/experiment` 的 `stop` 核對，將停令的原始曝光、命中格及路線與同輪 `hand_sweep` 配對。工作站的 `grasp_test.py` 透過同一 topic 發布 `motion_state` JSON 事件，含 `phase`、`stamp_ns` 與 `state`，並同步寫入 `evidence/app.log`。RViz 綠燈表示手部守衛清場。軌跡等待、規劃和重驗用琥珀色標記。

| `motion_state.state` | 控制狀態 | 影片標示 |
|---|---|---|
| `tracking_hold` | 軌跡追蹤落後、漂移或命令窗到期，等待已送出的煞停尾段完成 | `TRACKING HOLD` |
| `rgb_hold` | 雙 RGB 配對延遲或失步，等待新鮮觀測及淨空 | `RGB HOLD` |
| `planning` | 搬運 `transfer` 正由 MoveIt 規劃 | `MOVEIT PLANNING` |
| `rechecking` | 停等後重新查核量測姿勢與剩餘路徑 | `ROUTE RECHECK` |
| `issued` | 工作站控制程式已成功送出新軌跡的第一個命令窗 | 依命令與量測顯示運動或低動作 |

五窗重播以手部 Bool 為優先。手部停令有效時，先顯示 `HAND STOP / BRAKING`，直到 14 個臂關節的有限速度都不超過 0.03 rad/s、持續至少 100 ms 且回授間隔不超過 45 ms，才顯示 `HAND STOP / HELD`。在送行時段，`MOVING` 需要 `/robot_joint_commands` 與 `/joint_states` 在最近 200 ms 皆有連續資料，並在同一關節量得同向、各至少 0.001 rad 的變化。資料不足顯示 `NO MOTION DATA`。試驗的區外綠燈續行另外要求 `issued`、手部 Bool 為 false、綠燈及新鮮速度回授大於 0.03 rad/s，且同向位移出現在右臂搬運關節。早期錄影以保存的追蹤、相機等待、規劃耗時與重驗日誌對齊影片。[影片及運動驗證程式](isaac_hand_evidence.py)

## 重跑與影片

在已準備 ROS 2 Humble、Isaac Sim 4.5.0、Thor 權重、X9 素材和 RViz 的工作站，從實驗程式所在的 checkout 執行。設定 `site` 為含既有 X9 與手模型資產的工作區，`scratch` 為可寫的試驗目錄，`archives` 指向工作站 SSD 上的封存根目錄。影片擷取使用 X11 的 `xwininfo`、`xprop` 和 FFmpeg。離線判讀使用 `zstd`、OpenCV 與 Trimesh。[X9 資產與安裝](../../hardware/retail_grasp/sim3d/X9.md)

```bash
source /opt/ros/humble/setup.bash
site=/path/to/site-workspace
scratch=/path/to/local-trial-directory
archives=/path/to/archive-root
pilot="$archives/pickup-check-moveit-fixed-v4"
archive="$archives/formal-80-moveit-fixed-v4"
runner=research/field_reliability/run_isaac_hand_trials.py
python3 "$runner" pilot --only left-inside \
  --scratch "$scratch/pickup-check-moveit-fixed-v4" --archive "$pilot" --site "$site" \
  --trigger-x-m .140 --arm-speed-scale 1.5
```

先查核供料試跑的 `feed_supplied` 事件、訪客觸發和搬運倍率回授，再跑正式首兩輪。供料試跑獨立封存。

```bash
python3 "$runner" formal \
  --scratch "$scratch/formal-80-moveit-fixed-v4" --archive "$archive" --site "$site" --trigger-x-m .140 \
  --arm-speed-scale 1.5 --first-pair-only
```

先核對首輪左區內來手 2× 的接觸前停穩、第二輪左區外來手 1× 的定位與通行，以及兩輪的臂速回授和 bag。驗收後用同一封存路徑與來源版本移除 `--first-pair-only` 重跑指令。runner 讀取已封存的前兩輪，自第 3 輪接續，首兩輪計入 80 輪。

```bash
python3 "$runner" formal \
  --scratch "$scratch/formal-80-moveit-fixed-v4" --archive "$archive" --site "$site" --trigger-x-m .140 \
  --arm-speed-scale 1.5
```

`pilot` 可獨立跑來手 1× 的四個條件，或以 `--only left-inside --video` 跑單輪並擷取五窗。兩種模式都使用 localhost domain 198，試驗目錄與封存目錄必須分開。臂速和觸發門檻需明確傳入。正式封存目錄的 `formal-runtime.patch` 和 `formal-provenance.json` 保存程式差異、commit、臂速、觸發門檻，以及差異、模型、runner 和 analyzer 的 SHA-256。長輪次從圖形工作站以 `systemd-run --user` 啟動獨立服務，並以服務日誌確認試驗與錄製狀態。

要重現第 10 輪起的原生 SQLite 格式，在試驗程序中將 `OPENARM_UNCOMPRESSED_BAG_ARCHIVE` 設為本地封存根目錄，並將 SSD 上的 `.migration/ros2-native-recorder.py` 以 `ros2` 名稱放在 `PATH` 的 ROS 2 CLI 前面。該包裝器為指定封存下的錄製移除檔案壓縮選項。

正式錄製分別為左區內、左區外的來手 1× 收集影片候選。同一類會持續錄製，直到找到具 RViz 錄影、bag 完整、介入與取放退回均達標的試次。區內影片要求 F 停令、量測停穩及零訪客接觸。區外影片要求同曝光定位、F 分離與實測運動，以及兩鏡同一配對皆有 2D 手框的紀錄。區外候選還要求全輪零手部停令及來手期間無軌跡或觀測停等。雙鏡 2D 與同一筆 E 共同定位分開計數。[正式錄製候選篩選](run_isaac_hand_trials.py)

各選一輪並確認側肩、走道與 RViz 的原始錄影，將下方 `trial` 指向該輪，再各自輸出影片。輸出維持原有時間軸，從夾起至退回以 1× 播放，停等照錄，並標示手速、臂速與運動狀態。上方是左肩和 RViz，下方是走道、胸鏡和左腕。2D 方框按同曝光對齊，從 320 × 180 的偵測座標縮放到各自 JPEG 的像素尺寸後再繪製。

```bash
trial="$archive/<trial-id>"
video="$trial/five-pane-demo.mp4"
bag="$trial/bag"
if [ -d "$trial/bag-playback" ]; then
  bag="$trial/bag-playback"
fi
ros2 bag info "$bag"
python3 research/field_reliability/isaac_hand_evidence.py "$bag" "$trial/evidence"
python3 research/field_reliability/isaac_hand_evidence.py "$bag" "$trial/evidence" \
  --video "$video"
```

## 版本與試跑證據

### 外區誤停與占用體素修正

`calibrated-outside/pilot-00-left-outside-normal` 的舊版 F 首停使用手框判交。回看同一曝光的 170 個 E 占用格，沿用同一保護餘量逐格核對時，所有占用格均與掃掠分離。舊大框卻與 `wrist_camera` 的 797 個掃掠樣本和 `carried_pouch` 的 675 個樣本相交。腕鏡在這段搬運固定，首停附近袋體與模擬手網格的真值間距約 42 mm。這筆距離只代表首停附近的姿態，列為外區誤停反例。該輪後續因放袋路徑的層板與持袋碰撞檢查終止。

固定 13 軸檢查漏掉該案例中的 29.48 mm 分離。離線用同一曝光的 170 格及原剩餘的 797 個掃掠樣本執行 15 軸逐格檢查，該誤交集未重現。幾何回歸也涵蓋固定觀察部件、手框空角及旋轉部件。[幾何回歸案例](../../hardware/retail_grasp/test_active_sweep.py)

`confirmed-outside/pilot-00-left-outside-normal` 已使用 15 軸逐格檢查，並完成取放退回。當時逐格確認仍使用帶裕量的 TCP 軸對齊名義袋體包絡，所以區外首停命中 `carried_pouch` 的路徑樣本 3100。來源曝光為 `1797244836096768856`。

新一輪離線重播重用 `confirmed-outside` 左側區外及 `green-trials` 左側區內的 E 觀測，保留 20 mm 手部餘量並採袋體配準姿態。以相鄰樣本的端點角位移估算間隔裕量後，區外判為相交的觀測由 6/27 降至 0/27，已知區內仍有 16/16 判相交。正式版本用 Bernstein 速度凸包上界計算取樣裕量。這組重播只驗證保存畫面中的幾何判定，袋體變形、接觸和閉環停臂仍以正式逐輪的獨立 PhysX 紀錄核對。

### 外部中斷

`verified-outside` 的測試執行器在 `right_approach` 收到 SIGTERM，早於夾取及訪客觸發。當測試節點停止發布 `/cod_grasp/hand_stop` 後，RViz 顯示 `WAITING FOR TEST`。此輪的部分 bag 已完成收尾並封存，記錄 117,716 則訊息，身份為中斷診斷。後續啟動改由獨立的使用者 systemd 服務管理。

採用定向袋體的 `oriented-pouch` 補充試跑在接續正式矩陣前依操作指示中斷。封存的部分 bag 有 36,277 則訊息，缺少 `/cod_grasp/experiment`，列為中斷診斷。

### 單眼 2D 綠燈修正後的區內試跑

這一版的手部 voxel profile、單眼 2D、掃掠與續走相關回歸測試共 61 項通過。修正版右側區內 1× 試跑錄得 66,795 則訊息，各必要 topic 均有資料。整輪有 40 幀左腕單眼 2D 記錄同時顯示綠燈與實測運動。此輪沒有胸鏡單眼 2D 幀，兩鏡各自的模擬驗證須依各自的錄影和計數確認。

右側區內從首次收到手部偵測到首筆新鮮 F 檢查歷時 4.877 秒。首筆停令對應 F 的 3D 相交，判定到停令相隔 0.618 ms。PhysX 的第一筆訪客手碰袋取樣早於停令 2.120 秒，第一筆指爪接觸取樣早於停令 1.612 秒。此輪因夾指開度量測顯示夾持失效而終止，區內判準未通過。

綠燈顏色調整後的左側區內 1× 試跑錄得 106,004 則訊息。整輪有胸鏡 10 幀、左腕 4 幀單眼 2D 同時顯示綠燈與實測運動。首停引用了有效 F 相交，且當輪完成取放退回。PhysX 仍記錄訪客手碰袋，因此區內判準未通過。

### 修正前的診斷資料

首輪具完整實驗記錄的左側區內 1× 試跑完成取放退回。Bag 時長約 303.9 秒，共 107,628 則訊息，包含 29,808 筆關節回授、71 筆實驗事件，且每個必要 topic 均有資料。此輪的 `/tf` 與 `/tf_static` 無訊息，腕鏡位姿以曝光時刻的 FK 計算。

首筆停令的原因是手部已辨識、3D 定位尚未完成。F 的首筆新鮮 3D 相交判定晚於停令 1.610 秒，因此此輪的 F 區內判準未通過。首筆停令發出後 1.022 秒停穩，停穩時手網格與最近指尖的距離為 119.9 mm，配對曝光比停穩早 5.38 ms，模擬未記錄手部與機器人或袋身接觸。

此輪有 27 筆有效 3D 掃掠檢查。27 幀同曝光手框的體積 IoU 中位為 0.213。145 筆袋框對照 Isaac 袋身表面的中心誤差中位為 4.79 mm。這些量測適用於此輪的場景和視角。

先前的區內診斷 bag 有 48 個原始分卷及 `metadata.yaml`，已搬回工作站 SSD 下的 `diagnostics/pilot-reference.ID1b9Kct/bag`。清理清冊以 `Pilot 01 Inside 原始 rosbag2` 保存舊 Drive 副本的雜湊及來源對照，F 細節可查同目錄層級的 `app.log`。

### 舊臂速批次的診斷資料

`formal-80` 原以 OpenArm 1×／0.5× 搬運速度作為變因，依操作指示停跑。左側區內的 0.5× 慢臂完成取放退回，原判準通過且無訪客接觸。左側區外的 1× 正常臂錄到 40 筆有效 F 分離判定及零筆手部停令，期間有一次 RGB 觀測中斷停等，後續因操作接手而中斷。兩輪的 bag 均保留為診斷資料，排除於新的 80 輪統計。

### 來手速度測試與原觸發點查核

`formal-80-hand-speed` 保留上一版來手速度批次的兩筆已結束記錄和一筆中斷記錄。左區內 2× 的伸入時序核對為 64 步，有效 F 停臂後無訪客接觸，回程因夾爪與價牌軌道的路徑碰撞檢查終止。左區外 1× 核對為 128 步，較寬的逐格判定引發不預期的手部停令，後續也因持袋與層板的路徑碰撞檢查終止。第三輪右區外 1× 由操作人員中斷。三輪保留為診斷，排除於下方新版 80 輪統計。

以同一批 75 筆通過相機健康檢查的原始 E 封包和實際剩餘路徑做離線重播。逐格確認改用原始體素尺寸後，左區外 1× 判為相交的觀測由 5/46 降至 0/46。左區內 2× 仍有 29/29 判相交，首筆區內 F 命中也保留。舊區外命中的畫格中，Isaac 真值手網格與名義未來路徑上的所有部件分離，持袋未來掃掠的分離距離下界估為 52.7–54.2 mm。相關回歸測試 136 項通過。這項重播核對固定資料上的判定，正式閉環結果依各輪驗證。[逐格確認的回歸案例](../../hardware/retail_grasp/test_active_sweep.py)

0.180 m 門檻的 80 輪排程於 2026 年 12 月 14 日 19:22（台北時間）啟動，在兩輪落盤後暫停，原資料封存於 `formal-80-visitor-overlap`。區內 2× 輪錄得 F 停令、實測停穩及零訪客接觸，後續放袋因層板及持袋的路徑碰撞檢查終止。該輪和另一筆左區外 1× 保留於全部試次紀錄。

舊門檻有三輪左區外證據符合定位、F 分離及綠燈運動的查核。每筆樣本從對應事件起算的 250 ms 實測關節位移用以確認手臂持續運動。各輪的 2D 來源與後續整輪結果如下。

| 左區外紀錄 | 含同曝光真值定位、F 分離及綠燈持續運動的畫格 | 整輪結果 |
|---|---|---|
| `formal-01-left-outside-hand-1x` | 雙鏡 30 幀 | 放袋時持袋與層板的路徑碰撞檢查終止 |
| `acceptance-03-left-outside-hand-2x` | 胸鏡單眼 29 幀 | 回程時夾爪與價牌導軌的路徑碰撞檢查終止 |
| `acceptance-04-left-outside-hand-1x` | 雙鏡 2 幀、胸鏡單眼 28 幀 | 回程時夾爪與價牌導軌的路徑碰撞檢查終止 |

右區外 `acceptance-02-right-outside-hand-1x` 的腕鏡 2D 有效，但 18 個 E 框與同曝光真值手網格全數分離，列為 3D 定位失敗。

### 區內漏停與提早觸發

0.180 m 的左區內來手 1× 紀錄 `acceptance-05-left-inside-hand-1x` 發生漏停。首筆有效 F 判定顯示分離，未發出手部停令。該曝光的 E 框涵蓋真值手網格 41.2% 的頂點，真值手網格與名義持袋包圍盒在 236 個剩餘路徑樣本相交。訪客出場後 8.3507 秒出現第一筆 PhysX 手袋接觸，最後因實測夾爪開口顯示夾持失效而中止。這輪的原始 bag 與條件保留，並計入全部試次紀錄的失敗。

0.140 m 的 `early-left-inside-hand-1x` 使用相同路線、y/z 觸發窗與訪客動作，來手和 OpenArm 都是 1×。新鮮 E 占用格命中 F 的剩餘持袋掃掠，同一曝光的真值手網格也與未擴張的名義持袋路徑相交。`/cod_grasp/hand_stop` 的首筆 true 在 F 判定後出現，從停令到關節回授停穩共 0.991 秒，停穩時手網格至最近指尖為 165.24 mm，PhysX 的訪客接觸數為零。此輪通過區內停臂判準，後續回程的夾爪與價牌導軌路徑碰撞檢查使整輪失敗。

同門檻的 `early-left-outside-hand-2x` 有 34 筆同曝光 E 定位、F 分離、綠燈且手臂移動的樣本，手部停令及訪客接觸均為零，並完成取放退回。依現行區外判準通過，訪客出現期間的一次相機觀測停等列為註記。

### 原臂速 1× 批次與 Thor 中斷

原正式排程於 2026 年 12 月 14 日 20:26（台北時間）以臂速 1×、`--trigger-x-m .140` 啟動。前四輪的 bag 均錄得必要 topic，原始資料留在 `formal-80-early-trigger`。

第二輪左區外 1× 的 `formal-01-left-outside-hand-1x` 有 117,957 筆原始 bag 訊息，手部停令與訪客接觸均為零，並完成整輪取放退回。雙 RGB 觀測延遲在 20:34:58.789 觸發保護暫停，於 20:35:27.950 重驗通過並決定續走原搬運段（台北時間）。這輪的區外判準和整輪結果均通過，原始 bag 位於 SSD 下的 `formal-80-early-trigger/formal-01-left-outside-hand-1x/bag`。[該輪稽核](https://drive.google.com/file/d/1G0sKYmkkmREKJ4l4HYYjo9_Flozc71Rz/view)

第四輪左區內 1× 的 `formal-01-left-inside-hand-1x` 有效觸發 E/F 停令，訪客接觸為零，關節速度回授未達停穩門檻。稽核區間內右臂第 5 軸的位置變動約 1.61 µrad，回報速度中位數為 0.0633 rad/s。runner 的 13 分鐘單輪上限觸發收尾，原日誌記為 `operator interrupted the test`。此輪依稽核列為停穩未確認、逾時失敗。

Thor 主機於 21:08:42 重新啟動後回報 `GPU Recovery Action Reset`，主機 `cuInit` 回傳 100，容器內 CUDA 無法使用。第 5 輪右區內來手 1× 和已中斷的第 6 輪左區外來手 2× 原始 bag 均缺 `/cod_grasp/cloud`，第 6 輪也缺 `/cod_grasp/experiment`。兩筆依原條件保留在 `formal-80-early-trigger` 作為推論中斷紀錄。

原臂速的準備封存 `formal-80-visible-scene` 以相對連結保留前四輪，並在 `trial-source-provenance.json` 保存其來源、runtime 與模型指紋。前四輪結果和兩個推論中斷嘗試均歸在原臂速批次。

### 原多段加速 1.5× 批次

Thor 於 21:40:49（台北時間）重啟，並在容器內成功建立 Torch CUDA 張量。21:45 啟動的 `formal-80-arm15` 將 1.5× 用於取袋進場在內的多段示教移動。該批留有八輪已判讀資料及第九輪的中斷紀錄。首輪分析器修正後沿用原始 bag 重算，錄製及重算版本均保存在本機同批目錄。

三輪在取袋時的 TCP 位置偏差為 5.31–5.96 mm，超過 Isaac 供袋所需的 4 mm 門檻。三輪皆無 `feed_supplied` 事件，空夾後因未量得持續接觸而在抬升前中止。原多段加速的八輪及中斷輪保留原結果，供後續分析。[Isaac 供袋觸發](../../hardware/retail_grasp/sim3d/grasp_device.py)

### 原搬運段 1.5× 批次

正式資料從 `formal-80-carry15` 的第一輪起計，沿用 x = 0.140 m 與來手 1×／2×。單獨封存的 `pickup-check-carry15` 左區內來手 1× 試跑通過供料、訪客觸發和臂速核對，後續回待機位時因腕鏡與相鄰貨鉤的路徑碰撞檢查終止。

| 正式輪次 | 手部判準 | 整輪取放退回 |
|---|---|---|
| 1，左區內來手 2× | 通過。F 停令後實測停穩，訪客接觸為零，停穩時手至最近指尖為 159.76 mm | 通過 |
| 2，左區外來手 1× | 通過。6 幀同曝光 E 手框與真值相交，F 分離且綠燈時手臂在動。手部停令與訪客接觸均為零，一次獨立雙 RGB 觀測延遲列為註記 | 失敗。放袋時持袋與層板的路徑碰撞檢查中止 |

前兩輪手部複核保存在本機封存的 `first-pair-qualification.json`。原 runner 的 `trial-results.csv` 保留舊判讀，正式統計採用複核表的手部判準及整輪結果。

原批次在第 12 輪完成後暫停，當時已錄 12 輪，整輪取放退回和手部判準均通過的有 2 輪。依本機封存的 `trial-results.csv` 和 SSD 下的 `正式結果/人工複核註記.json` 可重跑全部 12 輪複核。第 9 輪依恢復後的資料判為訪客先接觸、後發出手部停令。

### v2 正式前五輪

v2 的 `formal-80-moveit-fixed` 保留五輪原始 bag，手部判準通過 3 輪，整輪取放及手部判準均通過 2 輪。第 4 輪左區內來手 1× 在接觸前停穩，完成放袋與退爪。首次 `finish_seam` 建立左臂回程時，一般 RRT 回傳的四條路徑都在細查時因 `shelf/wrist_camera` 相交被拒絕，整輪因此中止。第 5 輪收尾關袋後暫停。這五輪及原搬運段 1.5× 的 12 輪均以原條件封存，各自保留原結果。

第 2 輪左區外來手 1× 的未剪接五窗影片保存在 SSD 的 `修正後正式結果/OpenArm 正式實驗取放退回未剪接.mp4`。對照同目錄的 `影片來源與時間對照.json`，約 52.5 秒可查看首筆雙鏡辨手、E 定位及 F 分離且綠燈移動的證據，107.2 秒進入開爪放袋，163.1 秒完成退回。

### v3 正式前五輪

v3 的 `formal-80-moveit-fixed-v3` 五輪原始 bag 均保留。第 4 輪左區內來手 1× 通過手部判準，且完成放袋、退爪、首次細解析度回程規劃及右臂退回。左臂 `natural_rest` 首跨發出後，後續曲線在驗碰遭 `price_rail/wrist_camera` 與 `shelf/wrist_camera` 拒絕。重規劃回報 3,554 次檢查成功，轉成指令曲線後仍因 `shelf/wrist_camera` 相交終止。原始 bag、`evidence/app.log` 與關節回授留在第 4 輪封存。

v3 第 2 輪左區外來手 1× 的完整五窗影片留在 `正式80輪結果/OpenArm 正式80輪取放退回未剪接.mp4`。同目錄的 `影片來源與時間對照.json` 保存來源輪次、影片雜湊及階段時戳。v4 另從新版完成試次生成影片，正式統計採用 v4 正式封存及其補測。

### MoveIt 放袋與回程修正

`release_on_shelf` 在 MoveIt 驗證過的實測臂位只開夾指，清除推袋補償，並在放袋位姿或安全場景版本失效時重新確認放袋。v3 的 `check_return` 在取放預檢與 `finish_seam` 建立右、左臂空爪的原回程。直線、X9 參考路點、左肩繞行、OMPL 路徑與捷徑一律以關節絕對位移總和至多 0.003 rad 取樣驗碰。OMPL 使用 `RRTConnectFine`，`longest_valid_segment_fraction` 為 0.0004。規劃保留原場景的袋體、貨架與腕鏡碰撞模型。最終曲線送出前驗碰，若被拒絕則從實測關節送一次 `connect(return_replan=true)` 重接原待機目標，新曲線重驗失敗時回報中止。[放袋與回程資料流](../../hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) · [規劃設定](../../hardware/retail_grasp/single/planning.launch.py)

工作站 SSD 下的 `MoveIt 修正驗證/` 保留離線重播。以相同舊放袋場景、持袋模型與碰撞矩陣比較三筆舊 `release_on_shelf` 曲線，各拒絕 17/106、27/106、23/106 個樣點。固定實測臂位只張爪的三筆曲線各有 106/106 樣點通過。`return-wrist-recorded-replay.json` 用實錄重現右指與 `price_rail` 的舊回程衝突，起點通過狀態檢查，重接路徑的 347/347 樣點通過。對應回歸測試 260 項通過。

v2 另取舊正式左區外來手 2×、v1 試跑左區內來手 1× 的兩筆回程起姿。原曲線在兩筆均重現右指與 `price_rail` 的碰撞。每筆重規劃四次，八條新曲線均通過驗碰，每條檢查 357–560 個樣點。起姿、原曲線、重接路徑與逐次檢查數保存在 `return-wrist-fine-archived-original.json`、`return-wrist-fine-archived-stop-and-resume.json` 和對應的規劃工作程序日誌。

重跑放袋離線重播時，`archived_checkout` 使用 `formal-provenance.json` 記錄的 commit 和程式差異，輸出指向另一個目錄。

```bash
archives=/path/to/workstation-ssd/OpenArm-Isaac-20261214
archived_checkout=/path/to/checkout-matching-formal-provenance
replay_output=/path/to/new-replay-results
python3 "$archives/MoveIt 修正驗證/moveit_release_probe.py" \
  --checkout "$archived_checkout" --archive "$archives/formal-80-carry15" \
  --output "$replay_output/moveit-release-recorded-replay.json"
```

在同版 v2 checkout 執行下列指令可重跑兩筆回程。腳本用各輪保存的場景和已放袋框重建 `finish_seam`，從紀錄起姿送出 `connect` 和 `validate`。每次使用新標籤將結果另存於同一 SSD 的 `MoveIt 修正驗證/`。

```bash
source /opt/ros/humble/setup.bash
archives=/path/to/workstation-ssd/OpenArm-Isaac-20261214
export PYTHONPATH="$PWD/hardware/retail_grasp:$PWD/research/field_reliability${PYTHONPATH:+:$PYTHONPATH}"
probe="$archives/MoveIt 修正驗證/replay-return-price-rail-fine.py"
tag="$(date +%Y%m%d-%H%M%S)"
python3 "$probe" --fine --repeat 4 --tag "recheck-original-$tag" \
  --trial "$archives/formal-80-carry15/formal-01-left-outside-hand-2x"
python3 "$probe" --fine --repeat 4 --tag "recheck-stop-and-resume-$tag" \
  --trial "$archives/moveit-fix-isaac-validation/pilot-moveit-03-left-inside-hand-1x"
```

v1 試跑在 `moveit-fix-isaac-validation`。其中左區外來手 1× 錄得 99,063 筆 bag 訊息，手部判準與整輪取放均通過。v2 試跑在 `moveit-fix-isaac-refined`，兩輪均完成取放及退回，沒有訪客接觸或 MoveIt 終止。左區內來手 1× 錄得 98,469 筆 bag 訊息，觸發停令的 E 手框體積 IoU 為 0.244，停穩時真手距最近指尖 155.7 mm。左區外來手 2× 錄得 110,653 筆 bag 訊息，有兩次來自雙鏡手框的有效 E/F 定位，同一時段綠燈且關節回授持續移動，手部停令為零。當輪曾因雙鏡觀測延遲保護暫停一次，列入註記。v2 執行 270 項相關回歸測試。

另用 v2 第 4 輪退爪到位的實測關節、鄰近關節回授和兩個候選有向袋框，獨立比較 v2 與 v3 的首次 `finish_seam` 規劃。兩版使用相同的回放輸入及碰撞資料。v2 的一般 RRT 回傳 26 條候選，10 條在後續驗碰被拒絕。v3 的 `RRTConnectFine` 回傳 16 條，後續驗碰拒絕 0 條。含重試時，兩版均有 16/16 筆回播取得雙臂路徑並通過最終曲線驗證。這組對照反映記錄起姿與指定袋框的重播結果，實際 v2 第 4 輪的四次拒絕則由當輪日誌佐證。實輪精確的 `finish_seam` 袋框未落盤，兩個袋框依釋放登錄與前一筆合格雙鏡觀測重建。`finish-seam-left-return-v2.json`、`finish-seam-left-return-v3.json` 及各自的 `-nearby.json` 保存輸入雜湊、規劃嘗試及驗證結果。

下列指令用於兩版的退爪起姿與鄰近關節回放。分別將 `checkout` 設成 JSON 來源 SHA 對應的 v2 或 v3 checkout，使用新標籤另存輸出。

```bash
source /opt/ros/humble/setup.bash
archives=/path/to/workstation-ssd/OpenArm-Isaac-20261214
checkout=/path/to/checkout-matching-replay-source
probe="$archives/MoveIt 修正驗證/replay-finish-seam-left-return.py"
trial="$archives/formal-80-moveit-fixed/formal-01-left-inside-hand-1x"
tag="$(date +%Y%m%d-%H%M%S)"
python3 "$probe" --checkout "$checkout" --trial "$trial" --repeat 4 --tag "main-$tag"
python3 "$probe" --checkout "$checkout" --trial "$trial" --neighbor-sweep \
  --repeat 2 --tag "nearby-$tag"
```

v3 已通過 271 項回歸測試。`moveit-fix-isaac-initial-return` 的三輪都完成取袋、上架及退回，訪客接觸為零。兩輪左區內來手 1× 在接觸前停穩，停穩時真手至最近指尖為 157.26 和 155.54 mm，bag 分別有 104,104 和 113,397 筆訊息。左區外來手 2× 有 26 筆同曝光雙鏡辨識、E 定位且 F 分離的綠燈移動紀錄，手部停令與雙鏡觀測保護暫停均為零，bag 有 106,567 筆訊息。三輪各有 18 個非空 topic，所有原生 SQLite 分卷已核對完整性與訊息數。

#### v4 左臂回程指令曲線

`natural_rest` 以實測雙臂姿勢為起點，從原規劃的左臂路點一次建立完整的下發 `Profile`，清除逐點關節補償。右臂以實測姿勢納入驗碰並保持，該段只送左臂指令。左臂驗碰被拒後，先確認現有停持持續符合控制器的停穩條件 0.25 秒，再從實測姿勢發起重規劃。安全停等後接續也使用 `RRTConnectFine`。每輪的 `evidence/app.log` 保存 `return_plan_requested`、`return_plan_accepted` 與 `return_profile_rejected`，依序記錄規劃輸入、實際回傳路點，以及被拒曲線的起點、目標、補償與原因。[回程指令產生](../../hardware/retail_grasp/motion.py) · [停穩與規劃紀錄](../../hardware/retail_grasp/active/session.py)

從 v3 第 4 輪原始紀錄重建實際送出的左臂第一跨，曲線長 4.506009623 秒，驗碰 162 個樣點，與紀錄的 24 個 FK 點一致。用原回授重算舊 `EndpointCorrection` 時，左 J6、J7 各達 +0.020 rad。重規劃起始附近的左 J7 回授速度約 0.698 rad/s，到重試時位置相差 0.04631 rad。

用同六條候選路點、兩個已記錄的起姿比較曲線。零補償的完整 `Profile` 通過 12/12 組，共 7,635 個樣點。加入舊補償後，首跨有 2/12 組因 `price_rail/wrist_camera` 被拒，來自同一候選路點的兩個起姿。原試次兩條被拒的曲線只留拒絕紀錄，原 `shelf/wrist_camera` 相交仍缺精確曲線證據。`MoveIt 修正驗證/` 的 `natural-rest-profile-v3.json`、`natural-rest-profile-v4.json` 和對應規劃日誌保存這組比較。

用相同候選重跑時，`checkout` 指向上列 JSON 來源 SHA 對應的版本，並以新標籤另存結果。

```bash
source /opt/ros/humble/setup.bash
archives=/path/to/workstation-ssd/OpenArm-Isaac-20261214
checkout=/path/to/checkout-matching-replay-source
probe="$archives/MoveIt 修正驗證/replay-natural-rest-profile.py"
candidates="$archives/MoveIt 修正驗證/natural-rest-profile-v3.json"
trial="$archives/formal-80-moveit-fixed-v3/formal-01-left-inside-hand-1x"
tag="$(date +%Y%m%d-%H%M%S)"
python3 "$probe" --checkout "$checkout" --trial "$trial" \
  --candidates-from "$candidates" --tag "recheck-$tag"
```

v4 已通過 272 項回歸測試。`moveit-fix-isaac-executed-return` 三輪完成取袋、上架、退回，訪客接觸為零。兩輪左區內來手 1× 在接觸前停穩，最近指尖距真手 155.67 與 152.61 mm。左區外來手 2× 有 10 筆同曝光雙鏡辨識、E 定位和 F 分離的綠燈移動紀錄，手部停令為零。三輪左臂整段回程分別通過 598、1,004、649 個樣點的驗碰。第二輪有一條待送的右臂曲線被價牌軌檢查拒絕，從實測關節重規劃後完成退回。原始 bag 分別有 106,733、112,830、108,563 筆訊息，三輪各 18 個非空 topic，所有原生 SQLite 分卷已核對完整性及訊息數。

### 兩種影片情境補錄與複核

兩段獨立補錄均保存完整取袋、上架與退回。區外原判讀有 31 筆同曝光 E 定位、F 分離及運動，加入連續命令與量測的驗證後有 25 筆。雙鏡同配對 2D 偵測共 3 筆，同一筆雙鏡 E 共同定位的分離運動樣本為 0 筆。手部停令及觀測等待均為零。區內的 F 停令命中持袋掃掠，從手部停令至實測停穩為 1,509.18 ms，訪客接觸為零。

原正式第 15 輪的狀態複核顯示，T+54.437 s 進入軌跡追蹤等待，T+54.721 s 起等待雙 RGB。T+68.815 s 開始重驗路徑，至 T+69.989 s 才再次量得右臂命令變化。相機等待至重驗共 14.094 s，等待期間右臂目標固定，全輪手部停令為零。

補錄影片、原始資料和事後稽核存放於本機 SSD。兩段補錄各自列證，正式 80 次的分母依原排程計算，事後複核沿用原試次識別碼。這批狀態、錄影及掃掠篩選更新通過 195 項回歸測試。
