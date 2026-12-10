# Temporal 幾何與物件實例融合

此研究核對「持袋被重建成障礙」的反例，試驗實例遮罩、雙鏡幾何與既有 RGB Temporal joint head。新增手部路線估計短時速度並檢查時序掃掠，物件圖與一般動作／關係辨識仍為提案。SAM3 與 Temporal 沒有共同 backbone，實機控制驗收未完成。

## 雙鏡搬運正式重跑與恢復計時

此批使用本機 Isaac Sim 4.5、單包 seed 83911、名義三倍運動段，以及同曝光胸鏡／左腕 RGB。私有證據在 `~/.local/state/openarm-readiness/formal-20261207-2131`，[五場評分與檔案雜湊](../../results/object_scene_fusion/dual-rgb-transfer.json)按場次列出。單一種子的 351 次判斷均逾 450 ms，不能把逐筆判斷當成獨立試驗。

| 場景與計時方式 | PROCEED／HOLD | 450 ms 內新鮮觀測 | PhysX 與執行結果 |
|---|---:|---:|---|
| `clear`／original | 64／0 | 0／64 | 單包放置與回程通過，沒有手部接觸 |
| `single-reach`／original | 67／9，共 76 筆 | 0／76 | 單包 PhysX 通過，未記錄手部接觸，不能解讀成實時停臂通過 |
| `reach` 雙手／original | 6／32，共 38 筆 | 0／38 | 手碰左夾爪而失敗，外層 runner 又因執行期間變更出現 exit 127，失敗摘要已在腳本錯誤前寫入 |
| `single-reach`／immediate（post） | 68／17，共 85 筆 | 0／85 | PhysX 通過，兩次停止、兩次恢復，搬運 11.76 模擬秒 |
| `reach` 雙手／original（凍結重跑） | 66／22，共 88 筆 | 0／88 | 完成單包放置及回程，但第二隻手碰到左手掌與手指，整場失敗 |

五場觀測年齡中位約 658／678／676／660／670 ms，若套用 native freshness 則每筆 `live_action` 都為 HOLD。模擬在推論等待時暫停物理步進，影片顯示 simulation time，三倍只套用名義運動段，沒有壁鐘即時性或真機成效結論。原版單手場另有七筆 Isaac PROCEED 在離線原生 Guard 幾何重播得到 latched，表示兩路規則不能當成同一個已驗收閉環。

[isaac.py](../../hardware/retail_grasp/sim3d/isaac.py) 的 `SIM_REBUILD_CLOCK=original|immediate` 只用於 `hand-route`，預設 `immediate`。`original` 保留原 study 的 carry 內迴圈，重建路線後仍可能等舊段計時走完。`immediate` 在替代路線已產生時，讓舊 carry 迴圈於下一個 tick 交回控制，完成該 tick 原有的夾持、追蹤及失敗檢查後，才用新 profile 自己的時計執行。其他 phase、物理計分及失敗條件保留。原版單手樣本的 resume tick 5432 到動作 tick 6372 相隔 940 ticks，約 7.83 模擬秒，修正後同種子單手場第一次恢復到 `max |delta q| > 0.01 rad` 為 0.20 模擬秒，原版為 7.83 秒。這是恢復計時交接的單案例差異，沒有降低模型壁鐘延遲的證據，修正場 85 筆仍全部不符合 freshness。

`sim-tests.log` 記錄 170 項 sim3d CPU 測試通過。[test_carry_clock.py](../../hardware/retail_grasp/sim3d/test_carry_clock.py) 不匯入 Kit，檢查只有 carry 替代路線可中斷舊迴圈、失敗與其他 phase 保留，以及固定迴圈 marker 改動／重複時拒絕。這些測試不代替新計時方式的完整 PhysX 重跑。

### 重跑與封存

先依[模擬素材設定](../../hardware/retail_grasp/sim3d/README.md#重跑)準備既有映像、固定版本場景與 URDF，設定 `OPENARM_SIM_SITE`、`SIM_HAND_RIG`、`SIM_WRIST_MOUNT`、`ACCEPT_EULA=Y`。mount 是模擬剛性相機安裝，沒有實機標定聲稱。請在不再並行編輯的固定 Git checkout 執行，輸出目錄必須尚不存在。

```bash
./research/object_scene_fusion/record_transfer.sh single-reach original "$HOME/.local/state/openarm-readiness/transfer-original-NEW"
./research/object_scene_fusion/record_transfer.sh single-reach immediate "$HOME/.local/state/openarm-readiness/transfer-immediate-NEW"
```

[record_transfer.sh](record_transfer.sh) 也接受 `clear`、`reach`，固定呼叫 `run.sh 3 83911 hand-route`，明確取消 tracking replay 與 strict live-timing override，以免混淆條件。它記錄來源狀態、資產及 runner SHA、映像 ID、exit code，保留原始影片並做完整解碼／幀數核對，最後產生 SHA256SUMS。為避免執行中變更影響後續場次，封存入口從 Git checkout 取得 HEAD，以 `git archive` 凍結已提交的實驗程式及分析器，從輸出資料夾的副本啟動。外部模型、場景與機器人素材仍需另行保存。

[route_audit.py](route_audit.py) 對照 sample JSON／NPZ 的 seq、tick、同曝光 q16、腕鏡 FK 與遮罩，輸出 CSV 及原生 Guard 的離線幾何旁路。其 `1.15 s + semantic service time` 是 standalone watch 延遲的代理，沒有重播完整傳輸與排隊，FK 零殘差只表示同一模型座標鏈一致。`fresh` 另依保存的壁鐘曝光年齡檢查，不會因幾何通過而放寬。

[route_video.py](route_video.py) 逐幀重播完整 15 fps 原片，附該決策原始雙鏡遮罩、點圖與剩餘 TCP 路線，沒有真 RViz runtime。新曝光前只顯示上一筆決策及其年齡，不能當作每張影片影格都重新推論。[transfer_summary.py](transfer_summary.py) 再核對 scenario、seed、決策串流、原片／附註片時長與幀數及輸出 SHA。影片、raw NPZ、模型權重與完整原始紀錄留在私有證據目錄。

```mermaid
flowchart TB
    subgraph Isaac["Local Isaac Sim 4.5 container · no robot IO"]
        Plant["Pinned study / HandGate / original or immediate carry clock"]
        Samples["sample-NNN NPZ + JSON / paired RGB / K / T / q / simulation stamp"]
        Physics["Independent PhysX placement / contacts / raw 15 fps film"]
        Plant --> Samples
        Plant --> Physics
    end
    subgraph WS["Local workstation"]
        Bridge["hand_bridge / HandPipeline · timed route decision"]
        Audit["route_audit · alignment / age / shadow native Guard"]
        Video["route_video · complete offline annotated replay"]
        Summary["transfer_summary · trial metadata / media checks / hashes"]
    end
    subgraph GPU["Owned inference workers · local SAM3 and Thor TemporalPair"]
        Models["Same-exposure masks / RGB pointmaps / temporal memory"]
    end
    subgraph Plan["Local Humble MoveIt container · domain 191"]
        FCL["JSON refine / checked candidate path"]
    end
    Samples -->|"disk sample interface"| Bridge
    Bridge <-->|"RGB stdin / SSH and model receipts"| Models
    Bridge <-->|"JSON request_id / hand envelope boxes"| FCL
    Bridge -->|"action / pending replacement / wall age and live_action"| Plant
    Samples --> Audit
    Bridge -->|"saved masks and decision results"| Audit
    Audit -->|"CSV + JSON / no command authority"| Video
    Physics -->|"original film and scorer output"| Video
    Video --> Summary
    Audit --> Summary
```

下方角色頭、真人及早期成功案例保留為歷史資料，不取代此批失敗、時鐘差異及 0 fresh 的限制。

## 手部角色與時序路線

精選數字、confusion matrix、來源 SHA 與首輪結果見 [hand-route-study.json](../../results/object_scene_fusion/hand-route-study.json)。私有證據在 `~/.local/state/openarm-readiness/hand-route-20261207`。本批依物件角色使用 SAM3 的 `human hand`、`red and black snack bag` 提示，與同一曝光的 Temporal 輸出綁定。一般移動前景不會直接取得動態障礙身分。

`hand-capture` 取得 80 組雙鏡、共 160 張 Isaac RGB。五段 episode 中 0–2 訓練 48 組，3–4 留出 32 組，機器人靜止且第二相機固定，全部來自同一 rig 與 seed 24。獨立 audit instance IDs 僅供訓練／評分。[shared_feature_study.py](shared_feature_study.py) 在凍結的 Temporal MASt3R 72 維特徵上訓練 64 hidden-unit MLP，未使用 SAM3 encoder 作為此 student 的 backbone。

| 留出資料方法／角色 | Precision | Recall |
|---|---:|---:|
| Temporal 特徵 student／hand | 94.10% | 98.52% |
| Temporal 特徵 student／pouch | 89.85% | 97.91% |
| 獨立 SAM3／hand | 99.53% | 96.11% |

分數以兩方法共同可評估的 feature-grid cells 計算，非原生影像完整像素或逐手實例召回。Student 手部 recall 較高而 precision 較低，尚未選入執行路線。這份報告未提供 SAM3 pouch precision／recall，也未驗證跨 rig、跨 seed 或真人泛化。

[hand_bridge](../../hardware/retail_grasp/sim3d/hand_bridge.py) 並行呼叫獨立的 SAM3 image encoder 與 Thor Temporal joint head。SAM3 在同一 image embedding 上搜尋兩個提示，Temporal 提供同曝光 RGB 點圖。最新 runtime 使用 `features="rgbd"`，避免傳輸未使用的 descriptor，模型仍使用既有幾何與時序權重。幾何支持的手部群組經互近關聯估計速度，對齊手與機體／持袋的時間掃掠。無法定位的 silhouette 保留路線投影 veto，HOLD 後須三筆不同曝光通過清場檢查才恢復。

作用範圍是搬運的近端時間窗與袋姿檢查點，並非整個週期或所有物體的避障控制。具可靠速度且停穩時可嘗試 `op=refine`，將手部預測包絡送進 MoveIt／FCL，再檢查新時序路徑。首輪嘗試受到 300 mm primitive 上限拒絕，尚無成功 reroute。新版以精確聯集分塊保留包絡，第 34 筆已到達 FCL 檢查，但目標構型與手部預測區相交，維持暫停。

袋子提示遮罩扣除手部後限制印花 SIFT／PnP。平移修正上限 25 mm，小於 4 mm 不修正，另檢查角度及雙鏡一致性。新版空 pouch 提示允許回到排除人手的印花搜尋，仍須通過 PnP 門檻。離線九張同一袋位、低遮擋留出畫面的 YZ 可見範圍中點誤差中位數由 13.17 降至 1.07 mm，真值來自同曝光獨立 render depth，非命令袋位。這不代表完整三維姿態或真實接觸精度。

```mermaid
flowchart TB
    subgraph LocalIsaac["Local Isaac Sim 4.5 container"]
        Capture["hand-capture or hand-route"]
        RGB["Chest and fixed second RGB · K / camera pose / q / simulation stamp"]
        Capture --> RGB
    end
    subgraph LocalHost["Local workstation"]
        Join["hand_bridge · same-exposure frames"]
        Risk["HandPolicy · association / velocity / timed RobotSweep"]
        Gate["HandGate · near carry and pouch checkpoints"]
        Print["ShelfPrint · masked SIFT / PnP · translation ≤25 mm"]
        Study["shared_feature_study · 72D student · not deployed"]
    end
    subgraph LocalSAM["Owned local SAM3 GPU container"]
        SAM["Shared image embedding · human hand + red and black snack bag"]
    end
    subgraph Thor["Thor Temporal worker container"]
        Temporal["TemporalPair · causal RGB geometry / memory"]
    end
    subgraph LocalPlan["Local Humble MoveIt container · domain 191"]
        FCL["JSON op=refine · hand envelope boxes · FCL"]
    end
    RGB -->|"sample-NNN.npz / RGB / K / T / stamp"| Join
    Join -->|"same RGB over owned worker stdin"| SAM
    Join -->|"same paired RGB over SSH stdin"| Temporal
    SAM -->|"hand and pouch masks"| Risk
    Temporal -->|"supported pointmaps / memory receipt"| Risk
    Risk -->|"HOLD / three clear observations / checked candidate"| Gate
    Risk -->|"experimental timed hand boxes"| FCL
    FCL -->|"candidate trajectory"| Risk
    SAM -->|"pouch mask minus hand"| Print
    Print -->|"bounded pose correction"| Gate
    Gate -->|"simulation action or wait"| Capture
    Capture -.->|"independent audit IDs · train / evaluation only"| Study
```

首輪 `83911-3x-amqCKDnu` 單包 PhysX 1／1 通過，105 筆觀察為 40 HOLD、65 PROCEED，第 46 筆恢復，無 reroute。24 筆含可定位手部，16 筆有速度估計，同時最多定位兩隻模擬手中的一隻。紀錄未見手或手臂接觸，沒有完整雙手召回與實體防護結論。完整回合含冷啟動的 `elapsed_ms` 中位 674.6 ms、P90 697.7 ms。風險時計使用 simulation tick，推論期間物理步進等待，3 倍只套用既有名義運動段，不能當壁鐘即時停止時間。

先前 clear 回合因重複 stamp 中止。修正會實際前進一個物理 tick 再取像。精簡回合 `83911-3x-4SZnG5c7` 單包物理計分通過，40 HOLD、65 PROCEED，無手部與手臂接觸。56 筆有手遮罩仍為 PROCEED。第 46 筆自動續行，袋面印花與 PnP 有兩筆平移修正 4.02、4.35 mm。暖機後回覆時間中位 642.3 ms，未計相機取像及實機煞停。兩隻動畫手仍最多同時定位一隻。[模擬與 CPU 評分重跑](../../hardware/retail_grasp/sim3d/README.md#手部資料與時序路線)沿用既有私有模型／素材，沒有實機 IO。

## 雙鏡感知診斷批次

本批精選數字、模型版本及原始報告 SHA-256 見 [dual-perception-diagnostics.json](../../results/object_scene_fusion/dual-perception-diagnostics.json)。私有證據根目錄為 `~/.local/state/openarm-readiness/dual-control-20261207`。真人固定側鏡／胸鏡測試與校準 Isaac 胸鏡／腕鏡測試各有自己的輸入及標定，不把它們合併成已驗證的雙鏡控制系統。

第六輪 `dual-audit` 已將真正 RGB Temporal joint head 接回雙鏡流程，與官方 MASt3R descriptors／已知姿態三角化及 SAM3 並行。下表的前期雙鏡幾何數字屬於 descriptor 路線，時序 head 的獨立重播另列於下。

[TemporalPair](../../hardware/retail_grasp/sim3d/temporal_pair.py) 在自有 Thor worker 讀取原雙鏡 JPEG、K/T、曝光與 q16，維持 geometry_memory 與 learned_memory。head SHA-256 為 `5cd7d82fd3ae0bc7058c99d88e7f47119803eee22cf3b75305e87ad1f01f5670`。`run.sh` 使用 `OPENARM_TEMPORAL_RGB_HEAD`，預設 `$OPENARM_SIM_SITE/openarm-temporal-mast3r/weights/mast3r_joint_rgb.pt`，不下載或重新訓練。每次成功回覆將 `geometry`、`classes`、`probability`、`evidence`、`K`、`T` 六個 array 存到 `sample-*-temporal.npz`；sample JSON 另存 session、前後 stamp、memory REUSED／RESET 與 head SHA。這些輸出檔不是完整 latent-memory checkpoint。

[temporal_fusion.envelope](../../hardware/retail_grasp/sim3d/temporal_fusion.py) 只在正佔用 voxel 內有本幀校準 foreign cell 中心支持時，union 擴張該量測群組的原碰撞盒，再寫入 `scene.boxes_mm → evaluate`。原量測幾何保留，不增加盒數，推論成 empty 不會刪盒，無支持的預測保留 UNKNOWN。這條接線已影響碰撞資料，coverage／age strict gate 的閉環驗收仍未通過。head 沒有人類類別，人類證據仍由獨立 SAM3 處理。

| Temporal 證據 | 已核對結果與限制 |
|---|---|
| 真 Thor worker smoke | 第 120／121 筆成功，第一筆 RESET、第二筆 REUSED，重複曝光被拒絕。僅將 true_shape 留在 CPU 的修改，與原 runtime 兩筆六個 array 逐值一致，沒有 20 筆等價聲稱 |
| 20 次既有 RGB head 開發序列重播 | 10 recurrent、10 cold，樣本 120–129，相隔約 1.06–2.00 秒，非完整影片或 held-out 驗證。cold 同時清除 geometry_memory 與 learned_memory，不能歸因於單一 decoder |
| 胸鏡可見自由射線上的錯佔用 | recurrent／cold 為 1,404／1,766 次，佔可評估前方 occupied 中心 22.45%／26.81%。這組重播次數少約 20.5%，但兩模式全部 10 張仍有 ghost，遮擋後方仍列 UNKNOWN |
| 誤差與時間 | 每張邊界距離中位數再取中位為 10.96／11.25 mm，recurrent 的逐張 P90 仍約 70–121 mm。同步 decode 區域中位 320.4／300.7 ms，不包含傳輸、排隊與整體控制，不能作速度或安全結論 |
| 真 MoveIt／FCL 消費反例 | 合成 Temporal classes，以第五輪 sample 95 關節做隔離規劃。原盒兩個狀態通過，融合包絡後觸發 `openarm_right_link4/temporal_workspace` collision，證明新盒進入碰撞檢查。這是合成邊界案例，沒有感知精度、strict gate 或動作驗收 |

原始數字與固定評分規則在 `temporal-rgb-head-replay/evaluation/report.json`，預測 hash 鎖定後才讀獨立深度，只評估胸鏡可見範圍。此處的錯佔用與下方 DA3 的 false-free 是不同診斷，沒有因此取得淨空放行。

模擬規劃改由 [plan_service](../../hardware/retail_grasp/sim3d/plan_service.py) 啟動 [SimPlanning](../../hardware/retail_grasp/sim3d/plan_worker.py)。`sim-fixture.json` 固定六個 authored fixture，空初始架若殘留 legacy `reference_pouch` 才查詢並移除。`sim_observation` 綁定 tick／hash／q16、持袋 RGB 來源及已知袋紀錄。`repair_backing` 只允許 carried pouch 與 shelf、backboard 或前一袋支撐面的受限 ACM 配對，`finally` 還原 ACM，foreign 障礙及機體碰撞持續檢查，沒有實體控制入口。

[support_recovery](../../hardware/retail_grasp/sim3d/support_recovery.py) 最多三步、每步不超過 2 mm、總計不超過 6 mm，IK 依 2→1→0.5 mm 回退，誤差須在 0.3 mm／0.2° 內。每步先驗碰，再執行與重新 RGB 觀察，release criterion 維持 3 mm。`plan-fcl-support/report.json` 的真實量測姿態重播仍因 `openarm_right_link7/carried_pouch` HOLD，加入 foreign blocker 也仍 HOLD，不能稱修正成功。

私有尺寸診斷沿用同一個 11 狀態 profile、相同 ACM 與 touch links。原 40×150×200 mm 盒 11／11 碰撞，link7 最大穿透約 1.35 mm；診斷用 20×124×174 與 16×118×168 mm 盒各 11／11 通過。ACM 及世界場景已復原，產品仍使用原保守盒。七段模擬軟袋的 12–16×118×168 mm 尺寸線索尚未完成碰撞形狀資格驗證，不能藉縮盒放行，也不能由此認定第七輪拒絕的唯一原因。

| 實驗 | 已量測結果 | 驗證界線 |
|---|---|---|
| 前版 Local SAM3 單提示 `human hand`、threshold 0.5 | 全部 19 張固定側鏡中，12／12 正例找到任一手、7／7 未見手影像沒有偵測。38 張雙鏡 mask 綁定原 JPEG SHA、相機及曝光。左側處理中位 414.3 ms，雙鏡往返 818.0 ms | 胸鏡沒有完整影像標註，未計入 19 張分數。單提示 QA 確認第 813 幀漏掉夾爪左下方可見手／腕皮膚約 `[450,181,489,226]`，不是完整手部或像素召回。此計時不套用到新版三提示 |
| Thor 官方 MASt3R 24D descriptors，已知相機姿態三角化 | 兩個封存 Isaac 曝光各接受 661／651 個稀疏點。獨立深度評估 659／648 點，Z 誤差中位 5.86／5.21 mm，P90 8.80／9.07 mm | 最大誤差仍為 794.8／923.6 mm。這是通過配對門檻的稀疏點，射線之間及無匹配處仍未知 |
| 原生 dense 輸出與局部配準 | 回傳兩組原始 `288×512×3` 點圖及 confidence，原尺度未核實。另以稀疏公尺點做 Sim(3) 與局部軸向修正，在距支持點 12 native pixels 內的診斷 P90 為 9.35／10.06 mm | 整幅修正後 P90 仍約 666.7／628.0 mm。抽樣右臂路線在工作區有 5,912／5,655 個待觀測頂點，僅 325／297 個受到支持。報告內的 `free` 是診斷欄位，不可當整條路線淨空 |
| `view_pose` 與 RGB placement | 四組 look-at 目標在離線 MoveIt 取得檢查路徑，分別驗 176／144／223／136 個狀態。第四輪以支撐流程及 RGB 背靠距離檢查完成三包 PhysX 計分 | 三包設定仍為 MONITOR，沒有完整人手插入繞行、反應速度或實機驗收，不能把物理計分當成感知避障閉環成功 |

SAM3 使用固定 checkpoint SHA `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`、source commit `5dd401d1c5c1d5c3eedff06d41b77af824517619`。[SemanticPair](../../hardware/retail_grasp/sim3d/semantic.py) 自行擁有本機隔離 Docker worker，沒有呼叫既有 HTTP 模型 session，測試後已移除。MASt3R 使用既有 Thor 映像及 backbone SHA `e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2`，[StereoPair](../../hardware/retail_grasp/sim3d/stereo.py) 的實際 descriptor shape 為 `1×288×512×24`，自有遠端容器及暫存目錄在測試後清理。SAM3、稀疏雙目與 RGB Temporal head 使用獨立 worker，本批沒有新聯合訓練。上述延遲來自小型封存測試，不能當成控制停止時間。

新版固定搜尋 `human hand`、`human arm`、`person`，每個相機只做一次 image embedding，再執行三次文字提示。原 `hand_mask`／boxes／scores 保留 hand-only 意義，新增 `human_mask` 是三種遮罩的精確聯集，任一提示失敗即為不完整觀測並 HOLD。正式 worker 的第 145／813 幀雙鏡四個 view 已實際推論，legacy hand 及各提示／聯集 mask 與原封存結果逐位元相同。38 個 view 的 CPU 回放亦通過，但該回放不是另一次神經推論。

三提示視覺 QA 中，第 813 幀原先漏掉的粗略矩形有 908 個 `person` mask 像素，`human hand`／`human arm` 在此區為零。該矩形不是皮膚真值，不能將 908／1,755 解讀成召回率或宣稱完整人體覆蓋。人類證據優先於機體、持袋與已放物分類。任一相機被 FK 機體遮蔽的三角化點保留 UNKNOWN，不能把錯誤距離畫成橘色外來物或清除占用。

第四輪第 128 筆雙鏡陰影回放後剩餘的 56 個前景點，事後包絡關聯為 49 個落在先前已放袋的 RGB 包絡內、7 個超出持袋名義包絡 0.17–2.24 mm。這是幾何歸因，沒有像素所有權真值。新增 [known_objects](../../hardware/retail_grasp/sim3d/known_objects.py) 以成功的 released RGB fits 登記三包任務 ID、pose、source tick 與兩張 RGB hash。已放袋保留為藍色世界碰撞盒，持袋分類使用 6 mm margin，人類證據仍優先。`after_opening` 在重新觀測前即解除 loaded。

第六輪同時加入 `released_fk_prior`，以先前成功的持袋 RGB 量測及開爪時 FK 暫時保留世界碰撞物，之後由新的 released RGB fit 取代。來源 tick／hash 與預測 pose tick 分開，這個先驗不構成新的放置量測或站穩驗收。head 與 detach prior 在同一輪改動，不能由整輪結果單獨歸因 head。

新的 156 筆事後序列回放已完成，幾何值及兩路 JPEG94 SHA／stamp 與原輸入一致，沒有讀取 GT。第 128 筆前景由 56 降至 0，但仍保留 33 個匿名舊占用盒。第 141 筆解除錯誤 loaded 後不再分類成 payload，前景反而為 134，不能為了少橘點而繼續隱藏已放開的袋子。原有 4 個人類點都保留，人工注入遮罩的優先邏輯亦通過，兩者不等於真人偵測召回。匿名歷史占用尚未轉移到已知物件，問題沒有全數解決。

物件記錄保留的是最後量測，不證明袋子之後沒有移動。此生命週期借用 [MoveIt Humble attach／detach](https://moveit.picknik.ai/humble/doc/examples/planning_scene_ros_api/planning_scene_ros_api_tutorial.html) 的原則，抓持時由機體攜帶，放開後回到世界碰撞幾何，沒有因分類成「我的物體」而刪除碰撞。[nvblox release 5.0 技術文件](https://nvidia-isaac-ros.github.io/v/release-5.0/concepts/scene_reconstruction/nvblox/technical_details.html)則將動態占用隨時間退回 UNKNOWN。此處引用未知空間原則，未部署 nvblox，release 5.0 的概念也不是本工作區 Isaac 4.5／ROS Humble 的部署驗證。

第 128 筆的雙鏡輸入負對照，以原始影像得到 737 個公尺配對點，空白胸鏡或空白腕鏡各為 0。這支持兩路影像參與配對，沒有證明零配對等於淨空。[model_inputs](../../hardware/retail_grasp/sim3d/model_inputs.py) 影像板核對相機、stamp、tick、JPEG SHA 與 worker receipts，經 `/openarm_sim/model_chest`、`/openarm_sim/model_wrist` 顯示。第五輪 X95 動態顯示已觀察到兩個實際輸入，私有 `rviz-run5-replay.mp4` 為 160 秒、1500×950、10 fps。新版 decoder 成功回覆時另顯示 memory REUSED／RESET 與 head SHA，第五輪本身尚未接 head，影像板不構成控制驗收。

`stereo.py` 保留原 JPEG、個別 K、FK 相機姿態與 stamp，已知姿態提供公尺三角化，當前評估深度在推論存檔後才讀取。[dual_depth.register](../../hardware/retail_grasp/sim3d/dual_depth.py) 的支持半徑與殘差是經驗診斷，沒有未見表面的最壞誤差保證。這批數字也不能和前期已放袋面的 20.51 mm PnP 尺度診斷合併成同一指標。

新腕鏡軌跡的 10 張 held-out 樣本仍來自 seed 24，沒有跨 seed 泛化結論。DA3／DensePair 診斷有 7 張通過品質門檻，7 張全部仍出現 raw false-free。即使以評估用機體標籤排除 own 區域，仍有 5／7 張的非機體工作區出現錯誤淨空，最大 245.2 mm。5×5 min-pool 並扣 50 mm 仍未通過，不能以 5–50 mm 邊界把它當淨空感測器，沒有接入放行。

同 10 張影像另做 OpenCV 4.11 CPU 雙向 SGBM，以 MASt3R 配對設定 rectification canvas。有效覆蓋僅 0–11.8%，部分點誤差為毫米量級，仍有 82.3 mm 偏遠離群，另有僅 13 點的樣本中位誤差 189.5 mm。零覆蓋或未匹配區維持未知，這條診斷也沒有控制權限。

一次 DPT shape 錯誤未在相同影像的獨立／並行推論重現。新版每個請求重建 CPU `true_shape` 並檢查實際輸入尺寸，四次實際呼叫成功，原第 22／76 筆的 dense 及 sparse 結果保持相同。完整失敗 traceback 現在會回傳並保存，根因仍未確立，不能宣稱已診斷 CUDA 或 JPEG 問題。

新增接線如下。`dual_world` 產生的占用是候選，`unknown_between_rays=True` 時，既有 `scene_command` 直接拒絕，不能因多次空 mask、成功配對或幾個支持點而授權路線。新增測試涵蓋空／失效遮罩、相機與時戳綁定、重複曝光、接觸人手優先保留、未觀測路線拒絕與失敗 trace。以下接線仍是診斷狀態。

`dual_bridge` 以曝光的 monotonic 時刻累計實際排隊、推論及規劃耗時，沒有以 `now=stamp` 把舊影像當新影像。規劃後再檢查 450 ms 年齡門檻，逾時仍 HOLD，即使 Isaac 物理步進暫停也不凍結觀測年齡。新陰影與放置 guard 測試已分項驗證，整批總檢查另以最終紀錄為準。

```mermaid
flowchart LR
  subgraph LOCAL["Local workstation / experimental diagnostic path"]
    ISAAC["Isaac Sim 4.5 / chest + rigid wrist camera / dual-audit MONITOR"]
    INPUT["Same-exposure JPEG + K + FK camera pose + stamp + JPEG SHA"]
    BRIDGE["sim3d.dual_bridge / exposure identity + real queue, inference and planning age"]
    SAM["Owned local Docker / SAM3 shared embedding / hand + arm + person / partial failure -> HOLD"]
    OCC["dual_world / human priority / both-camera FK shadow -> UNKNOWN / no clearance certificate"]
    FUSION["temporal_fusion / supported positive voxels union measured group boxes / unsupported UNKNOWN"]
    REG["Independent dual_depth.register / archived dense registration diagnostic / not admitted to control"]
    GUARD["active.temporal_control.scene_command / source age and coverage gate"]
    HOLD["unknown_between_rays -> HOLD / no control authorization"]
    MOVEIT["Existing Humble MoveIt / loopback domain 191 / planning only"]
    ADAPTER["sim3d.plan_service -> plan_worker.SimPlanning / six fixtures / RGB-bound context / scoped ACM restored"]
    RGB["Independent rgb_stock / RGB pose + backing-gap guard / no contact claim"]
    REPAIR["support_recovery / at most 3 x 2 mm / fresh RGB after admitted steps / release gate 3 mm"]
    AUDIT["Separate audit-only NPZ / same-tick seven-band boundary / no model or control input"]
    OBJECTS["known_objects / measured RGB or explicit released_fk_prior / source tick and SHA / blue collision boxes"]
    OBS["Independent observer / observe_backing / view_pose -> left IK -> checked connect"]
    PANELS["model_inputs.panels / JPEG SHA + worker receipts / memory REUSED or RESET + head SHA"]
    SAVED["sample-temporal.npz / six output arrays / sample JSON sequence and head SHA"]
    RVIZ["Humble RViz / loopback domain 198-203 / both model inputs"]
    ISAAC --> INPUT --> BRIDGE
    BRIDGE <-->|"Paired JPEG identities / legacy hand_mask + human_mask union"| SAM
    BRIDGE --> OCC
    OCC -->|"Current calibrated foreign centres + original group boxes"| FUSION
    FUSION -->|"scene.boxes_mm / retain original geometry / no extra boxes"| GUARD
    GUARD -->|"Unknown sparse coverage rejected"| HOLD
    GUARD -.->|"Admission requires separately verified coverage / not accepted here"| ADAPTER
    INPUT --> RGB
    ISAAC -->|"Independent post-decision assessment only"| AUDIT
    RGB -->|"RGB support gap + measured right joints / no depth"| REPAIR
    REPAIR <-->|"JSON validate / repair_backing / fixed-current left wrist and observed grip"| ADAPTER
    RGB -->|"after_opening detach prior / later successful released RGB fit"| OBJECTS
    OBJECTS -->|"Keep padded collision geometry / human priority"| OCC
    BRIDGE -->|"Saved source identities and worker receipts"| PANELS
    INPUT -->|"Original model exposure"| PANELS
    PANELS -->|"/openarm_sim/model_chest and /openarm_sim/model_wrist"| RVIZ
    RGB -->|"Bounded look-at request / measured q + calibrated mount"| OBS
    OBS <-->|"JSON request_id / view_pose and connect"| ADAPTER
    ADAPTER <-->|"/get_planning_scene / /apply_planning_scene / /check_state_validity / /plan_kinematic_path"| MOVEIT
  end
  subgraph THOR["Thor / owned Docker and scratch / network none"]
    NET["StereoPair / frozen official MASt3R / 24D reciprocal matches"]
    JOINT["TemporalPair / actual RGB joint head / geometry_memory + learned_memory"]
  end
  BRIDGE <-->|"SSH / source-bound JPEG + K + pose / sparse metric matches and unscaled dense heads"| NET
  BRIDGE <-->|"SSH / paired JPEG + K/T + q16 + stamps / causal sequence state"| JOINT
  JOINT -->|"Validated classes + probability + evidence / only supported positives"| FUSION
  JOINT -->|"geometry, classes, probability, evidence, K, T + sequence metadata"| SAVED
  NET -->|"Candidate geometry / no audit GT depth"| OCC
  NET -.->|"Archived dense heads + sparse metric anchors / offline diagnostic only"| REG
```

Isaac 第二輪 `24-1x-ixiVfJzz` 因浮點端點拒絕，第三輪 `24-1x-ffQLeItt` 倒袋失敗。第四輪 `24-1x-smUteMaU` 三包 PhysX 通過，展差 12.82 mm。第五輪 `24-1x-ln8yOERk` 亦已總核三包物理通過，1,201 組影像、190 筆探測、展差 15.99 mm，最後 live 前景 0、retained 38 盒、known 3 物件，仍為 MONITOR。接回 head 的第六輪 `24-1x-Dh147goI` 失敗，第一包背靠估計 4.5 mm 超過 3 mm。48 筆中有 35 筆成功 head 輸出、28 筆 memory REUSED，未到釋放，不能據此驗證 provisional detach。

第七輪 `24-1x-cSbFnuUm` 也 FAIL。`support-recovery.jsonl` 記錄第一包間隙 5.64 mm，2 mm IK 未達容差後退到 1 mm 候選，但規劃觀測／左臂與指距一致性拒絕，微調沒有執行。後查得碰撞指距綁定用了 2.5 mm drive target，而實測單指關節為 18.09 mm；改用實測指距重播，又獨立顯示 link7／carried pouch collision。52 筆中 42 筆 head 成功、34 筆 REUSED、擴盒群組 0，全部 HOLD，原因為 31 未觀測路線、11 配對不足、10 metric scale，觀測年齡 P50／P90 為 1,250.7／1,873.9 ms。

第八、九輪停在第一包。腕鏡重觀察沿用 `repair_backing` 名稱，誤觸右臂微調的夾持指令檢查。新版用 `observe_backing` 檢查右臂靜止時的左腕視角，實際靠背微調再使用同次曝光的實測指距驗碰並沿用現行夾持指令。3 mm 放袋門檻維持。sim3d 158 項、single 35 項測試通過。

第八輪另外保存同 tick 的七段袋邊界，共 11 筆與實際用於碰撞盒的 RGB／FK 姿態比對。20×124×174 mm 在 7／11 筆漏包，最大外逸 12.35 mm。16×118×168 mm 在 11／11 筆漏包，最大外逸 14.35 mm。原盒也有 1／11 筆外逸 2.35 mm。七段真值只寫到獨立 audit NPZ，供整輪後計算。現行碰撞盒保留原尺寸。第十輪 `24-1x-bmTNivOa` 的 1 mm 微調已進入 FCL，被右腕與持袋盒相交擋下。第一包靠背差 6.34 mm，尚未開爪。第十輪 13 筆獨立量測中，20×124×174 mm 盒在 7 筆漏包，最大外逸 16.02 mm，原盒在 2 筆漏包，最大 6.02 mm。48 筆監看全部 HOLD，29 筆缺路徑覆蓋、7 筆配對不足、12 筆尺度支持不足。觀測年齡中位 1,277.8 ms，48 筆均超過 450 ms。三包人手繞行、牆鐘速度與 sim2real 尚未驗收。

離線實際重跑入口在私有證據內的 `sam3-all-cases/run.py`、`stereo-worker/smoke.py` 與 `dense-register/{probe,coverage}.py`，對應 README 記錄模型與本機素材依賴。先複製到新私有實驗位置並檢查各腳本固定的輸入／輸出路徑，避免覆寫原始紀錄。SAM3 需要既有本機映像及 cache，StereoPair 需要既有 Thor 映像、官方權重及驗證 vendor，這些入口不等於乾淨 checkout 可直接執行的控制命令。Git 僅收精選數字與 SHA 索引，真人照片、weights 與原始 NPZ 留在私有目錄。

Temporal 實際 worker smoke 入口為 `temporal-pair-worker-smoke/run.py`，只重算評分用 `temporal-rgb-head-replay/evaluation/evaluate.py`。兩者依各自已封存輸入與固定權重，重跑前同樣須另設私有輸出位置。API 為 context-managed `TemporalPair.infer([chest, wrist], q16)`，缺少正確 head 檔或 SHA、相機／曝光／關節不符時拒絕。

支撐規劃與尺寸診斷入口為私有 `plan-fcl-support/probe.py`、`dimensions-diagnostic/run.py`，原命令與 source SHA 在各自 `delivery.json`／`reproduction.json`。其 Humble 容器使用 network none、loopback domain 191 與唯讀模型，沒有硬體或 GT 控制入口。

## 已量測與反例

使用官方 [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) 原始碼 `7711e012a30a2402c4eaab637bdb00a521302c91` 與 checkpoint SHA-256 `ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df`。NVIDIA Thor、PyTorch 2.8、BF16，共 13,895,794 個參數。輸入是同一個 Isaac 回合胸鏡第 28／29 筆 RGB，人工提示一個框與兩個正點，尚無自動類別辨識。只有額外合成的人手輪廓有像素真值。

| 試驗與精選證據 | 結果與解讀 |
|---|---|
| [單張推論](../../results/object_scene_fusion/report.json)、[遮擋圖](../../results/object_scene_fusion/image-occlusion.png) | 首張 618.4 ms，第二張 47.4 ms，峰值 CUDA allocated 337.9 MiB。合成人手有 453／6,740 像素併入袋遮罩，佔 6.72%。predicted IoU 是模型信心，沒有袋子真值 IoU |
| [四幀傳播](../../results/object_scene_fusion/video-report.json)、[影片遮擋圖](../../results/object_scene_fusion/video-occlusion.png) | 只在第 28 幀提示 ID 101，後續第 29 幀、合成遮擋、恢復影像保留同 ID。卻吞入 6,509／6,740 個遮擋像素，佔 96.57%，內部區域為 4,864／4,882，佔 99.63%。逐幀 31–82 ms，僅四幀，ID 延續不能證明當幀物件所有權 |
| [遮罩侵蝕](../../results/object_scene_fusion/erosion-report.json) | 7×7 核仍漏入 11 個人手像素，其中 10 個在內部。Temporal 點保留量為原預測遮罩的 89.58%，沒有袋子真值標註 |
| [同曝光融合稽核](../../results/object_scene_fusion/fusion-probe.json)、[程式](fuse_probe.py) | 第 29 筆 706 個前景點中，663 個與袋遮罩及假設的 65 mm 關聯包絡相符，剩 43 個，仍生成一個盒 `[[230,-130,318],[303,-57,429]]` mm。沒有清除所有誤占用或完整任務成功證據 |

單張與影片推論分別用 [edgetam_trial.py](edgetam_trial.py) 與 [edgetam_video.py](edgetam_video.py)，侵蝕稽核用 [mask_erosion.py](mask_erosion.py)。合成及重播幀不能登記成新鮮觀測。另已找到使用者確認的真人介入正例，仍沒有像素真值或人手遮住持袋的完整標註，不能以遮罩直接刪除碰撞證據。啟發式 payload mask 未通過負例，已從預設程式移除，拒絕方案保存在私有證據的 `rejected-payload-mask.patch` 與 `rejected_payload_pixels.py`。

## 真人介入資料

[real-hand-cases.json](../../results/object_scene_fusion/real-hand-cases.json) 固定 19 張歷史左側 RGB，共 12 張可見人手、7 張未見人手。使用者確認 `review.jpg` 中第 406／813 幀是真人伸手搬動夾爪。這兩筆介入在胸鏡不可見，`fixed_left` 是固定側鏡，不能當作腕鏡。兩路曝光相差約 31 ms，`base_from_camera=null`，尚不足以把該側鏡觀測轉成已核實的機體座標障礙。

這是影像層級真人正例，沒有 pixel GT、全工作區淨空標籤或控制驗證。真人可以和夾爪共同移動，因此 co-motion 不能當成物件所有權，也不能自動從障礙證據排除。

固定影像比較已完成。[原始比較](../../results/object_scene_fusion/real-hand-probe.json)保存兩個 profile 的 42 筆輸出，[本輪重跑](../../results/object_scene_fusion/real-hand-search-probe.json)包含三個 profile，各用 19 張側鏡及兩張胸鏡盲區影像，共 63 次推論。本機 CPU、MediaPipe 0.10.21，來源程式及 RGB SHA 均核對。下表時間來自本輪側鏡樣本，沒有包含傳輸、三維融合、MoveIt 或停止執行。

| Profile | 12 張正例中找到任一手 | 7 張未見手影像有偵測 | CPU 中位／P90 ms |
|---|---:|---:|---:|
| `zero_degree` | 7／12 | 0／7 | 17.5／29.6 |
| `existing_augmented_crop` | 10／12 | 0／7 | 159.3／208.4 |
| `all_crops_union` | 10／12 | 0／7 | 277.9／353.2 |

原始比較的前兩個 profile 中位時間為 16.18／189.20 ms，屬另一次執行，不能和本輪拼成相同負載比較，也不能當作安全停止時間。所有 profile 在兩張胸鏡盲區都未找到手。

局部修正為 `HandDetector(crop=True, search_all=True)`。即使整張圖已找到手，也繼續搜尋原有三個裁切區，保留跨裁切框聯集，沒有新增跨裁切 box NMS，原有旋轉內遮罩去重維持。第 813 幀右下方扶夾爪手的框因此找回，第 406 幀兩隻接觸手的框保留。第 340／380 幀仍漏檢。近似接觸區覆蓋旗標及人工複核只能支持這些案例，任一手命中不等於所有手召回，重複或局部框的數量也不等於手數。

交付腳本重跑的原有 42 筆偵測結果與舊試驗一致，計時另列，新增 21 筆與 prototype 的原始候選一致。兩項新回歸測試涵蓋找到第一手後繼續找接觸第二手、保留重疊框及舊預設行為，sim3d 共 10 項通過。模擬 bridge 的 `--hand` 已明確選用完整裁切搜尋，仍只讀胸鏡，`--hoi` 未變。此局部修正沒有接妥雙鏡三維融合，真人 mask 召回及實機驗收仍待完成，真人 PNG 留在私有證據。

## 校準雙目離線探測

[stereo-probe.json](../../results/object_scene_fusion/stereo-probe.json) 與[比較圖](../../results/object_scene_fusion/stereo-probe.png)來自抬腕 Isaac 回合的兩筆曝光，第 22／76 筆。這組使用已知 190.184 mm 胸鏡／腕鏡基線及內外參，與缺少機體外參的真人固定側鏡資料分開。凍結官方 MASt3R 在 Thor 推論，沒有載入新訓練 Temporal 權重；當前評估深度只在推論完成後供獨立計分。

第 76 筆可見的是已放好的袋面。原保存 Temporal 控制尺度下，中位絕對深度誤差為 33.62 mm，加入已知基線的 PnP 尺度診斷後為 20.51 mm，袋面邊界為 34.34→20.99 mm。只將同步胸／腕 RGB 配對並沿用 t0 尺度時，袋面誤差仍為 212.04 mm，改善不能歸功於多一顆相機本身。

整幅尾端誤差未解。第 22 筆全圖 P90 為 494.19→602.91 mm，第 76 筆校準雙目 P90 仍為 635.98 mm。第 22 筆胸鏡看不到持袋，第 76 筆腕鏡另見新持袋背面，這兩筆不能證明同時重建持袋。僅兩個曝光，未驗真人校準雙目或控制部署。重跑契約、來源 hash、預先固定的 PnP 門檻及評估腳本在 `~/.local/state/openarm-readiness/self-filter-20261207/stereo/README.md`，不能以內部重投影門檻通過宣稱毫米級地圖。

## 擬議介面與驗收

下圖虛線為尚未接入控制的設計，真人側鏡資料與雙目探測各自保留獨立分支。Temporal 提供帶尺度與誤差的幾何，EdgeTAM 提供提示實例及遮罩候選。以共同曝光、標定與 FK 關聯後建立物件圖。人手或外來物與袋面重疊時保留未知並另找腕鏡視角，不能只因 ID 或運動相同而判淨空。

```mermaid
flowchart LR
  subgraph INPUT["Archived Isaac inputs / no hardware IO"]
    RGB["Same-exposure chest RGB / seq + stamp + RGB SHA"]
    T0["One t0 depth anchor / intrinsics + camera pose"]
    Q["Exposure-aligned joints / FK"]
  end
  subgraph GEOM["Local workstation or optional Thor Temporal container"]
    TM["Measured pointmap / scale + residual / retained occupancy"]
  end
  subgraph MASK["Thor EdgeTAM trial / network none / BF16"]
    PROMPT["Measured manual box + points / proposed semantic prompts"] --> ET["Measured mask / video instance ID"]
  end
  subgraph REAL["Archived real RGB / independent dataset / no live control"]
    SIDE["Fixed side camera / fixed_left / chest cannot see contact / about 31 ms offset"]
    LABEL["19 image-level cases / user-confirmed contact 406 and 813 / no pixel GT"]
    PROBE["real_hand_probe.py / source + RGB SHA / 21 images x 3 profiles / CPU"]
    CHECKED["Measured any-hand 7, 10, 10 of 12 / misses remain / base extrinsics unknown"]
    SIDE --> LABEL --> PROBE --> CHECKED
  end
  subgraph STEREO["Measured offline stereo probe / independent Isaac inputs"]
    PAIR["Two calibrated chest + wrist exposures / known 190.184 mm baseline"]
    FROZEN["Thor frozen MASt3R / t0 scale vs known-baseline PnP scale"]
    EVAL["Post-inference depth assessment / saved JSON and error maps / no control output"]
    PAIR --> FROZEN --> EVAL
  end
  RGB --> TM
  T0 --> TM
  RGB --> ET
  TM --> AUDIT["Measured fuse_probe.py / same-RGB check / offline only"]
  ET --> AUDIT
  Q --> AUDIT
  TM -.-> OBJ["Proposed object graph / ID + geometry + uncertainty + last seen"]
  ET -.-> OBJ
  Q -.-> OBJ
  HOI["Optional HOI-DETR 2D links / checkpoint not run"] -.-> OBJ
  VETO["Proposed fresh foreign-human veto / unknown on overlap"] -.-> OBJ
  OBJ -.-> RISK["Proposed risk and observer planner / HOLD or alternate wrist view"]
  RISK -.-> PLAN["Existing local Humble MoveIt / JSON request_id / checked geometry"]
```

[ConceptGraphs](https://concept-graphs.github.io/) 可借用物件節點、跨視角關聯與語意邊。原方法輸入已知姿態的 RGB-D 序列，本研究只在 t0 讀深度，後續幾何不確定性須另驗。[HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR) 的手、直接接觸物、工具作用物及二維關聯可作語意候選，本批未跑其即時 checkpoint，二維框及關聯本身不提供三維距離。

下一步用同一組曝光比較 Temporal 原版、單張遮罩關聯、固定 ID 傳播與獨立人手 veto，保持相同規劃器及物理計分。驗收須同報袋子誤占用、外來人手漏留、遮擋後 ID 交換、未知狀態與換視角後恢復，保存每個失敗例。速度或「拿著／放好／遮擋」關係須先有獨立標註。延遲需涵蓋曝光、傳輸、推論、融合、規劃與物理步進，模型時間不能當作停止時間。

## 離線重跑

真人框比較使用[real_hand_probe.py](real_hand_probe.py)，在有 NumPy、OpenCV 及固定 MediaPipe 0.10.21 的本機環境執行。輸出目錄必須尚不存在，`--archive` 可指定搬移後的原始錄影目錄，RGB SHA 仍須一致。腳本保存逐張輸出與私有 overlay，不會連實機，也不應將真人影像加入 Git。

```bash
python3 research/object_scene_fusion/real_hand_probe.py "$HOME/.local/state/openarm-readiness/real-hand-rerun-NEW"
```

從 repo 根目錄執行，需 NumPy／OpenCV、原封存回合、原始遮罩及 V10 mesh。`ASSETS` 指向符合該 URDF 引用的既有資產根目錄。程式核對遮罩的曝光時戳、序號、tick、關節與 RGB SHA；合成／重播時間戳會被拒絕，來源見精選 JSON，沒有 ROS、CAN 或控制器輸出。

```bash
ARCHIVE=/run/user/1004/openarm-integrated/83911-3x-DYWKyxUu
MASKS=/run/user/1004/openarm-edgetam-trial
ASSETS=/path/to/verified/assets
OUT="$HOME/.local/state/openarm-readiness/self-filter-20261207/fusion-probe-rerun.json"
python3 research/object_scene_fusion/fuse_probe.py "$ARCHIVE" "$MASKS" --assets "$ASSETS" --output "$OUT"
```

GPU 腳本沿用 `/trial` Docker 掛載契約，需既有官方模型、已驗證 source／deps 及原始影像。完整命令及來源 hash 在 `~/.local/state/openarm-readiness/self-filter-20261207/edgetam/README.md`，權重及原始資料未納入 Git。[抬腕三包模擬](../../hardware/retail_grasp/sim3d/README.md)仍採 Temporal MONITOR，與此離線稽核分開。

前一批交付的 GPU 腳本已重新在 Thor 執行，7 張遮罩 PNG 雜湊與原始試驗完全一致；見 [delivered-check.json](../../results/object_scene_fusion/delivered-check.json)。當輪 8 項 sim3d、11 項 Temporal 與 1 項曝光綁定測試通過，本輪增加兩項手框回歸後 sim3d 為 10 項。
