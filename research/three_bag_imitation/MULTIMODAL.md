# 重現多模態動作模型

在工作站的 Linux 環境執行。以下流程讀取檔案與 GPU，手臂及兩台 D415 可以保持關閉。兩份學習權重皆以純數值 NPZ 發布。訓練、測試與模擬提案的架構由 [multimodal_policy.py](multimodal_policy.py) 定義。

## 夾住後的視覺伺服

Isaac 的 `--visual-servo` 模擬由人把袋子逐包放在白桌上同一個已登錄的位置，長邊著桌、封口方向固定。右爪依登錄位置接近，以雙側指腹接觸確認夾持。本實驗從持袋開始評估。胸口與固定左側的模擬 D415 提供 RGB 與對齊深度。胸口 temporal MASt3R 從相鄰彩色畫面、當前深度與外參產生兩種輸出。以底座為座標系、公尺為單位的袋子點雲輔助袋身定位。袋子與工位各一份 4×4×4 網格，連同雙機 RGB、關節位置、指位及驅動回授送入示教 ACT 或 RBF，預測八個短期動作。[時序重建](study_temporal.py) · [示教模型與資料切分](../../results/three_bag_imitation/multimodal-training.json)

編碼器提供持袋的大致位置。演算法在兩幅影像中找包裝印花、紅封口或背面輪廓，以相機內外參和有效深度把特徵對到已知尺寸的軟袋。背面缺乏圖案時，已知的進料方向協助判別朝向。若搬運時側封邊暫時被擋，先前兩次量測一致、兩指持續受力且指距穩定時，規劃可以沿用量得的袋寬最多 1.55 秒。無法確認袋寬時，規劃採用較大的持袋碰撞範圍。若在架前自由空間看不清袋面，先前已有持袋相對姿態量測且兩指持續接觸時，可嘗試最多兩個近距離觀測位置。移動前 MoveIt 須確認直線關節路徑可通行。正式放開包裝前須重新量到袋底深度。

控制器用袋身相對指尖的姿態重算手腕，轉腕後再取像修正落架高度。架高與背板位置來自登錄工位。放置後續袋子時，控制器依前一包的實測袋面與兩指的 URDF 碰撞凸包決定張爪寬度。退爪後若仍量到偏航，可從當下看得見的袋角做限幅修正。估姿用一組中心和方向近似會彎曲的袋身。七段袋體的模擬真值另存，供事後比對估姿與上架驗收。實體軟袋的反光、變形與相機外參誤差仍需現場量測。[雙機估姿](visual_pouch.py) · [落架與放手流程](rollout.py)

輕觸的條件只適用於已上架的袋子。右爪擦到前包、後一包靠著前包，這兩類接觸分別記錄。補料前，雙機量到的袋身輪廓若顯示前包仍站在架上，且手爪與前包都已離開收料區，才進入下一包。偏航與排面整齊度另行評分。例如以場景 99317 的同一筆量測重播，第二包偏航 −8.2°、後傾 33.4°，仍符合架上站姿，可以補第三包。操作後續袋子期間，模擬以 30 Hz 檢查前包的傾角、中心高度及中心是否仍在架面範圍內。持續倒下或滑出架面會記為倒落，即使後來又豎起也保留這筆紀錄。對已在正確位置放開、後來被擦動的袋子，驗收還會檢查其最終架面承重與穩定度。提前停留而沒有最終量測的回合，排面標為未驗收。人手、機身與架板碰撞仍有各自的檢查。[前包站姿與上架驗收](shelf_stability.py)

用這些條件重查場景 83911 先前的原始軌跡，第三包張爪與退爪時都擦到第二包。第二包有 2,337 次站姿量測，最大傾角 27.61°，袋身中心最低仍高於架面 72.24 mm，三包在最後十個量測時窗都有架面承重。這次重判通過三包任務和最終排面驗收。另用同款自由軟袋測試倒落判定，輕推後最終傾角 12.13°，仍站在架上。推倒後最終傾角 88.99°，判為倒落。[觀看接觸片段](../../results/three_bag_imitation/shelf-brush.mp4) · [獨立軟袋測試](standing_probe.py) · [回放與量測結果](../../results/three_bag_imitation/visual-servo-study.json)

要重算擦袋的這一回，可在專案根目錄解開同輪物理報告與 5,890 筆姿態紀錄，再執行以下命令。[下載這一回的原始資料](../../results/three_bag_imitation/shelf-brush-trial.zip)

```bash
trial_dir=$(mktemp -d)
unzip -q results/three_bag_imitation/shelf-brush-trial.zip -d "$trial_dir"
python3 research/three_bag_imitation/regrade_shelf_contact.py \
    "$trial_dir/seed-83911.json" "$trial_dir/seed-83911-trace.json"
```

搬運中，若相機仍看見手、影像過期或入口被擋，雙臂先停穩。若只剩小範圍無法確認的舊佔用，且入口可見、範圍連續穩定至少 0.65 秒，規劃器會把這些格子保留為碰撞物。辨認到袋側封邊後，MoveIt 用多個碰撞盒涵蓋較厚的袋身中央、較薄的外緣，以及袋角定位誤差。它一併檢查兩臂外殼、貨架與人手的空間，空手回程則取下持袋模型後再檢查路徑。離線重播中，相機殘留 271 個未確認體素的一段路徑通過 580 次狀態檢查。另一段因終點被擋而停留。在受控的路中阻擋案例，MoveIt 檢查 2,166 個狀態後找到一條平滑繞道。實際人員與手臂共域時的偵測涵蓋與停止距離尚未驗證。[觀測條件](stocking_watch.py) · [袋身碰撞形狀](pouch_envelope.py) · [MoveIt 碰撞場景](stocking_scene.py)

方法設計參考 ReKep 以可觀測的物體關係作為分階段控制目標，以及 Diffusion Policy 依新觀測反覆產生短期動作序列的做法。此次以已知包裝特徵和幾何計算目標，短期動作由既有 ACT／RBF 權重產生。[ReKep 原作者說明](https://rekep-robot.github.io/) · [Diffusion Policy 原作者說明](https://diffusion-policy.cs.columbia.edu/)

**完整影片**由下方工作站的模擬啟動器錄製，使用 ACT 和回歸場景 83911，關閉獨立人手觀測器，保留雙機袋身估姿、temporal MASt3R 與 MoveIt。三包都放妥，手臂回到起點。每包放開時的單指張開量依序為 40.00、39.68、24.73 mm。這一回沒有手指擦前包，依當前袋、動作階段與前袋編號記錄到 23 組袋間接觸，前兩包都保持站立。最終三包的水平偏航角為 −0.10°、−0.51°、−2.11°，中心橫向跨度 17.60 mm，通過整列驗收。影片以原模擬速度播放，全長 190.60 秒，共 2,859 幀。[觀看三包完整影片](../../results/three_bag_imitation/visual-servo.mp4) · [情境、量測與完整驗收](../../results/three_bag_imitation/visual-servo-study.json)

最終比較讓 ACT 和 RBF 在相同的兩組材料條件下各執行一次三包任務。兩組都採用無人力學對照，保留 MoveIt 與雙機袋身估姿。場景 99317 曾用於重播補料判定。這四次執行中，RBF 完成一輪，ACT 完成零輪，三個提前停留的回合均未取得最終排面量測。[逐回報告的 `paired_final_handoff`](../../results/three_bag_imitation/visual-servo-study.json)

| 場景 | ACT | RBF |
| --- | --- | --- |
| 99317 | 放妥兩包。第三包放開前，袋面 RGB-D 可見範圍不足，停在 `brace_before_open`。 | 三包均確認放手並回位，任務與最終排面都通過。 |
| 99623 | 首包抬起時，MoveIt 偵測腕部第七連桿與持袋模型在目標姿勢重疊，停留。 | 同一姿勢出現相同干涉，首包尚未放開。 |

本工作站可在專案根目錄直接執行下列一行。啟動器會尋找已安裝的 V10 USD、示教 URDF、MASt3R 原始碼和權重，再啟動時序推論、雙機人手觀測及隔離的 MoveIt。其他工作站可用下節的 `ISAAC_ROBOT_USD`、`DEMO_URDF`、`MAST3R_ROOT`、`MAST3R_WEIGHTS` 覆寫路徑。預設使用 ACT、`supported` 放置流程與連續搬運時序。命令加上 `--chunk-policy rbf` 可比較多模態 RBF。終端會列出當回合輸出目錄，內有影片、逐包量測與停留原因。[V10 模型路徑](README.md#在工作站重跑) · [MASt3R 環境](#準備視覺模型) · [模擬啟動器](run_visual.sh)

```bash
ACCEPT_EULA=Y research/three_bag_imitation/run_visual.sh --seeds 81223 --video
```

影片中的配置使用原架距與原渲染背景。要重跑這個已知場內無人的力學對照，可在同一啟動器加上 `--empty-scene-physics`，由它開啟雙機袋身估姿並關閉人手觀測器。

```bash
ACCEPT_EULA=Y research/three_bag_imitation/run_visual.sh --empty-scene-physics --seeds 83911 --video
```

要重跑表中的兩組材料，用同一個啟動器對每個模型指定相同的場景編號。

```bash
for policy in act rbf
do
    ACCEPT_EULA=Y research/three_bag_imitation/run_visual.sh \
        --empty-scene-physics --chunk-policy "$policy" --seeds 99317 99623
done
```

持袋錯位測試固定編碼器、貨架目標與相機，比較同一包原本對準、或改變角度和高度後的手腕命令，兩者都以當回合的袋姿真值評分。八種刻意錯位的案例中，相機重算使手腕目標的位置誤差中位數由 6.01 mm 降至 1.52 mm，角度誤差由 10.85° 降至 1.28°。原本對準的一例，固定解的誤差是零，相機重算後為 1.44 mm、1.44°。這九例的 MASt3R 袋子體素都未與印花配對點重合，觀察到的改善來自 RGB-D 重新定位。要重跑，先在另一個終端啟動時序服務，再執行下列指令產生 `visual-pose-bench.json`。[逐案例量測](../../results/three_bag_imitation/visual-servo-study.json) · [固定編碼器的視覺對照](visual_pose_bench.py) · [時序推論服務](#isaac-推論服務)

```bash
STUDY_EXCHANGE="$OPENARM_STUDY_CACHE/exchange" TRIAL_OUTPUT="$(mktemp -d "$HOME/openarm-visual-pose.XXXXXXXX")" ACCEPT_EULA=Y \
    research/three_bag_imitation/simulate.sh --visual-pose-bench --geometry-dir /exchange --seeds 83911
```

## 準備視覺模型

專案附有本次使用的 [thin-chest runtime](../../results/three_bag_imitation/thin-chest-runtime.zip)，內容包含實驗室的時序解碼頭、推論來源、相機設定、關節網格取樣及原授權說明。[來源與權重指紋](../../results/three_bag_imitation/temporal-runtime.json) 記錄每個檔案的 SHA-256。上游 2.6 GiB 的 metric backbone 請依 MASt3R 使用條款個別取得。[上游 checkpoint 與授權](https://github.com/naver/mast3r#checkpoints)

先設定三個環境變數。範例採用專案以外的快取。將第二行改成已取得的 backbone 路徑。已持有下列釘選版本的 MASt3R 原始碼時，可將第三行改成該目錄，直接執行檢查。

```bash
export OPENARM_STUDY_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/openarm-multimodal"
export MAST3R_WEIGHTS=/path/to/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
export MAST3R_ROOT="$OPENARM_STUDY_CACHE/mast3r-python"
```

首次取得原始碼時，可從已知提交匯出受測的 MASt3R 與 DUSt3R 子樹。在新的空目錄執行匯出。

```bash
set -o pipefail
mkdir -p "$OPENARM_STUDY_CACHE"
git clone --filter=blob:none --no-checkout https://github.com/rmurai0610/MASt3R-SLAM.git "$OPENARM_STUDY_CACHE/upstream"
mkdir "$MAST3R_ROOT"
git -C "$OPENARM_STUDY_CACHE/upstream" archive e6f4e3d474fad0e11f561482012be864ba8c3f17:thirdparty/mast3r |
  tar -x -C "$MAST3R_ROOT"
```

受測環境為 Python 3.10、CUDA PyTorch 2.9.0+cu128、torchvision 0.24、NumPy 1.23.5、SciPy 1.15.3、OpenCV 4.11、einops 0.8.1、huggingface-hub 0.34.4。執行時使用上游的 PyTorch RoPE 實作。在專案根目錄驗證環境，同時核對解碼頭、上游 Python 來源和 backbone 指紋。

```bash
python3 research/three_bag_imitation/temporal_env.py check
```

## 從示範訓練與評分

指定保存原始雙機 RGB-D、編碼器和驅動回授的示教目錄。四個完整回合的名稱及影格清單指紋見 [資料切分](../../results/three_bag_imitation/training.json)。三個訓練回合學得動作；第四回合的所有視窗都用於最後評估。每次輸出 0.1–0.8 秒之後的七個右臂關節與一個指位，相對於當下量測位置。手帶示範保存的是跟隨端量測位置。右爪回授是驅動器的單指關節力估計值，單位 N；指腹接觸壓力尚無實測標籤。

```bash
export DEMO_ROOT="$HOME/openarm-demos"
python3 research/three_bag_imitation/temporal_env.py recordings \
  --demos "$DEMO_ROOT" --split results/three_bag_imitation/training.json \
  --survey hardware/hand_guided/chest-survey.json --cache "$OPENARM_STUDY_CACHE/grids"
OPENBLAS_NUM_THREADS=1 python3 research/three_bag_imitation/train_multimodal.py \
  --demos "$DEMO_ROOT" --split results/three_bag_imitation/training.json \
  --cache "$OPENARM_STUDY_CACHE/grids" --out "$OPENARM_STUDY_CACHE/trained" --device cuda
```

兩種方法使用同樣的胸口與固定左側 RGB、thin-chest 的治具與袋子占用網格、右臂關節位置、驅動回授及可用性遮罩。時序網格每隔至少 0.55 秒重算，以當下及前一張胸口 RGB、當下對齊深度和胸口測量外參重建。兩個 4×4×4 網格為原 48×64×32 體素圖內每區的類別占比。兩策略均以工序進度為條件，訓練使用夾爪狀態辨識出的搬運與回手段落。進度時鐘的參考時間只從三個訓練回合估計。

| 輸入 | RBF 在 0.8 秒的指尖 RMSE | ACT 在 0.8 秒的指尖 RMSE |
|---|---:|---:|
| 全部 | 74.79 mm | 59.14 mm |
| 遮住 MASt3R 網格 | 59.88 mm | 56.46 mm |
| 遮住驅動回授 | 87.20 mm | 75.66 mm |
| 遮住雙機 RGB | 76.39 mm | 59.36 mm |

保持目前關節位置的基準是 96.21 mm。單一保留回合顯示驅動回授有助於短期預測；加入 MASt3R 在本回合提高誤差。表中 417 個視窗共享同一回合且彼此重疊。完整三包、退出後的穩定性及人手介入另以物理模擬與規劃驗收。[完整訓練與評估紀錄](../../results/three_bag_imitation/multimodal-training.json)

## Isaac 推論服務

另外開一個工作站終端，以相同的三個環境變數啟動。模擬程序與工作站共用 **同一個** exchange 目錄。服務以原子更名交付對應 tick 的結果，遇到解碼錯誤時回傳錯誤訊息給該筆請求。模擬結束後在此終端按 Ctrl+C。

```bash
python3 research/three_bag_imitation/temporal_env.py serve --exchange "$OPENARM_STUDY_CACHE/exchange"
```

可以獨立確認兩份已發布權重及遺失感測的行為。

```bash
PYTHONPATH=research/three_bag_imitation python3 -m unittest discover -s research/three_bag_imitation -p test_multimodal.py
```

## 動作提案的時間對齊

模擬器用每一段剩餘的真實執行秒數，把八個預測點對到登錄路徑相同時刻的位置。七個手臂關節的整體修正上限為 0.04 rad，原本的路段終點保留給規劃器接回。夾爪的接觸控制維持獨立。真實保留示教的 383 個視窗中，兩個模型經投影後末點修正完全相等的關節由 26.89% 降至 1.83%。以實際時程取樣整段後，兩模型姿勢向量之差的中位數由 0.01025 增至 0.01126 rad。這組測試只量測模型差異能否傳到規劃入口。原始編碼器送入兩個模型，重播的參考路徑起點最多修正 0.00172 rad 以符合 URDF 定義。[逐項結果](../../results/three_bag_imitation/multimodal-projection.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 research/three_bag_imitation/compare_projection.py \
  --demos "$DEMO_ROOT" --split results/three_bag_imitation/training.json \
  --cache "$OPENARM_STUDY_CACHE/grids" --models results/three_bag_imitation \
  --output "$OPENARM_STUDY_CACHE/projection.json"
```

## 夾爪力與感測範圍

示教資料的第八個狀態回授是開爪方向的等效關節力 N。實機編碼器驅動將馬達軸力矩乘以 −1.0472/0.044 換算。在修正後的 Isaac 測試，兩支手指各有一個向外為正的平移關節。兩個 solver 回授的軸向廣義力相加，得到共同開爪座標的等效力。兩側指腹與袋子的法向接觸力則由單一步長內的法向衝量除以步長取得，各自記錄。兩者來源及方向不同。最初凍結的配對結果將第八個力通道標成缺值，保留各自的版本標記。[開爪方向與受力量測](../../results/three_bag_imitation/multimodal-load-probe.json)

附加的模擬接觸力模型使用較弱側的正常接觸力、抬升參考力及兩個實測指位，預測到下一階段時袋心與指尖的距離變化量。在五個舊開發場景以 42 個階段轉換訓練，另七個舊場景的 44 個轉換留作驗證。加上法向力，留出 MAE 由 0.14752 mm 變為 0.14712 mm，現有資料看不出明顯增益。訓練資料的過濾法向力介於 8.50 與 10.03 N。選用此頭時，範圍內的預測僅可縮小學習提案的調整幅度。無接觸量測或超出支持範圍，控制器會記錄原因並沿用原調整上限。兩側法向力屬於物理模擬量測。取得實機接觸壓力仍需要感測面積與校準，示教檔沒有指腹壓力圖或 kPa。[模型與驗證](../../results/three_bag_imitation/contact-head.json) · [相位轉換取樣與來源指紋](../../results/three_bag_imitation/contact-head-samples.json)

```bash
python3 research/three_bag_imitation/contact_head.py \
  --rows results/three_bag_imitation/contact-head-samples.json --out "$OPENARM_STUDY_CACHE/contact-head.json"
```

受力訊號也有分布差異。示教中的單指等效力平均 −0.049 N、標準差 2.037 N。訓練時各輸入限於平均值上下五個標準差，單指原始力低於 −10.23 N 即落在相同輸入下限。縮短距離的四個保留場景中，ACT 有 11/11 筆查詢、RBF 有 15/18 筆查詢碰到此下限，持袋時的原始讀值接近 −20 N。這批模型可區分卸載與持袋，在這些受力飽和樣本上，單一馬達力通道已無法提供細微的夾力差。

在 Isaac 開發場景 75253 的 ACT 單獨測試，第一次持袋搬運時，兩指當下的法向接觸為 9.90／9.92 N，共同開爪方向力為 −19.95 N。接觸力模型使用抬升期間較弱側法向力的中位數 9.97 N，預測接下來的袋心相對位移為 0.88 mm，將當次軌跡提案的最大修正從 0.040 rad 縮為 0.031 rad。之後獨立手部觀測仍判斷空間未清空，該次停留，未通過整輪驗收。[實際接觸力推論與控制紀錄](../../results/three_bag_imitation/contact-head-replay.json)

## 真實雙機畫面中的手

另以原先已人工標記的 36 組雙機 RGB 畫面檢查補充手部辨識。原始時序辨識在 20 組有人手的畫面中找到 17 組；另加四個固定重疊裁切區後找到 19 組，16 組無手畫面皆未觸發。單加四個旋轉角度則找到 18 組。第四個完整保留回合本來就是 5/5 有手畫面及 4/4 無手畫面判斷正確；此回顧增益仍待新回合驗證。逐框核對兩個新增命中，其中一格識別到後方拿著袋子的人手，前景操作夾爪的手仍漏掉。另一組在夾爪附近可見人手，裁切與旋轉均未辨識。此檢查只計畫面中是否偵測到任一隻手，未驗證接近手臂的每隻手或其三維距離，現行運動保護未改動。[離線裁切比較](../../results/three_bag_imitation/hand-regional-replay.json)

## 第二機位與撤手後的遮蔽

在 Isaac 原架場景 81223 固定胸口相機與可提供深度的背景，以相同的 LibHand 伸入再撤回。第二機位分別設於原量測位置 (0.296, 0.308, 0.491)、桌面上方 (0.245, −0.050, 0.800) 及桌外側 (0.250, −0.480, 0.630)，後兩者皆朝向 (0.230, −0.110, 0.190)。座標以 V10 底座為準，單位為公尺。三回都在第 1215 個物理步偵測到手、第 1223 步停穩，沒有碰觸人手。手撤走後，疑似有人手的空間仍被遮蔽，三回都持續停留。[模擬相機矩陣與逐回結果](../../results/three_bag_imitation/multimodal-camera-coverage.json)

在已備好 V10 模型的工作站執行下列指令。三回使用 `seam` 示教路線、MoveIt 與雙 RGB-D 觀測，停用學習模型的軌跡修正。相機位姿只寫入新建立的模擬工位檔。[工作站模型設定](README.md#在工作站重跑)

```bash
task=research/three_bag_imitation
trained=results/three_bag_imitation
camera_runs="$(mktemp -d "$HOME/openarm-camera-coverage.XXXXXXXX")"
python3 "$task/study_fixture.py" "$trained" "$camera_runs/surveyed" --delta-x-m 0
python3 "$task/study_fixture.py" "$trained" "$camera_runs/overhead" --delta-x-m 0 \
    --camera-eye 0.245 -0.05 0.80 --camera-target 0.23 -0.11 0.19
python3 "$task/study_fixture.py" "$trained" "$camera_runs/outboard" --delta-x-m 0 \
    --camera-eye 0.25 -0.48 0.63 --camera-target 0.23 -0.11 0.19
for view in surveyed overhead outboard; do
    TRAINED_DIR="$camera_runs/$view" TRIAL_OUTPUT="$camera_runs/run-$view" ACCEPT_EULA=Y \
        "$task/run_planned.sh" --motion-policy seam --depth-backdrop --visitor withdraw --seeds 81223
done
```
