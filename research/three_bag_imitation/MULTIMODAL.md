# 重現多模態動作模型

在工作站的 Linux 環境執行。以下流程讀取檔案與 GPU，手臂及兩台 D415 可以保持關閉。兩份學習權重皆以純數值 NPZ 發布。訓練、測試與模擬提案的架構由 [multimodal_policy.py](multimodal_policy.py) 定義。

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
