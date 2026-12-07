# Temporal 幾何與物件實例融合

本批核對「持袋被重建成障礙」的反例，試驗同曝光 EdgeTAM 遮罩能否協助物件關聯，並新增真人介入資料與校準雙目離線探測。物件圖、動作及關係辨識仍為提案，沒有共同 backbone、聯合訓練或完整三維速度估計，也未接入實機控制。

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
