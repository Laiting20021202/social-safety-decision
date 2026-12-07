# Temporal 幾何與物件實例融合

本批核對「持袋被重建成障礙」的反例，試驗同曝光 EdgeTAM 遮罩能否協助物件關聯。已完成封存影像推論與離線稽核。物件圖、動作及關係辨識仍為提案，沒有共同 backbone、聯合訓練或完整三維速度估計，也未接入實機控制。

## 已量測與反例

使用官方 [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) 原始碼 `7711e012a30a2402c4eaab637bdb00a521302c91` 與 checkpoint SHA-256 `ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df`。NVIDIA Thor、PyTorch 2.8、BF16，共 13,895,794 個參數。輸入是同一個 Isaac 回合胸鏡第 28／29 筆 RGB，人工提示一個框與兩個正點，尚無自動類別辨識。只有額外合成的人手輪廓有像素真值。

| 試驗與精選證據 | 結果與解讀 |
|---|---|
| [單張推論](../../results/object_scene_fusion/report.json)、[遮擋圖](../../results/object_scene_fusion/image-occlusion.png) | 首張 618.4 ms，第二張 47.4 ms，峰值 CUDA allocated 337.9 MiB。合成人手有 453／6,740 像素併入袋遮罩，佔 6.72%。predicted IoU 是模型信心，沒有袋子真值 IoU |
| [四幀傳播](../../results/object_scene_fusion/video-report.json)、[影片遮擋圖](../../results/object_scene_fusion/video-occlusion.png) | 只在第 28 幀提示 ID 101，後續第 29 幀、合成遮擋、恢復影像保留同 ID。卻吞入 6,509／6,740 個遮擋像素，佔 96.57%，內部區域為 4,864／4,882，佔 99.63%。逐幀 31–82 ms，僅四幀，ID 延續不能證明當幀物件所有權 |
| [遮罩侵蝕](../../results/object_scene_fusion/erosion-report.json) | 7×7 核仍漏入 11 個人手像素，其中 10 個在內部。Temporal 點保留量為原預測遮罩的 89.58%，沒有袋子真值標註 |
| [同曝光融合稽核](../../results/object_scene_fusion/fusion-probe.json)、[程式](fuse_probe.py) | 第 29 筆 706 個前景點中，663 個與袋遮罩及假設的 65 mm 關聯包絡相符，剩 43 個，仍生成一個盒 `[[230,-130,318],[303,-57,429]]` mm。沒有清除所有誤占用或完整任務成功證據 |

單張與影片推論分別用 [edgetam_trial.py](edgetam_trial.py) 與 [edgetam_video.py](edgetam_video.py)，侵蝕稽核用 [mask_erosion.py](mask_erosion.py)。合成及重播幀不能登記成新鮮觀測。這批沒有真實人手遮住持袋的標註，不能以遮罩直接刪除碰撞證據。啟發式 payload mask 未通過負例，已從預設程式移除，拒絕方案保存在私有證據的 `rejected-payload-mask.patch` 與 `rejected_payload_pixels.py`。

## 擬議介面與驗收

下圖虛線為尚未接入控制的設計。Temporal 提供帶尺度與誤差的幾何，EdgeTAM 提供提示實例及遮罩候選。以共同曝光、標定與 FK 關聯後建立物件圖。人手或外來物與袋面重疊時保留未知並另找腕鏡視角，不能只因 ID 相同而判淨空。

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

從 repo 根目錄執行，需 NumPy／OpenCV、原封存回合、原始遮罩及 V10 mesh。`ASSETS` 指向符合該 URDF 引用的既有資產根目錄。程式核對遮罩的曝光時戳、序號、tick、關節與 RGB SHA；合成／重播時間戳會被拒絕，來源見精選 JSON，沒有 ROS、CAN 或控制器輸出。

```bash
ARCHIVE=/run/user/1004/openarm-integrated/83911-3x-DYWKyxUu
MASKS=/run/user/1004/openarm-edgetam-trial
ASSETS=/path/to/verified/assets
OUT="$HOME/.local/state/openarm-readiness/self-filter-20261207/fusion-probe-rerun.json"
python3 research/object_scene_fusion/fuse_probe.py "$ARCHIVE" "$MASKS" --assets "$ASSETS" --output "$OUT"
```

GPU 腳本沿用 `/trial` Docker 掛載契約，需既有官方模型、已驗證 source／deps 及原始影像。完整命令及來源 hash 在 `~/.local/state/openarm-readiness/self-filter-20261207/edgetam/README.md`，權重及原始資料未納入 Git。[抬腕三包模擬](../../hardware/retail_grasp/sim3d/README.md)仍採 Temporal MONITOR，與此離線稽核分開。

交付的 GPU 腳本已重新在 Thor 執行，7 張遮罩 PNG 雜湊與原始試驗完全一致；見 [delivered-check.json](../../results/object_scene_fusion/delivered-check.json)。本批 8 項 sim3d、11 項 Temporal 與 1 項曝光綁定測試通過。
