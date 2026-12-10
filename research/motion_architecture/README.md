# OpenArm 運動架構圖的來源與重生

本研究圖稿整理 2026-12-07 的單包運動控制流程：共用感知、動作參考與規劃，最後分成 Isaac／PhysX 與實機 JointTrajectoryController 執行端。它呈現邏輯分工，不表示兩個執行端已能直接切換同一份部署設定或數值軌跡。[圖稿、圖說與素材紀錄](../../results/motion_architecture/README.md)

## 模組詳細架構與訓練

| 模組 | 詳細內容 | 圖稿 |
|---|---|---|
| [示教 RBF、IK 與 MoveIt](details/motion.md) | 示教切段與相位、17 個 Gaussian basis、272 個 ridge 係數、端點與走廊適配、受限 IK、時間化、驗碰與 RRTConnect。 | [詳細架構圖](../../results/motion_architecture/details/README.md#示教-rbfik-與-moveit) |
| [Temporal 點雲與體素模型](details/temporal.md) | MASt3R encoder／decoder、並行幾何與分類支路、激活函數、27 通道體素輸入、記憶、3D CNN 與實際 thin adaptation 訓練。 | [詳細架構圖](../../results/motion_architecture/details/README.md#temporal-點雲與體素模型) |

[詳細圖重生與來源界線](details/README.md)另列公開固定版本及尚未發表的本地快照。這些文件解釋保存的模型與訓練紀錄，不新增訓練、運動實驗或實機驗收結果。

## 固定版本的實作依據

控制程式依據來自仍在開發中的 [PR #27](https://github.com/Laiting20021202/social-safety-decision/pull/27) 與 [PR #10](https://github.com/Laiting20021202/social-safety-decision/pull/10)。下列連結固定到各研究版提交；發布圖稿不代表這兩份研究變更已合併或完成實機驗收。

| 圖中內容 | 固定程式或文件 |
|---|---|
| RBF、IK、Profile、MoveIt 與兩種執行介面 | [單包模擬運動架構](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/sim3d/README.md#運動架構) |
| t0 深度、後續 RGB、局部占用及規劃服務 | [sim3d 介面與判定](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/sim3d/README.md#介面與判定) |
| 當前量測關節、剩餘曲線、重接／RRTConnect 與再次驗碰 | [active/temporal_control.py](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/temporal_control.py) |
| 正規化 Gaussian basis、受限 IK 與端點適配 | [three_bag_imitation/policy.py](https://github.com/Laiting20021202/social-safety-decision/blob/ca52181e93832fe5a5ef59cc50954202ccb74f7e/research/three_bag_imitation/policy.py) |
| 原生 JTC、關節回授與可選 Temporal 接線 | [active/README.md](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/README.md) |

圖中規劃群組是邏輯流程：模擬的 host bridge 協調 `active.temporal_control.evaluate`，Humble planning 容器提供 `active.worker` 與 MoveIt，Isaac `sensor.Gate` 接受結果並執行關節目標。原生路線由 NUC 的 JTC 執行短段軌跡；圖中不引入另一條 Thor 預覽路線。

## 重生圖稿

[build_figure.py](build_figure.py)使用版本庫內的精選圖片、10,614 個估計點及 101 個 phase 的七軸 RBF 衍生取樣，從同一份幾何產生 draw.io、SVG、PNG 與 `verification.json`。重生圖稿不需要原始影片或模型權重，也不執行 ROS、Isaac、GPU 推論或實機控制。

從版本庫根目錄執行，依賴版本見 [requirements.txt](requirements.txt)：

```bash
uv run --python 3.10 --with-requirements research/motion_architecture/requirements.txt \
  python research/motion_architecture/build_figure.py \
  --output-dir /tmp/openarm-motion-figure
```

預設輸出至 `results/motion_architecture/`；`--output-dir` 可另存檢查副本。字型預設讀取系統 DejaVu Sans；其他安裝位置可用 `--font-dir` 指向同時包含 `DejaVuSans.ttf` 與 `DejaVuSans-Bold.ttf` 的目錄。

可編輯曲線取自 `assets/rbf-reference-samples.json` 的七軸參考，不是手繪曲線或實際量測軌跡。`assets/temporal-scene.npz` 保存點雲與碰撞盒；它是模型估計，不是真值。原始片格、取樣公式、裁切與來源雜湊記錄於 [asset-sources.json](../../results/motion_architecture/asset-sources.json)，原始影片與權重不隨本圖稿發布。該檔的 `local-archives/` 定位符指作者保存的原始紀錄，不是版本庫中的下載路徑；重生使用的衍生素材均已放在 [assets/](../../results/motion_architecture/assets/)。

## 驗證範圍

圖稿檢查涵蓋文字邊界、cell ID、parent／source／target 引用、影像內嵌、XML 解析與 PNG 目視檢查；數量及結果見 [verification.json](../../results/motion_architecture/verification.json)。目前未安裝 draw.io CLI，SVG 與 PNG 從共用幾何直接生成，尚未驗證 draw.io 應用程式的原生路由與字型渲染。

這次發布僅為架構圖與重生資料，未執行新的運動實驗。t0 使用一次 RGB-D 後才以 RGB 更新場景；模擬等待感知／規劃時暫停物理步進，不能據此聲稱已量測實時避人。原生 `--temporal-3d` 是選用通路，端到端實機取放仍待驗收。
