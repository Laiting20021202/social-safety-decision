# 運動與 Temporal 模組的詳細架構

本目錄將[共用運動總圖](../../../results/motion_architecture/README.md)展開成兩個模組，解釋各層輸入輸出、激活函數、可訓練部分與保存的訓練紀錄。論文圖面沿用總圖的底色分區、標題與實錄圖片；Motion A–D 為訓練、動作推論、MoveIt 與執行，Temporal A–F 為相機、雙影格 backbone、幾何與特徵、記憶、3D 網路與碰撞場景。參數保留在雙語圖說。本輪只改呈現方式，沿用原查核來源，沒有執行新訓練、GPU 推論、ROS 控制或實機回合。

| 閱讀入口 | 回答的問題 |
|---|---|
| [示教 Gaussian RBF、IK 與 MoveIt](motion.md) | 示教如何切段與相位對齊？Gaussian basis 如何擬合？IK、幾何走廊、時間化及 MoveIt 如何配合？哪些部分沒有訓練？ |
| [Temporal 點雲與體素模型](temporal.md) | MASt3R encoder／decoder、幾何 heads 與 projector 如何分工？記憶在哪裡？3D CNN 如何分類？實際訓練資料、loss、optimizer、epochs 與 checkpoint 是什麼？ |
| [Motion A–D／Temporal A–F 模型圖](../../../results/motion_architecture/details/README.md) | 查看分區 PNG，取得可編輯 draw.io、SVG 與各圖驗證紀錄。 |
| [英文／繁中圖說與參數表](../../../results/motion_architecture/details/captions.md) | 可貼論文的主圖說，以及層數、維度、激活函數、訓練設定與部署假設。 |

RBF 使用 17 個固定 Gaussian basis，carry／return 的 ridge 權重共 272 個學習係數；IK 與 MoveIt 依目標及場景求解，沒有訓練 epochs。這份 RBF 屬於模擬 indexed 路線，原生路線仍採示教路點。

Temporal 的 pointmap 幾何與 learned voxel classification 是並行支路。記憶在體素空間更新，不回饋到 MASt3R 的 ViT 或 cross-attention；分類結果須和幾何支持共同形成 MoveIt 碰撞盒。保存的 thin adaptation 訓練 105,348 個參數、共 22 epochs，選用第 16 epoch；這不是整個 MASt3R 的總參數量。其 RGB-D 訓練／評估指標不能直接當成「t0 一次深度，之後只用 RGB」部署的精度，原生 Temporal 端到端實機取放仍待驗收。

## 程式、模型與素材來源

兩份深入文件分別提供來源路徑、symbol、行號及可用的固定提交連結。[source-audit.json](../../../results/motion_architecture/details/source-audit.json)保存本次採用來源的 SHA-256 與版本身分，區分公開研究版、vendor／runtime 與尚未發表的本地快照。列出本地來源不代表其程式、checkpoint 或原始訓練資料已包含於乾淨 checkout；雜湊可識別查核版本，但不能取代未發布的檔案。

[training-summary.json](../../../results/motion_architecture/details/training-summary.json)另保存原訓練紀錄的選摘，包括 thin-pouch 的布局分割、選中 epoch 與 candidate 指標，以及 RBF 的示教分割與 holdout 紀錄。這是既有證據的整理，不是重新訓練或評估的結果；RBF 端點適配誤差使用已知 holdout 端點，Temporal 指標使用合成 RGB-D 幾何。

詳細圖沿用總圖的示教照片、胸鏡實拍、RViz 與場景點雲示例，來源、裁切與發布素材雜湊見[原素材清單](../../../results/motion_architecture/asset-sources.json)。這些圖片來自不同時間，不能當成同一個同步成功回合，也不表示圖片中的實拍場景就是合成訓練資料。

## 離線重生圖稿

[build_details.py](build_details.py)提供命令列入口；[paper_models.py](paper_models.py)定義兩張圖的模組、張量與連線；[drawing.py](drawing.py)從同一份原生幾何產生 draw.io、SVG、PNG 與 verification JSON，立方體使用 draw.io 原生 cube 圖元。RBF 曲線使用已發布的衍生取樣；重生不需要載入原始模型權重或訓練資料。

從版本庫根目錄執行，沿用[圖稿依賴版本](../requirements.txt)：

```bash
uv run --python 3.10 --with-requirements research/motion_architecture/requirements.txt \
  python research/motion_architecture/details/build_details.py \
  --output-dir /tmp/openarm-model-details
```

省略 `--output-dir` 會寫入 `results/motion_architecture/details/`。詳細圖 renderer 目前使用 `/usr/share/fonts/truetype/dejavu/` 下的 `DejaVuSans.ttf` 與 `DejaVuSans-Bold.ttf`；需要該字型環境。圖稿讀取 `results/motion_architecture/assets/` 的既有素材，維持這個相對位置即可重生。

## 驗證與限制

產生器檢查文字寬度、畫布邊界、文字重疊、線穿文字、唯一 cell ID、連線引用與 XML 解析。已檢視兩張 PNG 的分區、分支、層級、標籤與圖片；數量及自動檢查結果見[圖稿驗證紀錄](../../../results/motion_architecture/details/README.md#驗證範圍)。

環境未安裝 draw.io CLI。PNG 與 SVG 由共用幾何直接產生，不是 draw.io CLI 匯出；尚未驗證 draw.io 應用程式的原生路由與字型渲染。這批文件只說明保存的實作與紀錄，不增加模型精度、泛化、閉環速度或實機安全性的實驗證據。
