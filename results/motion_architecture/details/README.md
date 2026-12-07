# 模組詳細架構圖

這兩張圖展開[運動總圖](../README.md)中的運動與 Temporal 模組。圖內標籤均使用英文；公式、設定、訓練資料及適用範圍見[詳細文件索引](../../../research/motion_architecture/details/README.md)。

## 示教 RBF、IK 與 MoveIt

![Offline Gaussian RBF fitting, task-conditioned IK, quintic timing and MoveIt validation](rbf-ik-moveit-detail.png)

示教資料切成 carry／return 並重採樣到相位；17 個 Gaussian basis 經 ridge regression 擬合共 272 個權重係數。執行時以 RBF 提供路線先驗，IK 求端點與走廊姿態，再以 Quintic Profile 時間化；MoveIt 檢查完整剩餘路線，受阻時嘗試重接或 RRTConnect，替代路線仍須重新時間化與驗碰。IK、Profile 與 MoveIt 沒有模型訓練；RBF 屬於模擬 indexed 策略，原生路線仍使用示教路點。

[完整說明與訓練紀錄](../../../research/motion_architecture/details/motion.md) · [PNG](rbf-ik-moveit-detail.png) · [SVG](rbf-ik-moveit-detail.svg) · [可編輯 draw.io](rbf-ik-moveit-detail.drawio)

## Temporal 點雲與體素模型

![Parallel MASt3R geometry and temporal voxel classification, with the actual thin-pouch adaptation training setup](temporal-pointcloud-detail.png)

MASt3R 的共享 ViT 與雙 decoder 提供幾何及影像特徵；pointmap 幾何與 Temporal 體素分類各自形成支路。新增 projector、因果體素記憶與三尺度 3D CNN 處理 27 通道輸入，輸出 free／fixture／pouch 類別；記憶不回饋到 MASt3R Transformer，純分類標籤不單獨建立或清除碰撞盒。保存的 thin adaptation 訓練 105,348 個參數、共 22 epochs，選用第 16 epoch。RGB-D 訓練指標與 t0 後 RGB-only 部署的等效性尚待驗證。

[完整層級、激活函數與訓練說明](../../../research/motion_architecture/details/temporal.md) · [PNG](temporal-pointcloud-detail.png) · [SVG](temporal-pointcloud-detail.svg) · [可編輯 draw.io](temporal-pointcloud-detail.drawio)

## 驗證範圍

| 圖稿 | 自動驗證紀錄 |
|---|---|
| RBF／IK／MoveIt | [cell、文字、圖片、連線與 XML 檢查](rbf-ik-moveit-detail-verification.json) |
| Temporal 點雲／體素 | [cell、文字、圖片、連線與 XML 檢查](temporal-pointcloud-detail-verification.json) |
| 保存的訓練證據 | [資料分割、選中 checkpoint 與既有評估選摘](training-summary.json) |

兩張 PNG 已目視檢查，文字、節點、連線與曲線在 draw.io 中保留為原生元素，照片各自內嵌。PNG 與 SVG 從同一份幾何產生；目前未安裝 draw.io CLI，尚未在 draw.io 應用程式驗證原生渲染。[重生方式](../../../research/motion_architecture/details/README.md#離線重生圖稿)

[來源版本查核](source-audit.json)區分公開固定提交與本地未發表快照；來源未發布不代表已包含在本交付中。圖中影像沿用[總圖素材清單](../asset-sources.json)，來自不同時間的示例，不能當成同一個同步成功回合。本批未重新訓練或執行新運動實驗，原生 Temporal 端到端實機取放驗收仍待完成。
