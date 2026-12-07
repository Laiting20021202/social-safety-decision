# 論文模型架構圖

這兩張圖展開[運動總圖](../README.md)中的運動與 Temporal 模組，以英文模組名稱、張量圖形與箭頭表達模型架構。層數、維度、激活函數、訓練設定與部署假設集中在[可貼論文的英文／繁中圖說與補充參數表](captions.md)，完整推導與來源見[詳細文件索引](../../../research/motion_architecture/details/README.md)。

## 示教 RBF、IK 與 MoveIt

![Offline Gaussian RBF fitting, task-conditioned IK, quintic timing and MoveIt validation](rbf-ik-moveit-detail.png)

上半部呈現相位特徵、獨立示教目標與 ridge 權重；下半部呈現 RBF 參考與 IK 並行、端點／走廊適配，以及 Profile、MoveIt 驗碰與改道回圈。原生路線仍使用示教路點，模擬使用此 RBF 參考。

[英文圖說](captions.md#motion--english-caption) · [繁中圖說與參數](captions.md#motion--繁中圖說) · [完整方法](../../../research/motion_architecture/details/motion.md) · [PNG](rbf-ik-moveit-detail.png) · [SVG](rbf-ik-moveit-detail.svg) · [可編輯 draw.io](rbf-ik-moveit-detail.drawio)

## Temporal 點雲與體素模型

![Parallel MASt3R geometry and temporal voxel classification, with the actual thin-pouch adaptation training setup](temporal-pointcloud-detail.png)

圖面分成影格對 backbone、跨時間體素記憶、三尺度 3D encoder–decoder。公制幾何與 learned features 並行；H／G 表示跨時間狀態，CNN skip 連接同一時刻的空間特徵。t0 深度同時支援 lifting 與場景建構，之後使用 RGB；RGB-D 訓練指標與此部署的等效性尚待驗證。

[英文圖說](captions.md#temporal--english-caption) · [繁中圖說與參數](captions.md#temporal--繁中圖說) · [完整方法](../../../research/motion_architecture/details/temporal.md) · [PNG](temporal-pointcloud-detail.png) · [SVG](temporal-pointcloud-detail.svg) · [可編輯 draw.io](temporal-pointcloud-detail.drawio)

## 驗證範圍

| 圖稿 | 自動驗證紀錄 |
|---|---|
| RBF／IK／MoveIt | [cell、文字、圖片、連線與 XML 檢查](rbf-ik-moveit-detail-verification.json) |
| Temporal 點雲／體素 | [cell、文字、圖片、連線與 XML 檢查](temporal-pointcloud-detail-verification.json) |
| 保存的訓練證據 | [資料分割、選中 checkpoint 與既有評估選摘](training-summary.json) |

兩張 PNG 已目視檢查，XML 解析與文字重疊檢查通過。文字、節點、張量立方體、連線與曲線在 draw.io 中保留為原生元素，照片各自內嵌。PNG 與 SVG 從同一份幾何產生；目前未安裝 draw.io CLI，尚未在 draw.io 應用程式驗證原生渲染。[重生方式](../../../research/motion_architecture/details/README.md#離線重生圖稿)

[來源版本查核](source-audit.json)區分公開固定提交與本地未發表快照；來源未發布不代表已包含在本交付中。圖中影像沿用[總圖素材清單](../asset-sources.json)，來自不同時間的示例，不能當成同一個同步成功回合。本輪只調整版型與圖說，20 個來源版本及保存訓練證據維持不變，未重新訓練或執行新運動實驗；原生 Temporal 端到端實機取放驗收仍待完成。
