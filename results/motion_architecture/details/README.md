# 論文模型架構圖

## 本次指定的 A–F runtime 原圖

[![User-supplied Temporal MASt3R A–F runtime reference](temporal-mast3r-runtime-reference.png)](temporal-mast3r-runtime-reference.png)

這張原圖對應使用者的明確要求：「系統要與此圖完全對齊，rviz也要跟demo video一樣」。它是本次 runtime 對齊的唯一指定依據，來源 thread、原始附件與指令見[保存紀錄](temporal-mast3r-runtime-reference.json)。圖檔保持原位元，SHA-256 為 `3f30c551dfaaec4b61a5973e14ec304a57ff244841cb2ce782798f1f4c62b2c1`；3602 × 2548 PNG 沒有 mxfile，不能宣稱可在 draw.io 原生編輯。本批沒有重畫或修改此圖。

A 是校正且同曝光的胸鏡／左腕鏡 RGB，B–D 是 MASt3R、幾何／特徵 lifting 與因果體素記憶，E 以同曝光手部 regions、C 點位及 decoder 特徵產生 hand voxels，並保留袋面印花及表面證據。**F 將 E 的 base-frame 3D hand box 與 MoveIt 的剩餘 arm／gripper／pouch sweep 一起作 swept-volume check**，手／袋框與 FK 追蹤進 RViz。此圖沒有要求整張 Temporal scene 送進 MoveIt，也沒有要求新鮮雙 RGB 無手時等待新 Thor；陽性手未知／過期 3D 仍須停止。[A–F 與新 NUC 缺口對照](../../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收)

下方兩張可編輯圖及[先前的 perception 圖](temporal-mast3r-perception.png)保留為歷史模型說明。它們不是這張最新 runtime 原圖的可編輯副本，不能取代使用者指定的 F 流程。

## 歷史模型圖

下方兩張圖展開[運動總圖](../README.md)中的運動與 Temporal 模組，沿用總圖的底色分區、標題與實錄圖片，以英文模組名稱、張量圖形與箭頭表達模型架構。層數、維度、激活函數、訓練設定與部署假設集中在[可貼論文的英文／繁中圖說與補充參數表](captions.md)，完整推導與來源見[詳細文件索引](../../../research/motion_architecture/details/README.md)。

## 示教 RBF、IK 與 MoveIt

![Offline Gaussian RBF fitting, task-conditioned IK, quintic timing and MoveIt validation](rbf-ik-moveit-detail.png)

分區 **A Training** 呈現相位特徵、獨立示教目標與 ridge 權重；**B Motion inference** 呈現 RBF 參考與 IK 並行，以及端點／走廊適配；**C MoveIt planning** 包含 Quintic Profile、剩餘路線驗碰與改道後重新時間化／驗碰；**D Execution** 分為 Isaac／PhysX 與實機 JointTrajectoryController，關節回授供下一輪檢查。原生路線仍使用示教路點，模擬使用此 RBF 參考。

[英文圖說](captions.md#motion--english-caption) · [繁中圖說與參數](captions.md#motion--繁中圖說) · [完整方法](../../../research/motion_architecture/details/motion.md) · [PNG](rbf-ik-moveit-detail.png) · [SVG](rbf-ik-moveit-detail.svg) · [可編輯 draw.io](rbf-ik-moveit-detail.drawio)

## Temporal 點雲與體素模型

![Parallel MASt3R geometry and temporal voxel classification, with the actual thin-pouch adaptation training setup](temporal-pointcloud-detail.png)

分區 **A Chest camera** 提供相鄰 RGB；**B Image-pair backbone** 為共享 ViT 與雙 decoder；**C Geometry and features** 包含並行的公制幾何與 learned features；**D Voxel memory** 更新跨時間的 H／G；**E 3D encoder–decoder** 以同一時刻的 CNN skip 整合空間特徵；**F Collision scene** 結合分類與公制幾何。t0 深度同時支援 lifting 與場景建構，之後使用 RGB；RGB-D 訓練指標與此部署的等效性尚待驗證。

[英文圖說](captions.md#temporal--english-caption) · [繁中圖說與參數](captions.md#temporal--繁中圖說) · [完整方法](../../../research/motion_architecture/details/temporal.md) · [PNG](temporal-pointcloud-detail.png) · [SVG](temporal-pointcloud-detail.svg) · [可編輯 draw.io](temporal-pointcloud-detail.drawio)

## 驗證範圍

| 圖稿 | 自動驗證紀錄 |
|---|---|
| RBF／IK／MoveIt | [cell、文字、圖片、連線與 XML 檢查](rbf-ik-moveit-detail-verification.json) |
| Temporal 點雲／體素 | [cell、文字、圖片、連線與 XML 檢查](temporal-pointcloud-detail-verification.json) |
| 保存的訓練證據 | [資料分割、選中 checkpoint 與既有評估選摘](training-summary.json) |

兩張 PNG 已目視檢查，XML 解析、文字重疊與線穿文字檢查通過；兩圖共 8 個產物離線重生一致，19 項交付／復原測試通過。文字、節點、張量立方體、連線與曲線在 draw.io 中保留為原生元素，照片各自內嵌。PNG 與 SVG 從同一份幾何產生；目前未安裝 draw.io CLI，尚未在 draw.io 應用程式驗證原生渲染。[重生方式](../../../research/motion_architecture/details/README.md#離線重生圖稿)

[來源版本查核](source-audit.json)區分公開固定提交與本地未發表快照；來源未發布不代表已包含在本交付中。圖中影像沿用[總圖素材清單](../asset-sources.json)，來自不同時間的示例，不能當成同一個同步成功回合。本輪只調整版型與圖說，20 個來源版本及保存訓練證據維持不變，未重新訓練或執行新運動實驗；原生 Temporal 端到端實機取放驗收仍待完成。
