# OpenArm 共用運動架構

![OpenArm 共用感知、動作參考與 MoveIt 規劃，最後分成 Isaac／PhysX 與實機 JointTrajectoryController](openarm-unified-motion.png)

**圖說：** 示教動作參考提供七軸關節路線形狀，IK 求取夾取與放置端點，經端點調整與五次多項式時間化形成候選軌跡。Temporal MASt3R 在 t0 一次 RGB-D 尺度初始化後使用胸鏡 RGB 更新場景。MoveIt 以當前量測關節檢查完整剩餘路線，受阻時嘗試 RRTConnect，替代路線須重新時間化與驗碰，無可行路線則保持。通過檢查的命令在最後分成 Isaac／PhysX 關節位置目標或實機 ROS 2 JointTrajectoryController 短段軌跡，關節與執行狀態回饋規劃。

*實作差異：Gaussian RBF 用於模擬 indexed 示教策略；原生實機路線使用示教路點。*

本圖是共用邏輯的架構抽象，不表示兩個執行端已可直接切換同一條數值軌跡。程式依據來自開發中研究版本；原生 `--temporal-3d` 為選用通路，端到端實機取放驗收尚未完成。[固定程式版本與圖稿重生](../../research/motion_architecture/README.md)

## 模組詳細圖

總圖的兩個主要模組另有[詳細架構圖與可編輯檔](details/README.md)，配合完整的 [RBF／IK／MoveIt 說明](../../research/motion_architecture/details/motion.md)及 [Temporal 點雲／體素模型說明](../../research/motion_architecture/details/temporal.md)。前者區分示教權重擬合與無訓練的幾何求解；後者列出層級、激活函數、時序記憶及實際訓練設定，並保留 RGB-D 訓練與 RGB-only 部署之間尚待驗證的差異。

## 下載與編輯

| 檔案 | 用途 |
|---|---|
| [draw.io](openarm-unified-motion.drawio) | 原生文字、模組、連線與七條 RBF 曲線可編輯，六個影像面板各自內嵌。 |
| [PNG](openarm-unified-motion.png) | 3600 × 1920，供論文、簡報與 GitHub 預覽。 |
| [SVG](openarm-unified-motion.svg) | 2400 × 1280 viewBox，影像內嵌，標籤保留為文字。 |
| [素材來源](asset-sources.json) | 來源與發布素材的 SHA-256、裁切、原影片取樣時間及 RBF 取樣公式。 |
| [驗證紀錄](verification.json) | XML、標籤、影像與連線／曲線數量及文字重疊檢查。 |

## 素材與判讀範圍

六個面板使用專案的手動示教、胸鏡實拍、實機觀察、Isaac 錄影片格、RViz 規劃畫面與 Temporal 場景估計。**它們來自不同時間的紀錄，是模組示例，不是同一個時間對齊的成功回合。** 胸鏡實拍並非圖中模擬點雲的輸入影格，實機照片也不作自主取放成功的證據。

點雲面板包含 10,614 個估計點，對應 RViz 面板同一筆 exposure 1／15.05 s 紀錄；它是 t0 錨定後的估計，不是場景真值。RBF 曲線是 carry 權重產生的 101 個 phase、七軸關節參考，只發布衍生取樣，原始權重與影片留在既有保存位置。重生所需精選素材均在 [assets/](assets/)。

已檢查 PNG 的文字、裁切及箭頭，以及 115 個 cell、56 個標籤、六個內嵌影像與 29 條連線／曲線。draw.io XML 與 SVG 可解析；目前未安裝 draw.io CLI，預覽由共用幾何生成，尚未驗證 draw.io 應用程式原生渲染。本圖不新增控制或物理實驗結果，模擬同步等待亦不構成實時避人驗證。
