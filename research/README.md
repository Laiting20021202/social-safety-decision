# OpenArm 研究索引

| 研究問題 | 可重用的基線與證據 | 取得位置 |
|---|---|---|
| 如何沿用水瓶七步，讓鱈魚香絲正面朝外直立上架？ | 左臂保持原觀測姿勢。右爪從側邊夾住有餡袋身，不預折原袋。Isaac 沿用舊軟袋模型，四組材料最後都站住，僅第 230 組通過全部檢查。已撤下舊版實機入口。 | [七段動作與擋板位置](cod_seven/FIELD.md) · [模擬與影片重播](cod_seven/README.md) · [離線結果與失敗案例](../results/cod_seven/README.md) |
| 示教、IK、Temporal MASt3R 與 MoveIt 如何組成目前運動流程？ | 以開發中研究版本整理共用感知、動作與規劃，最後分成 PhysX／JTC 執行端。包含可編輯曲線與專案影像；原生 Temporal 端到端驗收尚未完成。 | [固定程式版本與圖稿重生](motion_architecture/README.md) · [架構圖、素材來源與驗證](../results/motion_architecture/README.md) |
| 初始化一次深度後，如何只用 RGB 上架並在干擾下停留或重規劃？ | 接續既有上架、時間記憶與 MoveIt；先驗證 RGB 度量幾何，再比較可中斷動作與 diffusion。這是研究計畫，尚無新的 RGB-only 成功率或部署結果。 | [階段、資料流、配對基線與通過條件](rgb_only_restock/README.md) · [原文與版本索引](../參考資料/README.md) |
| 如何用胸口與左腕相機在新工位主動觀測，且不要求使用者放標靶或校正？ | 胸口固定機身、腕鏡依關節回授計算位姿，規劃移動左腕補看工作區；安裝幾何與實機啟動流程仍待驗證。 | [胸口與左腕主動感知規劃](camera_extrinsics/README.md) |
| 人手侵入後，右臂何時保持、何時恢復？ | 胸口 D415、MoveIt 與 Isaac Sim 4.5 的兩場彎舉。可用同一段影像、ROS topic 清單、逐步間距及關節位移重算停臂與恢復。 | 主線的[實驗方法、錄影與量測包](../results/isaac_chest_curl_2026-11-26/README.md) |
| 被手臂搬運的商品遮住後，模型還能保留多少貨架上的袋面？ | 在同一批雙 RGB 影格上固定權重與 2D 偵測，分別保留幾何記憶、特徵記憶、兩者或皆不保留。分開量測模型內部的袋面覆蓋率、當幀點雲和手框定位。離線重播無法驗證實際停機率。 | [配對重播與評估方法](temporal_ablation/README.md) · [結果與敏感度分析](../results/temporal_ablation/README.md) |
| 哪種地圖更新方法能保留固定袋面，又能反映移動袋體的新位置？ | 重播同一批 80 輪的 MASt3R 觀測，比較單次更新、OctoMap、網格版 BGK 與 Temporal MASt3R。重度遮擋時 BGK 的固定袋面覆蓋率最高。袋體移動後 Temporal 的新位置覆蓋率最高，但單次更新最能區分新舊位置。這些幾何指標無法判定避碰成效。 | [四種地圖更新方法](temporal_ablation/map_comparison/README.md) · [配對結果與限制](../results/temporal_map_comparison/README.md) · [同一影格兩袋的覆蓋率](../results/temporal_map_comparison/joint_summary.csv) |
| 兩位訪客的手同時被遮住時，模型還能定位雙手嗎？ | 以 Isaac 雙相機深度核對遮擋，分別評估固定袋面與移動手框。實際停臂僅觀察開啟記憶的模擬，離線消融無法比較兩組停機率。這批探索測試與先前 80 輪分開計算。 | [遮擋設計與配對重播](temporal_ablation/hand_occlusion/README.md) · [手部漏檢與停臂紀錄](../results/temporal_hand_occlusion/README.md) |
| 貨架完全被遮擋時，如何比較重建與真值？ | 以對齊公尺尺度的 MASt3R 幾何記憶作基線，在 12.5 mm 體素網格量測貨列體積 IoU。12 個完全遮擋影格中，基線為 0.134，Temporal MASt3R RGB-D 為 0.703。輸入為雙 RGB-D、內參與關節位置，真值來自 Isaac USD。 | 工作站的 `research/shelf_restock/README.md` 與 `results/d415-forward/README.md`，逐組結果在 `results/d415-forward/row-evaluation.json` |
| 夾持回授能否改善三包上架？ | 最新一批 12 組配對模擬中，完整上架從參考控制的 5/12 提高到回授控制的 8/12。四組另設的空夾或掉袋案例皆觸發停留。實機連續完成三包仍待驗收。 | [開發 PR #10](https://github.com/Laiting20021202/social-safety-decision/pull/10) · [該版研究方法與測試分割](https://github.com/Laiting20021202/social-safety-decision/blob/123e8c96ddfb12e998f44bd9ff1d46a7a9798b2b/research/three_bag_imitation/README.md) · [配對模擬結果](https://github.com/Laiting20021202/social-safety-decision/blob/123e8c96ddfb12e998f44bd9ff1d46a7a9798b2b/results/three_bag_imitation/grip-study-results.json) |

工作站的「碩論」資料夾另含尚未發佈的資料與大型輸出。表中的主線連結可從乾淨的 checkout 開啟。工作站路徑供本機讀取，PR 的程式與數據連結固定到產生該結果的提交。

## 研究檔案放哪裡

| 要保存的東西 | 位置與做法 |
|---|---|
| 可重跑的方法、基線、資料切分、評估腳本 | `research/<study>/`。沿用既有研究目錄，在該研究的 README 寫下問題、輸入、比較對象、重跑方式與適用範圍。 |
| ROS 2 套件、實機與模擬操作入口 | [src/](../src/) 放可建置的套件，[hardware/](../hardware/) 保留各工作流程的控制器、啟動腳本和操作筆記。變更 topic、domain 或啟動參數時，同步更新使用者操作的 README。 |
| 支撐結論的數據 | [results/](../results/) 保存選定的指標、條件、失敗案例與證據入口。紀錄量測單位、程式或模型版本及驗證環境，並從研究方法連到該次結果。 |
| 原始回合、錄影、暫存和模型權重 | 重跑產物沿用 `outputs/`。實機示教的原始回合依[採集手冊](../hardware/hand_guided/README.md)存放。交付時在研究或結果 README 指向資料位置、大檔版本或校驗碼。 |
