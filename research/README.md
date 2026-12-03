# OpenArm 研究索引

| 研究問題 | 可重用的基線與證據 | 取得位置 |
|---|---|---|
| 人手侵入後，右臂何時保持、何時恢復？ | 胸口 D415、MoveIt 與 Isaac Sim 4.5 的兩場彎舉。可用同一段影像、ROS topic 清單、逐步間距及關節位移重算停臂與恢復。 | 主線的[實驗方法、錄影與量測包](../results/isaac_chest_curl_2026-11-26/README.md) |
| 貨架完全被遮擋時，如何比較重建與真值？ | 以對齊公尺尺度的 MASt3R 幾何記憶作基線，在 12.5 mm 體素網格量測貨列體積 IoU。12 個完全遮擋影格中，基線為 0.134，Temporal MASt3R RGB-D 為 0.703。輸入為雙 RGB-D、內參與關節位置，真值來自 Isaac USD。 | 工作站的 `research/shelf_restock/README.md` 與 `results/d415-forward/README.md`，逐組結果在 `results/d415-forward/row-evaluation.json` |
| 示教與夾持回授能否讓三包獨立上架？ | 17 個徑向基底以三回示教擬合，第四回留出。12 月 2 日的配對模擬中，參考路線完整通過 5/12 組，夾持回授通過 8/12 組。12 月 3 日實機完成三次張爪與回位，第一包及背板由人扶正。雙機位自適應路線尚待實機驗收。 | [訓練及留出誤差](../results/three_bag_imitation/training.json) · [12 月 2 日配對模擬](../results/three_bag_imitation/grip-study-results.json) · [12 月 3 日實機與候選方法](three_bag_imitation/README.md#實機基準與自適應候選) |

工作站的「碩論」資料夾另含尚未發佈的資料與大型輸出。表中的主線連結可從乾淨的 checkout 開啟。工作站路徑供本機讀取，PR 的程式與數據連結固定到產生該結果的提交。

## 研究檔案放哪裡

| 要保存的東西 | 位置與做法 |
|---|---|
| 可重跑的方法、基線、資料切分、評估腳本 | `research/<study>/`。沿用既有研究目錄，在該研究的 README 寫下問題、輸入、比較對象、重跑方式與適用範圍。 |
| ROS 2 套件、實機與模擬操作入口 | [src/](../src/) 放可建置的套件，[hardware/](../hardware/) 保留各工作流程的控制器、啟動腳本和操作筆記。變更 topic、domain 或啟動參數時，同步更新使用者操作的 README。 |
| 支撐結論的數據 | [results/](../results/) 保存選定的指標、條件、失敗案例與證據入口。紀錄量測單位、程式或模型版本及驗證環境，並從研究方法連到該次結果。 |
| 原始回合、錄影、暫存和模型權重 | 重跑產物沿用 `outputs/`。實機示教的原始回合依[採集手冊](../hardware/hand_guided/README.md)存放。交付時在研究或結果 README 指向資料位置、大檔版本或校驗碼。 |
