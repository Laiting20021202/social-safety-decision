---
name: openarm-sim-parity
description: Apply to every OpenArm Isaac simulation that tests a real robot workflow, including grasp, hand intrusion, Thor point clouds and RViz. Exercise the hardware application over its normal ROS 2 interfaces with Isaac providing the device I/O.
---

# OpenArm 模擬與實機共用系統

先找到當次實機入口、版本、參考路點和設定。模擬執行相同的工作站程式、ROS 2 Humble 控制器與參數、MoveIt、相機辨識、手部停續判斷、Thor Temporal MASt3R 權重及 RViz 設定。修正兩邊共通的行為時，改同一份程式並重跑。圖說將依觀測改變的路徑標為 `Adaptive trajectory`，示教資料標為參考路點。只有實際更新模型參數的步驟才標為訓練。

## 單包取放

從包含這次實機程式的 checkout 執行下列指令，工作站會開啟 RViz。

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start
```

使用 `--hand inside` 或 `--hand outside` 設定模擬訪客的伸手位置，`--feed-offset-mm` 調整供料點沿袋長的偏移。工作站從胸、腕 RGB 偵測人手。

`--preview` 可用來驗證起姿、取像與規劃。Isaac Sim 4.5 的啟動器使用 localhost ROS domain 198 和獨立的 RViz 服務。工作站資產若在另一個 checkout，將 `OPENARM_SIM_SITE` 指向包含 V10 USD 及實驗袋體模型的專案根目錄。

## 裝置邊界

- 工作站是雙臂軌跡和夾爪指令的唯一任務發布者。原生控制器把指令送給 PhysX，臂關節的位置、速度與力矩經 `/joint_states` 回報。依鎖定版 V10 驅動，夾爪位置有效，夾爪速度與力矩欄位固定為零。兩端均由 `PositionGrip` 讀取實測指寬。僅在獨立物理紀錄核對模擬的夾持力、接觸與袋位。使用本機隔離的 ROS graph，啟動前核對 domain，避免接觸實體驅動、CAN 或硬體相機。
- Isaac 即時渲染胸鏡和隨左腕移動的鏡頭，各自發布原相機的 `image_raw/compressed` 和 `camera_info`。配對使用同一曝光的時間與鏡頭內參。可以使用實測資料建置靜態場景，禁止用封存影像重播、理想關節值、場景真值、深度點雲或預先算好的遮罩代替送進工作站的觀測。
- 開啟實機使用的 RViz，從雙 RGB、關節和外參經實際 Thor 推論發布點雲。維持原本的 `/cod_grasp/hand_stop` 布林、夾取、避碰、停續及完成條件。獨立模擬政策的結果只能作為該政策的驗證。

## 驗證

綠色持袋框依原夾爪回授、右爪 TF 和可用的 RGB 袋面校正繪出。記錄綠框來源及藍色貨架袋面點各自的驗證範圍。

記錄本輪工作站與 Isaac 日誌、實際控制與回授、雙鏡曝光，以及 RViz 收到的非空 Thor 點雲。標清預覽、實際運動、夾持、上架完成到哪個階段。驗證手部停續時，讓可見的模擬手進出危險路徑，從原判斷器觀察 Bool 和關節停續。遇到失敗時，記下首次偏離的位置並修復相應裝置或共用程式；保留原驗收門檻。

重複的夾取實驗要保留每次供料偏移、程式版本及對應 RViz 錄影。上架需確認張爪、撤離、袋底持續接觸層板及回位。若示範包含張爪後推整袋底，分開保存張爪前的袋心位移與張爪後的推進。從同版示範及獨立物理紀錄核對指爪有碰到袋子下部、袋底材料的實際位移、退爪後的袋面朝向與穩定度。位置估測、已發指令與畫面上的標示均須註明來源。分別報告停穩、清空後恢復的實測時間，以及人手與手臂或袋子的物理接觸。區外試次也記錄手到後續搬運範圍的距離及伸手期間的停臂訊號。
