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

辨識人手的情境可在 `--start` 後加 `--hand`。LibHand 在模擬袋靠近貨架時伸手、再退出，工作站仍從兩鏡的像素偵測人手。

`--preview` 可用來驗證起姿、取像與規劃。Isaac Sim 4.5 的啟動器使用 localhost ROS domain 198 和獨立的 RViz 服務。工作站資產若在另一個 checkout，將 `OPENARM_SIM_SITE` 指向包含 V10 USD 及實驗袋體模型的專案根目錄。

## 裝置邊界

- 工作站是雙臂軌跡和夾爪指令的唯一任務發布者。原生控制器把指令送給 PhysX，關節位置、速度、夾爪力矩由物理量測經相同單位換算回到 `/joint_states`。使用本機隔離的 ROS graph，啟動前核對 domain，避免接觸實體驅動、CAN 或硬體相機。
- Isaac 即時渲染胸鏡和隨左腕移動的鏡頭，各自發布原相機的 `image_raw/compressed` 和 `camera_info`。配對使用同一曝光的時間與鏡頭內參。可以使用實測資料建置靜態場景，禁止用封存影像重播、理想關節值、場景真值、深度點雲或預先算好的遮罩代替送進工作站的觀測。
- 開啟實機使用的 RViz，從雙 RGB、關節和外參經實際 Thor 推論發布點雲。維持原本的 `/cod_grasp/hand_stop` 布林、夾取、避碰、停續及完成條件。獨立模擬政策的結果只能作為該政策的驗證。

## 驗證

綠色持袋框依原夾爪回授、右爪 TF 和可用的 RGB 袋面校正繪出。記錄綠框來源及藍色貨架袋面點各自的驗證範圍。

記錄本輪工作站與 Isaac 日誌、實際控制與回授、雙鏡曝光，以及 RViz 收到的非空 Thor 點雲。標清預覽、實際運動、夾持、上架完成到哪個階段。驗證手部停續時，讓可見的模擬手進出危險路徑，從原判斷器觀察 Bool 和關節停續。遇到失敗時，記下首次偏離的位置並修復相應裝置或共用程式；保留原驗收門檻。
