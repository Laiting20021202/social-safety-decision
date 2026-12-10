# Temporal 啟動契約與 RViz 物件框

2026-12-09，基準 `554b13ab0499f19f96f9f829a6499d0d7c4810b3`。修正 `20261209-143523-esqITx3a` 準備成功後被 NUC 拒絕的問題，並恢復同輪 RViz 的袋子三維框。啟動命令仍為：

```bash
"$HOME/.local/state/openarm-isaac-hand-1208/hardware/retail_grasp/openarm-cod-test" shelf-auto --start
```

## 啟動契約

CLI 在 `prepare` 後加入 `perception=temporal3d`，但 NUC 的 `shelf_stop.verify` 仍將此欄列為禁用，因而在發動前拒絕完整的 RGB-D 請求。現在只在自動上架接受明確的 `temporal3d`；未知模式、RGB-only、錯誤深度時戳、capture SHA 及其他禁用旗標仍拒絕。啟動測試改用真實的 shelf-stop 驗證器，涵蓋 CLI 加入感知欄位後的完整請求。

已將原輪封存資料複製到新的 NUC 暫存目錄，以真實 `host.run` 通過相同前置驗證；僅把發動邊界改為 `check_only=True`、替代測試用的操作心跳，接續 `Native check-existing`。PID 2600764、domain 0 的身分、五個控制器、16 軸回授及保持參考核對通過，退出碼 0。原輪紀錄未改寫，沒有送出運動或電源命令。

## RViz

原本 2D 袋子偵測存在，但 `ControlFeed` 模式停用了語意與點圖的關聯，所以 3D `objects` 為空；同時語意顯示存在時還會略過碰撞盒繪製。現在顯示 worker 將同曝光或相差最多 100 ms 的標註，以既有雙向 LK／RANSAC 逐物件對齊到點圖原始 JPEG，再從成功配準的 XYZ／UV 產生框。物件 ID 依原遮罩中心對應，避免 ID 數與遮罩元件數不一致時配錯。

快取最多 24 筆、2.4 秒；最新標註仍須在 0.48 秒內，ID 及中心差小於 18 px 的條件保留。無曝光關節、配準失敗或影像對齊失敗時不畫估計 3D 框。預覽 `World`、UV 解碼及光流都在獨立顯示 worker，預覽配準不寫控制 `metric` 或 `control-scene.json`。可選顯示資料損壞或 worker 失敗只清除框，不中斷控制場景。原控制用 RGB 選取、`World → ControlFeed.publish` 及 450 ms 時效條件維持。

藍色袋框／紅色手框與橘色控制碰撞區域分開繪製。此批沒有實際手部侵入測試；截圖與下列實測是袋子 `Pouch P1`。

![Actual RViz pouch bounding box](rviz-boxes.png)

最終程式在實際 domain 188 `/single_pouch/preview` 觀察 10.0 秒，收到 174 組含袋框的 MarkerArray，最大間隔 0.331 秒，小於 0.5 秒 marker 存活期；截圖直接擷取當時 RViz 視窗。先前非同步版本另觀察 20 秒、346 組、最大間隔 0.309 秒。原輪無 Native context，因此沒有產生控制場景檔，顯示框沒有給出動作許可。

隔離 Humble、無 CAN 與主機網路：476 項測試通過，兩項既有警告。回歸包含合法 Temporal 完整請求、未知模式及原有深度保護、半幀影像對齊、錯誤 ID 數、配準失敗不畫框、GUI 不等 worker、可選 UV 壞包仍可發布控制場景，以及 worker 例外後恢復。

[機器可讀摘要](validation.json)保存 capture、日誌和截圖 SHA；原始證據在本機 `~/.local/state/openarm-request-box-20261209/`。隔離重跑使用[同一 Humble 測試入口](../20261209-manual-domain/README.md#重跑)。實際移臂、整輪取放和停距仍未驗收。
