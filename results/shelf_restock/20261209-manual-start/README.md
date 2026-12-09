# 既有控制器直接啟動與 candump 部署修正

2026-12-09，基準 `e524113274be43639903de85f548ed371fb419f6`。現場已開啟控制器時，工作站可執行：

```bash
"$HOME/.local/state/openarm-isaac-hand-1208/hardware/retail_grasp/openarm-cod-test" shelf-auto --start
```

此命令授權本輪沿用既有原生控制器，省去 `READY`／`GREEN` 人工輸入及重複的來源／依賴盤點。預設接入雙鏡偵手與 Temporal。取像與執行均要求唯一的 `openarm-dev` 控制器；若已退出，直接結束本輪，不查詢停用編碼器、不復原 CAN、不新啟動驅動。保留同輪身分、回授、界限、驗路、感知時效與停送；終端的 `RED`、Ctrl+C 及 `stop-all` 仍有效。完成或中止後保留手動驅動。原本的 `--verify-led --hand-stop` 繼續使用互動確認。

## 修正

13:40 的失敗已接入 PID 2600764、domain 0，隨後因 `/tmp/one-bag-*/candump` 未部署而退出，與控制器啟動和手臂起姿無關。取像現在與 native stage 共用 `host.stage_candump`，把 NUC host 的可執行檔帶入本輪容器目錄。已確認該檔可在既有容器執行，並取得 16 軸持續更新的使能回覆。

整體準備另發現左爪約 −0.47 mm 的閉合零位殘差：起步回授本已容許至 −2 mm，但規劃器直接以此值檢查 URDF 下限 0，導致 `joint outside V10 bounds`。現在僅在 active 的私有 `Planning.q` 中，將左爪 `[-0.002, 0)` m 的值用閉合下限 0 建模；原始請求與 `measured_joints` 保留，沒有左爪控制命令。離線規劃與執行時 worker 共用此處。更大負值、非有限值、上界、右爪及其他路線界限仍拒絕。

## 驗證

- 同一個手動 PID 2600764、啟動 tick 26706616、domain 0、stock 外掛完成被動取像；`check-existing` 退出碼 0，五個控制器及兩個硬體元件 active，既有保持參考值檢查通過。未發送運動或電源命令。
- 新鮮 `prepare --shelf-auto` 完成 353 點固定工位複核、0.7468° 胸鏡修正及 8,038 次狀態檢查；保留 22／22 示教搬運點，包含退爪和雙臂回程。這是規劃驗證，未實際執行取放。
- 雙鏡來源的 15／15 組曝光均配到實際 domain 0 關節，曝光與關節差最多 4.52 ms；metric relay 收到雙鏡及 32 筆關節歷史。本機 Temporal 暖機使用本次 capture 與修正外參，已產生 `matched_joints=true` 的即時結果，唯讀服務仍標記 `motion_authority=false`。部分結果超過 450 ms，控制端仍拒收過期資料，詳見[數據](validation.json)。
- 隔離 Humble、無 CAN 與主機網路：471 項測試通過，兩項既有警告。新測試涵蓋無輸入的 CLI、無 `GREEN` 的既有保持確認、無 owner 時禁止新驅動／主動查詢、`RED` 與 Temporal 心跳、左爪殘差及執行時 worker 重驗。

[驗證摘要](validation.json)列出 capture SHA 與測試日誌 SHA。原始證據在本機 `~/.local/state/openarm-manual-start-20261209/`，完整路徑資料在 `qualified/active-data/`。測試重跑沿用[隔離 Humble 指令](../20261209-manual-domain/README.md#重跑)。新入口的實際動作、整輪實物取放及停距仍待現場驗收。
