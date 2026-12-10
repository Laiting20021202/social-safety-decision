# 手動控制器的 ROS domain 接入修正

2026-12-09，基準提交 `65e6a7b03a448176c26fe650c18e13955fa95efd`。`shelf-auto` 原先把手動控制器限制在 domain 4，因而拒絕使用者正常啟動、未設 `ROS_DOMAIN_ID` 的 domain 0 控制器。現在由唯一且已核對的原生 manager 讀取實際 domain，缺值依 ROS 預設為 0；Native、關節回授及 `stop-all` 盤點沿用它。相機維持 domain 4，訂閱各用自己的 context，沒有轉送控制 topic。

保留 PID、啟動時間及外掛身分釘選。雙鏡來源、曝光與關節配對時限、關節界限及本輪驗路條件維持原值。`stop-all` 仍須現場輸入 `SUPPORTED` 才送 SIGINT；指定回合的 `stop-supported` 仍只關該回合自己啟動的驅動。接入現有控制器無須為了 domain 重啟它。

## 驗證與範圍

- 修正前的直接 rclpy 唯讀查詢確認 manager PID 2550698 在 domain 0、五個控制器均 active，16 軸 JointState 時戳持續前進。12:41 的 NUC 被動預檢中兩條 CAN 均有收送流量，新增錯誤與丟包均為 0；這不代表已驗證所有馬達健康。
- 控制器的 launch 紀錄顯示 12:44:26 收到 Ctrl+C，隨後正常退出。後續胸鏡深度取像成功，但走的是閒置編碼器查詢，資料不含 `existing_driver`；兩條相機串流正常，沒有在控制器退出後取得關節配對。`check-existing` 因已無原控制器而未完成，未重啟驅動或送出軌跡。
- 隔離 Humble、無主機網路與 CAN 裝置：461 項測試通過，兩項既有警告。新增測試使用真實 ROS contexts 驗證 domain 0／4 的關節訂閱，以及控制 context 在 0 時雙鏡 JPEG 仍能在 4 收到，reader 關閉後控制 context 保持有效。另驗證預設 domain 0 的 `stop-all` 身分盤點。

本機 Temporal MASt3R 唯讀暖機已恢復，持續產生即時輸出；當時控制器已退出，輸出標記 `matched_joints=false`、`motion_authority=false`。[先前 Thor／本機時效比較](../20261209-manual-thor/README.md)與 450 ms 控制期限維持原結論。這批尚未完成現有驅動的實機接管、動作及整輪取放驗收。

[機器可讀摘要](validation.json)保存測試環境、預檢計數和實機限制。原始資料位於本機 `~/.local/state/openarm-manual-thor-20261209/domain-attach/`；測試日誌位於其上一層 `domain-tests.log`。

## 重跑

在此工作樹根目錄執行，測試不連 CAN：

```bash
docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/repo:ro" -w /repo/hardware/retail_grasp \
  --entrypoint bash laiting-openarm-test:humble -ec '
    source /root/openarm/environment.sh 189 >/dev/null
    export PYTHONPATH="$PWD/single:$PWD:/repo/.agents/skills/openarm-can-diagnostics/scripts:${PYTHONPATH:-}"
    python3 -m pytest -q -p no:cacheprovider --ignore=sim3d
  '
```
