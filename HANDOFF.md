# Handoff — 抬腕三包觀察與物件融合

提交與差異以 `git log`、`git show`、`git diff` 為準。

## Active Work

- [x] ~~新版抬腕三包單設定驗收~~ — `24-1x-LKYTfjPe` 三包獨立 PhysX 計分通過，九次階段檢查皆保留初始抬腕位，沒有觸發重選。仍為 Temporal MONITOR，詳見[模擬入口與證據](hardware/retail_grasp/sim3d/README.md)。
- [ ] 物件融合配對驗證 — 依[研究紀錄](research/object_scene_fusion/README.md)比較 Temporal 原版、單張 mask、影片 ID 及外來人手 veto。驗收需同曝光／時戳、遮擋反例與獨立標註，再考慮接入控制。
- [x] ~~固定真人影像比較與裁切搜尋回歸~~ — [三個 profile](results/object_scene_fusion/real-hand-search-probe.json)共 63 次離線推論，任一手為 7／12、10／12、10／12，新增完整搜尋找回 813 的右下接觸手框，406 兩接觸手保留。10 項 sim3d 測試通過，340／380 仍漏、兩張胸鏡盲區無偵測，未驗完整手部召回或控制。

### Next session

按[研究紀錄](research/object_scene_fusion/README.md)接續處理 340／380 漏檢、完整手部標註及側鏡三維校準。原始兩 profile 與三 profile 重跑的時間分開保存，不作控制期限。真人資料只有影像級正例，雙目改善來自獨立 Isaac 校準探測，兩者不可混用。抬腕重選仍需受控退化試驗。

## Decisions

| Decision | Default taken | To reverse |
|---|---|---|
| 研究輸入 | t0 一次深度，後續 RGB、標定與同步 FK。[接續計畫](research/rgb_only_restock/README.md)、[相機設計](research/camera_extrinsics/README.md)與[文獻](參考資料/README.md)保留 | 使用者變更輸入條件時另列比較組 |
| 抬腕觀察 | 保留選中視角，在 approach／carry／return_wrist 前用獨立 fixture-only MoveIt 驗完整右臂樣本與左臂連接 | 配對試驗支持其他觀察策略後更新 |
| 三包控制 | 繼承研究仍含模擬袋姿，Temporal 為 MONITOR，觀察幾何預檢沒有障礙控制權限 | 完成閉環對照與獨立驗收後另批接線 |
| 物件所有權 | 追蹤 ID、共同移動、當幀遮罩及外來人手證據分開，重疊未知時另找腕鏡視角 | 有實際遮擋標註與完整反例測試才調整 |
| 手框搜尋 | 模擬 bridge 的 --hand 掃整張及原有三個裁切區，保留跨裁切重疊框聯集，其他呼叫者預設維持舊行為 | 有配對召回與延遲證據才更改，框數不當手數 |

## Deviations from the plan

啟發式持袋遮罩未過負例，已移出預設程式。官方 EdgeTAM 固定 ID 在四幀合成遮擋試驗吞入 96.57% 人手像素。同曝光離線融合雖把 706 個前景點降為 43 個，仍留一個盒。精選結果與反例見[研究紀錄](research/object_scene_fusion/README.md)。

已補真人介入正例，無像素真值或控制驗證。[雙目探測](results/object_scene_fusion/stereo-probe.json)在兩個 Isaac 曝光中，用已知基線把已放袋面的誤差中位數從 33.62 降至 20.51 mm，全圖尾端誤差仍大，沒有部署到控制。

## Intentionally not done

尚未整合自動語意、物件關係或完整三維速度，沒有共同 backbone 或聯合訓練。本批沒有實體動作或 sim2real 驗收。原始資料與模型維持私有，舊備份遷移收據留在 `~/.local/state/openarm-recovery/`，不把清理或搬動資料當成下一步預設動作。
