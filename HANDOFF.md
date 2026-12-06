# Handoff — RGB-only stocking research

Commits and diffs live in Git: `git log` / `git show`.

## Active Work

- [x] ~~查核指定研究並保存原文~~ — 10 PDF 與兩項專案來源，版本、頁數、SHA-256 及 BibTeX 見 [參考資料](參考資料/README.md)。PDF 和來源快照是本機忽略檔；乾淨 checkout 可依索引重取 PDF。
- [ ] P0 輸入契約與 P1 RGB 幾何離線驗證 — 依 [接續計畫](research/rgb_only_restock/README.md) 新增 t0-only `DepthGate` 與回放比較；先核對胸口固定＋左腕機載安裝、實際腕鏡 namespace 與曝光時刻 FK。驗收為工作期間方法讀取感測深度零次、相機座標/時序核實、留出區域誤差及 4060 Ti p50/p95/顯存可重算。尚未實作或啟動實驗。

### Next session

- Focus: 先核對胸口固定＋左腕機載相機與曝光時刻關節回授，再用匹配此座標鏈的資料比較持續 RGB-D、t0 靜態地圖、DA3 metric 及現有真正 RGB temporal 模式，保持同一評分器；固定左側歷史資料另列。
- Suggested skills: `paper-search`、`research-bible`、`git-safe-sync`；進入相機、模擬或硬體子任務再選對應技能。

## Decisions

| Decision | Default taken | To reverse |
|---|---|---|
| 研究輸入 | 初始化一組同步深度快照，之後只用 RGB/標定/關節與夾爪回授；RGB 預測深度允許並標來源 | 使用者變更觀測條件，另列比較組 |
| 相機 | 胸口固定＋左腕機載 RGB；`T_B_W(t) = T_B_H(q(t)) × T_H_W`。固定安裝幾何在製造/裝配階段驗證，正常換工位不要求七點/Tag 重標；本次尚未完成實機安裝驗收 | 支架/設備幾何或相機配置改變時重新驗證設備；歷史固定左側/桌台資料不得冒作腕鏡 |
| 主動觀察 | P3 比較固定腕姿與實際主動腕姿，兩組 t0 後皆只用 RGB；CVG 使用同場景狀態反事實渲染，與任務成功分開 | 沒有實際相機運動或無法建立反事實對照時，不宣稱主動視角 CVG 增益 |
| 實作順序 | 現有技能與幾何可行性先行，再比較 diffusion，柔順另列子任務 | 有配對證據顯示其他瓶頸主導時更新研究記錄 |
| VoxWAM | 使用者確認名稱；保存專案來源，正式 PDF 尚未找到 | 作者公開原文後補版本、PDF 與書目 |

## Deviations from the plan

接續計畫採胸口固定＋左腕機載並自含腕鏡座標鏈；歷史固定左側資料另列。無新訓練、模擬、CAN、控制器更動或實機操作；本次僅研究規劃及文獻保存。既有 RGB-D 成果不能標成新 RGB-only 結果。

## Intentionally not done

未下載大型模型權重或部署推論。完全遮擋且可能移動的人手沒有可保證的新位置；未知狀態保持，不以生成幾何宣告淨空。實機接續遵守 AGENTS 的本次授權與預檢規則。
