# OpenArm 碩論工作規則

## 任務分工

每個新任務由主代理啟動一個 `research_scout`，給它問題、範圍和已知入口。在它查核時可並行進行可逆的盤點。決定新方法、介面或耗時實驗前，先讀它的結論。簡單維護查本地實作和官方文件即可；涉及研究方法、基線或「最佳」時，查當期一手文獻並比較資料、指標及部署條件。沿用同一任務的查核結果。

每批編輯完成後、提交前，主代理啟動或續用 `project_steward`。它負責整理此次檔案、同步 README／架構圖、檢查驗證證據與差異。主代理再檢查它的改動、跑測試及處理 Git。兩個角色配置位於 `.codex/agents/`。介面只有 `task_name` 時，將相應 TOML 的 `developer_instructions` 連同精簡任務交給子代理。只有主代理負責分派。若角色無法執行，說明原因與實際完成的查核。

## 技能與研究資料

- 修改程式、設定或技能前後使用 `git-safe-sync`。工作樹、衝突或歷史調查搭配 `git-advanced-workflows`。調整與安裝技能分別使用系統 `skill-creator`、`skill-installer`。切換工作類型時重新選用，已讀且未變的技能可沿用。
- 找論文用 `paper-search`（腳本以 `uv run` 執行），設計基線、消融與評估用 `research-bible`。論文圖用 `codex-paper-figure-skill`，統計圖或 draw.io 用 `drawio-paper`，跨對話交接用 `session-handoff`。
- OpenArm 實機流程改用 Isaac 測試時，一律套用 `openarm-sim-parity`。共用原工作站、Thor、RViz 與任務程式，只切換感測及致動端。
- RGB-D 與合成資料依問題選 `isaac-camera`、`isaac-sim-sensor`、`spatial-reasoning`、`data-collection-sim`。ROS 2 模擬橋接用 `isaac-sim-ros2-bridge`。模型、關節與物理用 `urdf-mjcf-to-usd-conversion`、`usd-articulation`、`physics-simulation`。抓取與避障用 `manipulation-ik`、`motion-generation`。無視窗執行、渲染、排障、驗證各用對應的 `isaac-sim-*` 技能。
- 研究入口見 [研究索引](research/README.md)。方法與重跑入口放在 `research/`，可核對的精選結果放在 `results/`，原始錄影、權重、建置產物留在既有忽略目錄。維持資料與重播程式的相對路徑。圖內的節點、群組、連線與圖例使用英文。

## Git 交付

- 每個可交付變更共用一個範圍明確的 PR。先對照遠端與既有 PR；同一項工作的修正繼續推到原分支。只有新的獨立交付才從最新 `origin/main` 開短期分支，以類型和子系統命名，如 `fix/retail-grasp-feedback`。本地暫存 worktree 可用 detached HEAD。
- 每個更新提交同步修改根 `README.md` 內相應的入口、行為、驗證結果或文件連結。改介面、部署或資料流時同步英文流程圖，標出主機、容器、資料方向與實際介面名稱。提交主旨寫子系統和具體改變，內文交代原因與測試。
- 使用者已授權備份、隔離修改、正常推送、PR 驗證與合併。提交前執行 `python3 scripts/check_delivery.py --staged` 與對應套件測試。合併前核對最新 head、base、必要 CI／審查、未解決意見及復原點。使用一般 PR squash merge 綁定已測 head。
- 使用者已授權清理已驗證合併的任務分支。先確認 GitHub merged、合併 SHA 已進遠端 main、分支仍是已驗證 head、其他開啟的 PR 未使用它，再保存可還原的來源 SHA 並以普通 Git 刪除該遠端引用。保留歷史線、草稿及未發表提交。詳見 `git-safe-sync`。

## 平台與實機

[Dockerfile](Dockerfile) 固定 Isaac Sim 4.5.0，ROS 2 Humble 與 MoveIt。NVIDIA 技能來自 6.2，必須對照 4.5 API、擴充與 CLI。停臂模擬見 [Isaac Curl](hardware/isaac_curl/README.md)，避障與貨架研究使用該工作區已驗證的入口。

每次 OpenArm 運作前，以[使用者指定的 A–F 原圖](results/motion_architecture/details/temporal-mast3r-runtime-reference.png)為本次 runtime 對齊依據，保留[原始指令與圖像 SHA](results/motion_architecture/details/temporal-mast3r-runtime-reference.json)，對照[當前實際接線](docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收)。逐輪記錄 A 的曝光／校正／FK、B–D 模型與因果記憶身分、E 的同曝光 hand voxels／3D boxes 和 pouch evidence，以及 F 的剩餘 arm／gripper／pouch route 版本、掃掠檢查與停止／續跑原因；RViz 須對齊該圖及指定 demo。F 是「E 的 3D hand box ＋ MoveIt 剩餘掃掠 → swept-volume check」，不得擅加整張 Temporal scene 必須送進 MoveIt、或新鮮雙 RGB 無手仍必須等待 Thor 的要求。陽性手的未知／過期 3D 仍須停止。缺少 F 接線證據時，不得把全 workspace AABB、直接 RGB 停臂或僅 RViz 顯示當作完成 A–F。圖稿不得為迎合程式而改動；缺口及下一步見[可靠度查核](research/field_reliability/README.md)。

新 NUC 使用 `tidybot_openarm_new`、`openarm-dev-lab` 及 `/openarm_dev_lab`；其已選實驗 profile 為右臂 `can1`、左臂 `can2`，`can0` 屬底座。必須依當輪 live URDF、實際接線與控制程序重新核對，不得套用下方舊 NUC 的 `can0`／`can1` 對應或遷移容器的 domain 92 到實驗控制 domain 4。

實機子任務先讀 `openarm-hardware` 和 `openarm-can-diagnostics`，在真正連 CAN 的主機／namespace 做本次唯讀預檢，保存介面、計數前後差、訂閱者、控制程序和 ROS 狀態。供電、介面、gateway 或控制器變動後重做。右臂 can0、左臂 can1，CAN-FD 仲裁 1 Mbit/s、資料 5 Mbit/s。NUC 常駐 openarm-dev 與貨架 RViz 使用 domain 4，舊 detour gateway 使用 88。以[實機啟動筆記](hardware/retail_grasp/NOTES.md)及當次紀錄為準。

CAN 發送／重設、改參數、控制器切換、重啟、斷電與動作須有本次授權和現場支撐／淨空。保留承重手臂與既有控制器的狀態。離線修改交代實機驗證範圍。CLI 測試透過本機 SSH 別名 `thor`、`tidybot_openarm`，用 `-T -x -o BatchMode=yes`；位址以使用者的 SSH 設定為準。
