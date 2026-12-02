# OpenArm 碩論研究

收到任務時，依下表自行選用技能並先讀各自的 `SKILL.md`。若任務同時涵蓋數項工作，選用各階段所需的技能。Open Paper Skills、NVIDIA 技能與 Excalidraw 統一存放於本專案的 `.agents/skills/`，在 Codex 的 Skills 頁面歸入「碩論」專案。

## 每個子任務自動分派技能

- 在開始每個子任務、切換工作種類或從模擬轉實機時，重新依下表選技能；不要只在整個對話開始時選一次。同一技能已讀且未更新時可沿用內容，第一次使用時簡短告知使用者。
- 修改程式、設定或技能文件時，開始與收尾都搭配 `git-safe-sync`；只讀問答不建立空提交。技能調整另外使用系統 `skill-creator`，搜尋或安裝技能使用系統 `skill-installer`。
- 實機子任務一定先讀 `openarm-hardware` 與 `openarm-can-diagnostics`，執行當次主機的唯讀 CAN 預檢；介面、供電、控制程序或控制器狀態變動後重做。純離線程式修改或模擬不用連接實機，交付時明確標記尚未做實機驗證。
- 自動分派指選用與執行技能流程，不代表每次都建立子代理。需要子代理時遵循當次使用者授權與適用技能指示。
- 專案技能位於 `.agents/skills/<name>/SKILL.md`。先檢查路徑是否存在；缺失時搜尋已安裝位置，必要時補裝，不得宣稱未讀取的技能已執行。外部技能的通用範例不取代本檔及現場已驗證設定。

| 任務 | 技能 |
| --- | --- |
| 程式／設定／技能變更的備份、測試、commit、push、PR 與復原 | `git-safe-sync` |
| Git 分支、worktree、衝突、bisect、reflog 或復原調查 | `git-safe-sync`、`git-advanced-workflows` |
| GitHub Actions 檢查失敗 | `gh-fix-ci`，修復後接 `git-safe-sync` |
| 處理本次 PR 的審查意見 | `gh-address-comments`，修復後接 `git-safe-sync` |
| OpenArm 實機、CAN-FD、馬達、編碼器、控制器或「手臂不動」 | `openarm-hardware`、`openarm-can-diagnostics` |
| 找文獻、相關方法或原始出處 | `paper-search` |
| 擬定研究問題、基線、消融、評估指標或實驗流程 | `research-bible` |
| 製作論文方法圖、架構圖或圖文摘要 | `codex-paper-figure-skill` |
| 製作 draw.io 學術圖或依實驗資料繪製統計圖 | `drawio-paper` |
| 製作或更新 Excalidraw 圖 | `excalidraw-diagram` |
| 整理論文知識庫、閱讀紀錄或比較筆記 | `paper-wiki-manager` |
| 製作有原文證據定位的互動式論文導讀 | `explain-paper-html` |
| 維護採用 OpenPaper 專案模板的研究專案 | `research-project-manager` |
| 交接跨對話的工作或接續既有交接 | `session-handoff` |
| 胸口或腕上 RGB-D、相機內外參、深度或合成資料 | `isaac-camera`、`isaac-sim-sensor`、`spatial-reasoning`、`data-collection-sim` |
| 模擬 ROS 2 橋接、影像、點雲或關節狀態話題 | `isaac-sim-ros2-bridge` |
| URDF/USD 匯入、雙臂關節、碰撞或接觸 | `urdf-mjcf-to-usd-conversion`、`usd-articulation`、`physics-simulation` |
| 抓取姿態、IK、避障或運動規劃 | `manipulation-ik`、`motion-generation` |
| Headless Docker、出圖、故障排查或驗證 | `isaac-sim-headless-deployment`、`isaac-sim-rendering`、`isaac-sim-troubleshooting`、`isaac-sim-validator` |

依使用者指定的成果選擇格式。若只要求論文插圖，優先使用 `codex-paper-figure-skill`。若只要求實驗結果統計圖，優先使用 `drawio-paper`。以 `research/` 和 `results/` 中的現有材料核對方法與數值，保留其目錄結構。

流程圖、系統架構圖與模型結構圖的圖內文字統一使用英文，包含圖名、圖例、節點與連線標註。

文獻搜尋腳本使用 `uv run`。研究專案管理及論文知識庫的 Python 腳本需要 Python 3.11 以上，可用 `uv run --python '>=3.11'` 執行。

## Git 與 GitHub 自動收尾

使用者已授權本專案每次完成程式或設定變更後，自動檢查、整理本次提交、推送 `origin` 的工作分支，建立或更新 PR，並在下述驗證通過後直接合併到 `main`。不必為這些例行步驟重複確認。以現有 remote 為準，新增分支用 `codex/` 前綴；未完成時可保留草稿。

先保留 dirty worktree 與 staging 狀態，建立並實際驗證可還原的 checkpoint。只提交本次負責的檔案／差異，不能使用 `git add .` 把既有研究資料或他人修改混入。若工作區混有既有變更，優先用獨立 worktree 整理交付。GitHub 連接工具優先，`gh` 可用時作備援；本機沒有 `gh` 不代表 GitHub 連接失效。

檢查通過後做原子提交、正常 push、核對遠端 commit，PR 說明記錄行為、測試與復原方式。合併前再次核對本次 diff、測試對應的最新 head SHA、base 為 `main`、可合併狀態及審查結果。必要檢查與必要審查必須完成且通過；有失敗、待完成檢查、未解決的阻擋意見或衝突時先處理。若確實未設定 CI，記錄此事並以相關本機測試、差異檢查與已驗證復原點作為依據，不把沒有 CI 說成 CI 通過。

條件滿足時將草稿轉 ready，透過一般 PR merge API 合併，預設採 squash 並綁定已驗證的 expected head SHA；若 head 改變就重新檢查。不得略過分支保護或審查要求。合併後驗證 GitHub 的 merged 狀態、merge commit 與遠端 `main`，保留可 revert 的 commit。檢查失敗時保留 checkpoint，修復本次範圍內的問題；若缺憑證、網路、必要授權或外部依賴，保留本機成果並具體報告未完成項目。自動合併不包含刪除遠端分支、force push、改寫共享歷史或部署到實機，也不覆蓋其他 worktree 的未提交修改。

GitHub 帳號為 `laiting20021202`。本機 token 存在作業系統 Secret Service 鑰匙圈，透過僅限此 repository 的 Git credential helper 取用；專案只記錄帳號、取得方式與權限規則。不得將 token、密碼或含憑證 URL 寫入專案、Git 歷史、PR 或輸出紀錄。維護方式見 `.agents/skills/git-safe-sync/references/github-auth.md`。

復原用隔離目錄驗證的 bundle、staged/unstaged patch 與未追蹤檔案備份；已分享提交用 revert。不得以 reset --hard、clean -fd 或覆蓋現有目錄作例行清理。忽略檔、獨立巢狀倉庫、外部資料及硬體狀態不會因 Git checkpoint 自動受保護，須在 manifest 與交付中記錄範圍，不能承諾不存在的備份。

## 實機 CAN 與故障定位

唯讀檢查可隨已授權的硬體診斷自動執行，先確認真正連接 CAN 的主機及 namespace；不能在沒有 CAN 的工作站檢查後推論 NUC 故障。實機基線：右臂 `can0`、左臂 `can1`，CAN-FD 1 Mbit/s 仲裁、5 Mbit/s 資料，ROS 2 Humble。NUC 常駐 `openarm-dev` 的原生雙臂與貨架取放使用 `ROS_DOMAIN_ID=4`，工作站 RViz 同為 4，詳見[實機啟動筆記](hardware/retail_grasp/NOTES.md)。舊 detour gateway 與其流程使用 domain 88。以當次程式、設定與現場回報核對，不能套用別台 OpenArm 的零點、夾爪行程或增益。

每次先保存介面狀態、錯誤計數的前後差、既有 CAN 訂閱者、控制程序及 gateway/ROS 狀態。診斷依「主機／USB → CAN link → 馬達 ID 與回授 → ros2_control → 軌跡／MoveIt／安全條件 → 負載與增益」逐層定位，列出確定證據、候選原因與下一個區分測試。無流量不等於馬達壞掉；已有 gateway 的 CAN 訂閱者不等於重複控制器；`inactive` 軌跡控制器可能是預設安全狀態。

本次技能設定授權不等於實機動作授權。重設 CAN、發送 CAN query/control frame、recover-feedback、改馬達參數、控制器切換、重啟 gateway、斷電或動作測試，須有當次涵蓋該動作的實機授權及現場支撐／淨空條件；既有授權若已涵蓋，不重複詢問。不能為了診斷搶占運行中的 CAN，也不能停用承重手臂。詳細步驟與紀錄格式見 `openarm-can-diagnostics`。

## Isaac Sim 版本與驗證

專案基線是根目錄 [Dockerfile](Dockerfile) 固定的 Isaac Sim 4.5.0，避障工作流使用 ROS 2 Humble 與 MoveIt。已安裝的 NVIDIA 技能取自 Isaac Sim 6.2.0，適合參考工作流程與驗證方法。實作前核對範例中的 API、擴充套件、ROS 2 介面與 CLI 參數是否適用 4.5.0。修改版本、物理後端或規劃器屬於明確的遷移任務。

依任務先讀專案現有的啟動與驗證說明。避障看 [hardware/isaac_detour/README.md](hardware/isaac_detour/README.md)，停臂與恢復看 [hardware/isaac_curl/README.md](hardware/isaac_curl/README.md)，貨架補貨看 [research/retail/README.md](research/retail/README.md)。模擬任務使用對應的本機模擬入口與驗證腳本。實體設備操作需要獨立授權。

## SSH 測試主機

本機的 `~/.ssh/config` 已設定下列別名，Codex 可用 SSH 公鑰執行非互動式指令。

| SSH 別名 | 遠端帳號與位址 | 連接埠 |
| --- | --- | --- |
| `thor` | `hrc@192.168.0.186` | 22 |
| `tidybot_openarm` | `hrclab@192.168.0.218` | 22 |

```bash
ssh -T -x -o BatchMode=yes thor 'hostname; id -un'
ssh -T -x -o BatchMode=yes tidybot_openarm 'hostname; id -un'
```

`thor` 的別名已啟用信任的 X11 轉送。執行純命令列工作時可用 `-x` 關閉轉送。
