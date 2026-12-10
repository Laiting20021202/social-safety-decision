# Social Safety Decision

碩論 **Active Visual Perception and Dynamic Risk Assessment for Autonomous Robotic Manipulation** 的 OpenArm ROS 2 工作區。硬體測試入口使用 ROS 2 Humble 與 MoveIt，模擬環境固定 Isaac Sim 4.5.0。

## 目前的測試系統

**2026-12-09｜固定工位單包取放 `grasp-test`。** 工作站從實測關節姿勢驗路，先抬左腕觀察，再以右臂沿示教路線取袋、搬運、上架與退爪。手影響當段路線時暫停送出後續短段，取得新鮮淨空影像、確認停穩並重驗路線後續走。RViz 顯示胸鏡與腕鏡、Thor 場景點雲、貨架袋面、手框和隨右爪移動的持袋框。

| 要做的事 | 入口與適用範圍 |
|---|---|
| 唯讀預檢單包路線 | `./hardware/retail_grasp/openarm-cod-test grasp-test --preview`。從工作站執行，需要現場相機、關節回授與示教資料。[前置條件與測試手冊](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| 準備現場試車或查看接線 | [實機啟動與支撐條件](hardware/retail_grasp/NOTES.md) · [NUC、工作站、Thor 與 ROS 2 話題](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取) |
| 查既有控制器直連、Temporal 請求與 RViz 盒框的證據 | [手動控制器接入](results/shelf_restock/20261209-manual-domain/README.md) · [啟動預檢](results/shelf_restock/20261209-manual-start/README.md) · [Thor 量測](results/shelf_restock/20261209-manual-thor/README.md) · [請求驗證與 RViz 截圖](results/shelf_restock/20261209-request-box/README.md) |
| 區分其他取放入口 | [`shelf-auto` 與 `shelf-stop`](hardware/retail_grasp/README.md#shelf-auto-固定工位自動上架) · [`single-pouch` 觀測與候選預覽](hardware/retail_grasp/single/README.md) |

12 月 9 日的搬運回放保留 22／22 個示教搬運點，袋底相對層板的峰值由 165.19 mm 降到 59.00 mm，通過 5,835 個搬運至回垂姿的軌跡取樣。前版實機曾抬袋，搬運時中止。新版的完整實機取放、暫停後續走與停距仍待現場驗收。[回放條件與證據位置](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)

現場控制使用 NUC `openarm-dev` 內既有雙臂驅動。工作站由 DDS 接收 `/joint_states`，直接發布 JTC 軌跡，控制 domain 預設為 4，可用 `OPENARM_CONTROL_DOMAIN` 指定。胸鏡和左腕鏡的相機介面維持 domain 4，`fixed_left` 是腕鏡沿用的 ROS 名稱。Thor 透過 SSH 接收配對影像與關節資料，供工作站 RViz 顯示重建結果。[系統介面](docs/ARCHITECTURE.md#固定工位單包取放測試)

### 離線迴歸

在 repo 根目錄用實驗室既有的 `laiting-openarm-retail-offline:humble` 映像執行，容器使用唯讀 checkout 與隔離網路。映像包含 `/opt/right-curl` 的 OpenArm URDF。

```bash
docker run --rm --network none \
  --mount "type=bind,src=$PWD,dst=/w,readonly" \
  -w /w/hardware/retail_grasp --entrypoint /bin/bash \
  laiting-openarm-retail-offline:humble -c '
    source /opt/ros/humble/setup.bash
    export AMENT_PREFIX_PATH=/opt/right-curl:$AMENT_PREFIX_PATH
    export PYTHONPATH=/w/.agents/skills/openarm-can-diagnostics/scripts:$PYTHONPATH
    export PYTHONDONTWRITEBYTECODE=1
    python3 -m pytest -p no:cacheprovider -q test_*.py single/test_*.py
  '
```

Isaac 三包模擬另需固定版本的場景研究檔與站點素材。[站點版本、相依項目與重跑指令](hardware/retail_grasp/sim3d/README.md#重跑)

12 月 10 日在上述 ROS 2 Humble 隔離環境重跑，單包與貨架取放套件 **513 項通過**。補入模擬手冊所指定的 `ca52181` 研究版本，再納入 `sim3d/test_*.py`，合計 **723 項通過**。

## 研究與驗證資料

| 主題 | 從這裡開始 |
|---|---|
| 研究索引與下一輪驗收 | [重跑入口、資料與成果](research/README.md) · [交接紀錄](HANDOFF.md) |
| 示教、IK、Temporal MASt3R 與 MoveIt | [共用運動架構與可編輯圖](results/motion_architecture/README.md) · [詳細模型圖](results/motion_architecture/details/README.md) · [雙語圖說與參數](results/motion_architecture/details/captions.md) |
| 取放模擬與障礙研究 | [Isaac 貨架模擬](hardware/retail_grasp/sim3d/README.md) · [物件融合與雙鏡探測](research/object_scene_fusion/README.md) · [RGB-only 上架研究計畫](research/rgb_only_restock/README.md) |
| 示教、權重與相機配置 | [雙 RGB-D 示教](hardware/hand_guided/README.md) · [三包取放模型與軟袋場景](results/three_bag_imitation/README.md) · [相機外參研究](research/camera_extrinsics/README.md) |
| 參考文獻 | [PDF 版本、校驗碼與 BibTeX](參考資料/README.md) |

## 建置與歷史實驗

| 要找的資料 | 入口 |
|---|---|
| ROS 2 套件與 Docker 建置 | [Docker／Compose 與 Sim-to-Real](docs/DOCKER.md) · [系統介面](docs/ARCHITECTURE.md) · [程式索引](docs/CODE_MAP.md) |
| 2026-11-26 胸鏡人手侵入實驗 | [Isaac 重跑手冊](hardware/isaac_curl/README.md) · [影片與量測](results/isaac_chest_curl_2026-11-26/README.md) · [當時的 ROS 2 資料流](docs/figures/2026-11-26-chest-curl-ros2.png) · [彎舉實機接入](hardware/right_curl/README.md) |
| 早期 Gazebo、Isaac LAN、Koch 與 Tidybot | [歷史操作手冊](docs/history/2026-10-15-host-workflows.md) · [歷史交付](docs/DELIVERABLES.md) |

## Git 與協作

`main` 為整合線。同一項工作沿用原 PR。合併後核對遠端 `main`、原分支 SHA 和復原點再清理。[版本控制、歷史分支與檢查指令](docs/BRANCHES_AND_PROGRESS.md) · [GitHub 分支](https://github.com/Laiting20021202/social-safety-decision/branches) · [GitHub 提交圖](https://github.com/Laiting20021202/social-safety-decision/network)

研究方法與基線查核由 `research_scout` 支援，交付前由 `project_steward` 查核文件、資料流與測試證據。執行 `python3 scripts/install_research_skills.py --install` 安裝固定版本的研究與 Isaac Sim 技能。提交前執行 `python3 scripts/check_delivery.py --staged`。[代理設定](.codex/agents/) · [技能版本](.agents/skills/skill-sources.lock.json)
