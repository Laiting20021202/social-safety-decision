# 鱈魚香絲側夾上架｜舊軟袋重播

[影片七段與擋板配置](FIELD.md) · [接觸、動作與失敗案例](../../results/cod_seven/README.md)

本版取消預折側封邊，撤下舊香絲方案的實機啟動入口。水瓶七步程式保留原樣。水瓶移走，機器人與層板固定。右爪從袋子右側進入，兩指夾住有填充物的部分。取料位置可以在原相機視野外。影片以左腕到達原觀測位置為起點，另以水瓶那輪的左右臂紀錄檢查抬腕與最後放下的路徑。右臂軌跡共 30.87 秒，連同開合、等待與收手後觀察為 35.22 秒。影片以原速重播，共 1,057 幀，30 fps 下片長 35.23 秒。

## 工作站離線資料流

此處只列本輪實作細節。灰色方塊都是工作站本機處理，沒有遠端容器、網路、ROS topic 或馬達命令。圖下是 Isaac 的側夾、進架及鬆爪畫面。

```mermaid
flowchart TB
    subgraph WS["Workstation · offline processes"]
      A["Load recorded poses"] -->|"session.json · monitor.log · native.urdf"| B["Plan joint motion"]
      B -->|"plan.json · TCP poses and fixture dimensions"| C["Simulate compliant contact"]
      B -->|"plan.json · joint curves and timing"| D["Check motion and placement"]
      C -->|"trace.npz · band poses, pad poses and contacts"| D
      D -->|"validated plan and trace files"| E["Render trajectory replay"]
    end
    classDef offline fill:#f1f1f1,color:#000,stroke:#555
    class A,B,C,D,E offline
    style WS fill:#fff,stroke:#888,color:#000
    linkStyle default stroke:#555,color:#000
```

![Isaac Sim replay of the side grip, transfer and release](../../results/cod_seven/replay.jpg)

## 重跑單一軌跡

在儲存庫根目錄執行。要有本機水瓶七步原始副本、`~/.local/state/laiting-seven/20261219-134859-164007` 和同層 `monitor.log`。原生 URDF、碰撞網格、相機標定、SRDF 和實驗紀錄是工作站資產。主機使用 Pinocchio、SciPy、MoveIt Humble。物理與 RTX 使用本機 Isaac Sim 4.5.0。影片另外需 trimesh、pycollada、Pillow、Noto CJK、Lato 和 FFmpeg。

```bash
set -e
code="$PWD/research/cod_seven"
out="$(mktemp -d)"
seven="$HOME/Desktop/laiting/seven_step"
srdf="$HOME/Desktop/laiting/碩論/outputs/new-nuc-right-reach-IueCIuge/plan/robot.srdf"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$code/plan.py" "$seven" "$out/plan.json"
"$HOME/isaacsim/python.sh" "$code/isaac_contact.py" "$out/plan.json" "$out/trace.npz" 230
python3 "$code/evaluate.py" "$out/plan.json" "$out/trace.npz" "$out/contact.json"
(
  source /opt/ros/humble/setup.bash
  cmake -S "$code" -B "$out/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$out/build" --target clearance -j2
)
LD_LIBRARY_PATH="/opt/ros/humble/lib:$LD_LIBRARY_PATH" python3 "$code/verify.py" \
  "$seven" "$out/plan.json" "$out/trace.npz" "$srdf" "$out/build/clearance" "$out/motion.json"
SEVEN="$seven" SOFT_TRACE="$out/trace.npz" python3 -m unittest discover -s "$code" -p 'test_*.py'
python3 "$code/replay/run.py" "$seven" "$out/plan.json" "$out/trace.npz" "$out"
echo "$out/OpenArm_cod_soft_Isaac.mp4"
```

`replay/run.py` 只重播這次固定的軌跡與第 230 組材料。中間 RGB 需要約 4 GB。另測材料時更換 `isaac_contact.py` 的最後一項為 231、232 或 839110，並分開保存軌跡與報告。`evaluate.py` 有一項失敗就傳回非零狀態。架高敏感度測試只將 JSON 中 `shelf`、`front_stop`、`rear_stop` 的 `center[2]` 各加 0.008，以相同的 `json.dumps` 輸出並重跑接觸與碰撞檢查。

## 驗證範圍

- `plan.py` 以關節 3 固定為 −1.505 rad 的分支解右手作業區 IK。空手抬臂、回位使用同一條繞開架緣的曲線。關節 1–6 限 0.40 rad/s，第 7 軸限 0.32 rad/s，加速度限 0.65 rad/s²。工具速度限制為 0.30 m/s 和 0.45 rad/s。不是馬達設定值。
- `isaac_contact.py` 沿用 [Packet](../three_bag_imitation/soft_packet.py) 和 [Laminate](../three_bag_imitation/thin_pouch/laminate_body.py) 原檔。七段自由動態複合凸包由六個扭簧連接，保留舊包裝等效內襯抗彎剛性。只初始化一次，不吸附或重設袋子。以每秒 480 步驅動兩個 28 × 9 × 38 mm 有限指墊，單墊伺服力上限 7 N，另補償指墊重力。其他連桿依軌跡作運動學重播，沒有模擬整臂馬達負載或閉迴路跟隨。
- `verify.py` 核對軌跡 SHA、時間、FK、左右手及指寬。MoveIt/FCL 在物理記錄各幀以七個隨袋姿態更新的盒子檢查機械臂，原紀錄左臂抬放以 100 Hz 抽樣，另外檢查左右臂自碰、治具、左腕相機包絡和兩個左爪極限。只有右手指能碰袋。袋與層板、擋板、指墊的接觸由 PhysX 判定。這是離散檢查，沒有驗證真人入侵或持物停止再啟動。
- 保留原七步指定 A–F 圖與同名 JSON，PNG SHA-256 為 `3f30c551dfaaec4b61a5973e14ec304a57ff244841cb2ce782798f1f4c62b2c1`。A 僅用歷史深度、標定與 FK。B–D 未執行模型或因果記憶。E 無本輪曝光、手部體素、3D 框或真袋證據。F 僅有離線幾何，未驗證手框與剩餘掃掠的即時停臂及復動。未啟動 Thor、NUC、RViz、CAN、控制器或實機。
