# 原袋側夾上架

[現場七段操作與停點](FIELD.md) · [兩頁等比例定位圖](field.html) · [驗證結果與反例](../../results/cod_seven/README.md)

右手從右前側夾住原袋，正面全程朝走道。直接以垂直於袋面的方向合爪，會使手腕在這個架深超出可達範圍。因此將右側 34 mm 朝外偏 55°，讓手掌沿相對機身 +X 的 35° 方向伸入。這是待確認的擺料條件。無夾片、無頂封改裝，沒有自動抓取任意擺法的能力。取料台和擋板尚待製作與量測。

採用單次水瓶紀錄 `20261219-134859-164007` 的左右臂起姿、左手觀測位置、原有抬腕保持與回零程序。左手的離線掃掠重播紀錄中的 RAISE 和 LOWER。右手按同一正肘方向另算關節曲線，將空手抬起和轉腕合併。右手原發出的 OUT 17.438 秒及 RETURN 17.861 秒合計 35.30 秒，側夾的名義曲線為 30.56 秒。兩者路程和持物不同。數字不含臨場重檢、夾爪動作、操作員確認或中斷時間。

## 這次驗了什麼

- `deck.py` 從既有九張胸前深度影像的逐像素中位數反投影至機身，取袋身底面範圍估算 Z。舊腕鏡調查 `survey-1797596737898957734` 第一姿勢的前唇約 X 427 mm。上層底 Z 650 mm 是假設。定位圖需現場核對。先清除原水瓶及附近商品。
- `plan.py` 使用七步原生 URDF、Pinocchio FK、關節受限 IK 和三次 Hermite 樣條。J1–6 上限 0.40 rad/s，J7 為 0.32 rad/s，加速度 0.65 rad/s²。工具平移 0.30 m/s，轉動 0.45 rad/s。`verify.py` / `clearance.cpp` 以 100 Hz 檢查名義雙臂和治具，另查開合爪、左爪兩個極限與腕鏡外包盒。MoveIt 用附著幾何做掃掠。起提允許袋底接觸取料台。只有夾取、持袋與放袋允許手指接觸側邊。模型載入有左右末端群組與左腕標記無碰撞幾何的提示。
- Isaac Sim 4.5 以相同 TCP 時序驅動兩塊有限尺寸指墊，側邊與袋身共用一個自由剛體，沒有將袋子綁到手上。這項測試無關節伺服、軟袋形變、真實摩擦或延遲模型。模擬夾力不是實機命令。故障反例會讓模擬繼續播放以量測滑落。現場副本在試提後必須另外核准。
- 使用者指定的 A–F 原圖和原指令保留在原七步 `site/temporal-mast3r-runtime-reference.{png,json}`，PNG SHA-256 為 `3f30c551dfaaec4b61a5973e14ec304a57ff244841cb2ce782798f1f4c62b2c1`。A 僅重播已保存的校正、曝光與 FK。B–D 沒有執行 Thor、模型或記憶更新。E 為合成手部框、體素和曝光，袋形依 FK，沒有實袋影像證據。F 使用原工作站 Route 對剩餘手臂、手爪及載袋包絡做相交檢查，另保留既有區域否決。新鮮成對 RGB 無手可通過，陽性手缺少 3D、過期或曝光不符須停止。測試未啟動 RViz、監看服務、SSH、控制器或 CAN，尚無完整 A–F、真實急停、人工確認鏈路與復動驗收。

## 單次副本的試提確認

以下是新增流程的接線細節。原工作站、Thor 與 NUC 的相機、重力支撐、動作伺服器和監看程序沿用原七步。副本與原程式共用任務鎖。右臂搬運中斷後轉交現場處理，僅在試提確認前的靜止等待允許這個確認流程。灰階框為實作元件。

```mermaid
flowchart TB
    subgraph WS["Workstation"]
        A["Confirm test lift<br/>bridge.py + operator"]
        B["Check remaining sweep<br/>guard.py"]
    end
    subgraph NUC["New NUC · fixed stand · ROS domain 44"]
        C["Plan and monitor movement<br/>laiting-empty-carry"]
        D["Follow arm and gripper goals<br/>laiting-seven-step-openarm-1"]
    end
    C -->|"SSH stdout · COD_LIFT_WITNESS + route ID"| A
    A -->|"LIFT · local cod-lift-ID file"| B
    C -->|"/run/seven.sock · joints, knots, progress"| B
    B -->|"Reverse SSH socket · route ID, clearance, expiry"| C
    C -->|"FollowJointTrajectory + GripperCommand"| D
    D -->|"/joint_states + action feedback"| C
    classDef component fill:#fff,stroke:#555,color:#000
    class A,B,C,D component
    style WS fill:#f5f5f5,stroke:#666,color:#000
    style NUC fill:#f5f5f5,stroke:#666,color:#000
    linkStyle default stroke:#666,color:#000
```

[先前實機觀測畫面](../../results/motion_architecture/assets/physical-openarm.jpg) 供辨識設備，攝於 12 月 1 日。此次側夾的擺位請看定位圖。目前沒有本次實機畫面。

任務使用原本的 `/right_joint_trajectory_controller/follow_joint_trajectory` 及 `/right_gripper_controller/gripper_cmd`。左腕保持期間只送右臂與右爪目標。裝置 profile 為右 can1、左 can2，原單次程式的 domain 44。每段使用當次姿態銜接，重新查 MoveIt，檢查左臂保持、跟隨及手爪漂移，依即時關節 FK 確認終點。離線治具模型不會自動加入現場 MoveIt。工作站的 `LIFT` 回覆僅對本次 RISE 路徑有效，無法覆蓋否決，逾時不繼續。

## 離線重跑

需本機既有單次七步副本、同一回合記錄、指定 SRDF、ROS Humble MoveIt 開發套件、Pinocchio、SciPy、pytest、GNU patch 及 Isaac Sim 4.5。來源清單見 [sources.json](sources.json)。原始記錄、工作站校正、網路權重和 NUC 映像留在現場，單獨 checkout 不足以重跑。從本目錄執行下列命令，七步程式及模型路徑按工作站配置。所有輸出都在新的暫存目錄。

```bash
set -eo pipefail
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=198
S="$HOME/Desktop/laiting/seven_step"
SRDF="$HOME/Desktop/laiting/碩論/outputs/new-nuc-right-reach-IueCIuge/plan/robot.srdf"
W=$(mktemp -d)
python3 deck.py "$W/deck.json"
python3 plan.py "$S" "$W/plan.json"
cmake -S . -B "$W/build"
cmake --build "$W/build"
python3 verify.py "$S" "$SRDF" "$W/build/clearance" "$W/plan.json" "$W/motion.json"
python3 prepare.py "$S" "$W/plan.json" "$W/profile"
COD_PROFILE="$W/profile" python3 -m pytest -q test_cod_seven.py
bash "$W/profile/env.sh" -m pytest -q -p no:cacheprovider test_guard.py test_pickup_contact.py
bash "$W/profile/env.sh" "$PWD/sweep_check.py" "$W/plan.json" "$W/sweep.json"
```

在未載入 ROS 的終端執行物理測試，沿用上面的 W 路徑。兩個反例應回傳 1 並在輸出記錄 `first_failure=lift`。Isaac 啟動失敗也可能回傳 1，必須核對 JSON。

```bash
I="$HOME/isaacsim/python.sh"
"$I" "$PWD/isaac_contact.py" "$W/plan.json" "$W/nominal.json" --headless
"$I" "$PWD/isaac_contact.py" "$W/plan.json" "$W/wait.json" --headless --wait-s 45
"$I" "$PWD/isaac_contact.py" "$W/plan.json" "$W/seam2.json" --headless --seam-mm 2
"$I" "$PWD/rail_test.py" "$W/plan.json" "$W/rails.json" --headless --angular-speed 2
"$I" "$PWD/isaac_contact.py" "$W/plan.json" "$W/seam1.json" --headless --seam-mm 1 || test "$?" = 1
"$I" "$PWD/isaac_contact.py" "$W/plan.json" "$W/weak.json" --headless --force .15 || test "$?" = 1
```

`prepare.py` 只接受已驗證的路徑雜湊及既有七步檔案版本，只建立新目錄。改變高度、袋厚或治具時需重新驗證。原程式與實機未部署變更。回復時保留原始七步目錄，停用獨立副本並確認現場治具已恢復。
