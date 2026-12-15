# 新 NUC 實測可靠度查核 · 2026-12-14

本批修正可離線重現的追蹤與點雲關聯問題，並依使用者指定 A–F 原圖更正架構判讀；**尚未完成新 NUC 部署、物理校正與完整架構驗收**。使用者確認現場使用新 NUC 的 `openarm-dev-lab` 雙臂啟動路線。本批沿 [PR #33](https://github.com/Laiting20021202/social-safety-decision/pull/33) 續修，沒有改舊 NUC 的控制器或現場增益。實機手冊見 [FIXED_NEW_NUC.md](../../hardware/retail_grasp/FIXED_NEW_NUC.md)，架構差距見[實際資料流](../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收)。

[精選驗證紀錄](../../results/shelf_restock/field-reliability-20261214.json)保留本批程式 SHA、測試環境、原始 log SHA、未部署狀態及架構缺口；[校正逐對結果](../../results/shelf_restock/calibration-audit-20261214.json)另保留原始影像、校正與 URDF 的 SHA。原始測試 log 留在工作站忽略目錄 `~/.local/state/openarm-field-reliability-20261214-evidence/`。

## flow 右臂整段 MoveIt 執行

`--payload empty --on-nuc --empty-stream flow` 的右臂現在把每個已檢查的完整運動段送給 MoveIt `ExecuteTrajectory`，再由獨立程序核對軌跡並交給現有右 JTC 的 `FollowJointTrajectory`。貨架去、回程各一個 goal，中間保留夾爪開合及到位回授。左臂維持原持位，右夾爪仍走自己的直接位置命令、寬度及扭矩檢查。`steady`、`fast-return` 沿用原有限視窗。[實機手冊與資料流](../../hardware/retail_grasp/FIXED_NEW_NUC.md#optional-right-arm-empty-transfer)

離線探針在只有 loopback 的 domain 189 啟動 MoveIt、Humble JTC 與 `GenericSystem`。從封存承重參考開始，去程與回程各送出一個 12 點目標，右臂原始軌跡 topic 的命令發布者都為零。兩段都到達模擬終點，回程另通過一次 100 ms 人工延遲。完整空夾測試從取物前停姿出發，以 77 次掃掠檢查和四個右臂 goal 回到 park，模擬關節終點誤差為零。模擬夾爪在 2.0 mm 及 25.7 mm 兩處各通過持位檢查，模型回報的扭矩固定為零。

早期整輪測試在 park 後關閉規劃器時，Humble MoveIt 2.5.9 因插件卸載次序出現 SIGSEGV，獨立啟動舊規劃器也重現。`flow` 的規劃／執行程序現在將相應插件保留至程序結束。關閉規劃器時，先讓 worker 讀到 EOF，再由 launcher 轉送一次 SIGINT。三次獨立關閉測試與完整空夾循環均正常退出。排除 `sim3d`、`shoulder_view` 的 retail 回歸測試通過 697 項，另有兩個既有警告。

三次短行程探針分別注入障礙、讓動作程序停頓 300 ms、切斷監督通道，右 JTC 各自回報取消，並取得 250 ms 新鮮靜止回授。135 ms 是獨立程序開始請求取消的監督期限。舊串流的 0.0175 rad 參考位移界只適用於當時的有限軌跡，整段執行的實機停距仍待量測。[探針](probe_moveit_transfer.py) · [逐案結果、環境與重跑命令](../../results/shelf_restock/moveit-execution-20261215.json)

## 12 月 15 日空夾回程的隔離 JTC 重播

較早的實機空夾試跑在 3× 回程漏掉命令更新，最後以 1.5× 上限分段完成並卸力交接。下午在工作站用封存的貨架起姿、右 JTC 承重參考與 URDF，將右臂驅動換成 ROS 2 Humble 的 `mock_components/GenericSystem`，在只有 loopback 的 domain 189 重播 76.565 秒的回程。工作站 JTC 為 2.50.2，NUC 為 2.53.1。每個延遲案例在軌跡約 33.5 秒處人工阻塞送出執行緒一次。固定視窗對照只將前視時間設回 51.7 ms，其餘程式相同。[當時的實機回程](../../results/shelf_restock/take13-right-empty-20261215.json) · [本批輸入、原始輸出 SHA 與實測數值](../../results/shelf_restock/empty-stream-offline-20261215.json)

| 前視時間 | 注入延遲 | 隔離控制器的結果 |
|---|---:|---|
| 依速度調整 | 0 ms | 到達 park，送出與訂閱均為 3,816 筆 |
| 固定 51.7 ms | 55 ms | 視窗逾期，停止更新，最後有限軌跡停在離 park 1.421 rad 處 |
| 依速度調整 | 55 ms | 最大實際送出間隔 62.63 ms，到達 park，送出與訂閱均為 3,814 筆 |
| 依速度調整 | 100 ms | 視窗逾期，停止更新，最後有限軌跡停在離 park 1.421 rad 處 |

兩個完成案例的最終模擬回授與 park 目標差為零，四組最終右臂回授速度均為零。此比較驗證軟體遇到時序擾動時的反應，實機漏窗的延遲來源與機械停距仍待量測。另用封存的 MoveIt 場景分別檢查兩種起點（實測、承重參考）的共同去程及兩種回程，六組合計 117,672 個狀態，含每個命令視窗的有限煞停尾段。排除 `sim3d` 與 `shoulder_view` 的 retail 測試通過 680 項，另有兩個既有警告。[空夾模式、負載估算與使用條件](../../hardware/retail_grasp/FIXED_NEW_NUC.md#optional-right-arm-empty-transfer)

從專案根目錄執行下列四組本機探針。`K` 指向私有的 J4 試驗資料目錄，須包含 `return-stream/native.urdf` 與 `return-stream/actual-start.json`。使用現有的 Humble 測試映像，讓容器只讀取封存輸入與程式。每次輸出一行 `PROBE` JSON，記錄發布與接收數、最大送出間隔、模擬回授離 park 的誤差及停止時速度。[探針原始碼](probe_empty_return.py)

```bash
K=/path/to/private/j4-trial
run_probe() {
  local -a site_mount=()
  if [[ -n "${SITE_YAML:-}" ]]; then
    site_mount=(-v "$SITE_YAML:/controllers.yaml:ro")
  fi
  docker run --rm --init --network none --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_DOMAIN_ID=189 -e ROS_LOCALHOST_ONLY=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -v "$PWD/hardware/retail_grasp:/task:ro" -v "$PWD/hardware/hand_guided:/guide:ro" \
    -v "$PWD/.agents/skills/openarm-can-diagnostics/scripts:/can_tools:ro" \
    -v "$K/${CASE_DIR:-return-stream}:/case:ro" "${site_mount[@]}" \
    -v "$PWD/research/field_reliability/probe_empty_return.py:/probe.py:ro" \
    --entrypoint bash laiting-isaac-verified-control:humble /opt/right-curl/app/env.sh bash -ec \
    'export PYTHONPATH="/task:/task/single:/guide:/can_tools:${PYTHONPATH:-}"
     export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=189
     exec python3 -u /probe.py "$@"' bash "$@"
}
run_probe --delay-ms 0
run_probe --delay-ms 55 --fixed-horizon
run_probe --delay-ms 55
run_probe --delay-ms 100
```

### 站點單一軌跡與 flow 模式比較

下列是改用 MoveIt 整段執行前的比較。`run_probe --flow` 重播當時 20 ms 更新一次的有限串流，保留為時序對照。現行執行與取消結果見[整段 MoveIt 驗證](#flow-右臂整段-moveit-執行)。

同一台工作站的 Humble JTC 2.50.2 在 localhost domain 189 分別接收有限軌跡串流、單一 `FollowJointTrajectory` goal，以及採用站點 YAML 的單一 goal。後者只載入固定版本的右臂控制器設定，未執行站點 MoveIt、Unity 或實機驅動。站點的控制器管理器為 100 Hz，右 JTC 以 50 Hz 回報位置。該設定未發布速度，因此用最後 250 ms 的位置變化量查核是否停穩。[站點右臂設定](https://github.com/hrc-pme/openarm_dev/blob/c5dd41c7c94e871e811b919c25d1a99c8113e272/docker/openarm_v10_bimanual_moveit_controllers.yaml) · [啟動與 Unity 差異](../../hardware/retail_grasp/FIXED_NEW_NUC.md#optional-right-arm-empty-transfer)

| 在 mock 注入的延遲 | 相同軌跡或姿態的結果 |
|---|---|
| 100 ms，原 `fast-return` 的 33.50 s | 有限串流逾期而停。同一軌跡的一次性 goal 在探針設定和站點 YAML 兩組均抵達 park。 |
| 100 ms，`flow` 的 29.42 s | 這是與原曲線 33.50 s 最接近的規劃姿態，最大單軸差 0.000520 rad。串流完成回程。另在去程與回程各自的 20 s 注入，兩段分別抵達貨架及 park。 |
| 250 ms，對應姿態 | 原曲線在 33.50 s 測試點後延遲取消站點單一 goal，JTC 參考最多前移 0.02132 rad。`flow` 在 29.42 s 失去更新後按有限軌跡煞停，參考最多前移 0.01750 rad。兩組最後 250 ms 的模擬位置均無變化。 |

從封存的承重參考起算，舊／新去程為 113.851／75.696 s，回程為 76.565／68.594 s。各段去除首尾兩秒後，七軸速度均低於 0.005 rad/s 的規劃時間由去程 4.84 s、回程 3.24 s 各降到零。右 J2 的模型峰值靜態誤差從約 0.0351 降至 0.0343 rad。這些時間及角度差來自曲線比較，當日實機漏窗原因與機械停距仍未量得。

四組 MoveIt 檢查涵蓋 58,858 個狀態。另從取物前的停姿執行完整 `execute_empty()`，以虛擬關節與夾爪回授配合真正的離線 MoveIt，經 77 次規劃請求完成夾取、放開及回到 park。JTC 注入試驗獨立執行。執行套件核對 134 個項目，六組錯誤的 CAN 或重力設定及三組不支援的 CLI 組合均遭拒絕。本批 retail 測試通過 686 項，另有兩個既有警告。[逐組數值與證據](../../results/shelf_restock/bringup-comparison-20261215.json)

沿用上方 `run_probe`，指定站點 YAML 的本機絕對路徑。其 Git blob 為 `873bdff7185adfbf995397a18f400135362b4b17`，探針會核對 SHA-256。去程改掛 `stream-pause` 的實測起點，回程使用預設的 `return-stream`。兩者均唯讀。

```bash
controller_yaml=/path/to/pinned/openarm_v10_bimanual_moveit_controllers.yaml
run_probe --delay-ms 100
run_probe --one-goal --delay-ms 100
SITE_YAML="$controller_yaml" run_probe --one-goal --site-yaml /controllers.yaml --delay-ms 100
SITE_YAML="$controller_yaml" run_probe --one-goal --site-yaml /controllers.yaml --delay-ms 250 --cancel
for delay in 0 100 250; do
  run_probe --flow --at 29.42 --delay-ms "$delay"
done
run_probe --flow --at 33.5 --delay-ms 100
run_probe --flow --at 20 --delay-ms 100
run_probe --flow --at 20 --delay-ms 250
CASE_DIR=stream-pause run_probe --flow --outbound --at 20 --delay-ms 100
```

## 左肩 J2 在觀察點暫停

12 月 13 日的 `left_observe` 第 3 點留下 73 筆連續靜止樣本。以下命令從原始紀錄區分控制器參考、編碼器位置、模型重力與實測扭矩，舊紀錄缺少的扭矩會保留為 `null`。取樣證據、兩個姿態的封存 KDL 交叉檢查、三個路點的 MoveIt 重播與輸入 SHA 見[左肩重力稽核](../../results/shelf_restock/left-observer-gravity-20261214.json)。

```bash
python3 research/field_reliability/audit_gravity_hold.py ~/.local/state/openarm-fixed-3t5soknh --side left --stage left_observe
```

工作站的 `~/.local/state/openarm-drive-check-20261214-evidence/REPLAY.md` 記錄原驅動與虛擬致動器的重播命令。回歸測試在 `test_fixed_stop.py` 內以 `-k observer` 選取。下次現場對照使用相同左臂空手姿態與 0.015 rad 到位標準。[實機對照步驟](../../hardware/retail_grasp/FIXED_NEW_NUC.md#left-shoulder-hold-at-the-observation-waypoint)

## 證據與判斷

| 問題 | 已確認證據 | 本批改動及限制 |
|---|---|---|
| 角度落差就中止 | 保存的 12 月 13 日 `wide-reach.log` 有 `FixedSpanLag`；另一輪九次往返後，第十次因關節資料約 258 ms 未更新而停。兩者不是同一故障。 | 在既有 0.066 rad 持續追蹤檢查下提早保留有限煞停，記錄具體關節；空手 reach／recorded transit 最多兩次從實測保持位低速重驗。0.105 rad 硬上限及回授時效沒有放大。 |
| 一段一段停頓 | `Drive.arm()`／recorded replay 逐路點呼叫獨立 span，每個 span 都要求到站停穩。 | 合併同方向、嚴格共線的過途點，仍檢查實際直線；轉角、反向與接觸段保留停點。這不是全路徑曲線混合或「每次成功」保證。 |
| 兩鏡重建偏差 | 保存的 `surveyed-extrinsics.json` 明示平移與腕鏡安裝沿用 Isaac 初值；`real-camera-registration-evaluation.json` 的整體後驗重投影 P90 仍約 47.51 px。 | 新增同曝光、共同特徵的獨立檢查。未通過就不更新已驗證場景時間，不能靠兩台相機互相覆蓋誤差。現有外參尚不構成實體校正驗收。 |
| 二維框有、三維卻框背景 | 原 `hand_voxels` 將框內高信心背景點作支持，再合併所有高分細胞；矩形區域不能指定前景深度。 | 拒絕非有限點、沒有表面支持的細胞及同一矩形中的多個不相連深度群；只輸出被接受候選的細胞。歧義保留 unresolved。 |
| 架構與無手判斷更正 | 使用者指定 A–F 圖的 F 是 E 的 3D hand box 與 MoveIt 剩餘掃掠檢查，沒有要求整張 scene 進 MoveIt 或無手時等新 Thor。 | 撤回上批額外加入的無手 Thor 門檻，恢復新鮮雙 RGB 無手清場；陽性手未知／過期 3D 仍停。真正待補的是新 NUC 的剩餘路徑 swept-volume check。 |

原始保存資料位於工作站忽略目錄 `outputs/new-nuc-right-reach-IueCIuge/` 及 `~/.local/state/openarm-retail-fixed-20261213-evidence/real-rviz/`。這些是 **12 月 13 日的歷史實機證據**，不能標為 12 月 14 日新測試。離線測試也不是實機結果。

本批對 `upright-final-rgb` 五組實拍的[可攜校正稽核](../../results/shelf_restock/calibration-audit-20261214.json)保留輸入 SHA 與逐組結果：每組有 165–184 個互相特徵，但合格三角測量為零，極線誤差 P90 為 177.63–182.78 px。每組也未通過 RGB 40 ms／編碼器 25 ms 的合併時序條件。報告所有 `accepted` 都是 false；時序不合格時仍計算的幾何數字僅供定位偏差，不能當新校正使用。

## 雙鏡如何驗證深度

[stereo_check.py](../../hardware/retail_grasp/stereo_check.py) 使用兩張原始曝光的互相特徵配對，再以既有[三角測量](../../hardware/retail_grasp/sim3d/stereo.py)檢查極線、重投影、正深度、射線夾角與基線。框到人手的區域不參與這個靜態特徵檢查。配對須保留影像 SHA、兩鏡內參／外參 SHA 及曝光時戳。

檢查至少需要 32 個幾何合格且空間去重的共同特徵，兩軸覆蓋各至少 65 px；胸鏡以 20 px 網格去重並分成不重疊的 fit／held-out 空間格，每側各至少八個可用點。各鏡以原曝光 UV 取出自己的 pointmap，**未縮放的三維點**相對三角測量點的留出誤差 P90 均須不超過 12 mm。fit 區只產生診斷用 `suggested_scale`，程式不會把整張雲任意縮放成通過。

這是基於指定校正的幾何一致性檢查，`independent_metrology` 明確為 false。兩台相機一起相對 base 偏移時，它們仍可能彼此一致；因此還要用獨立實測的 base 參考點驗證絕對位置。缺少共同紋理、視差、可用留出點或合格外參時，結果是未知／拒絕，不會補出「準確」點雲。腕鏡移動後，須用曝光時刻的關節 FK 和已驗證的 hand-from-wrist 外參重新求相機位置。

手部支持及連通群修正不會消除所有深度錯誤。若錯誤背景本身是唯一且相連的高分群，仍需雙鏡幾何、實拍遮擋反例及獨立標註驗收；不可用新增測試數目代替這項驗收。

## 對照別人的做法

OpenArm 官方也有抬臂時無法跟上關節目標的[實測 issue #68](https://github.com/enactic/openarm_ros2/issues/68)。[官方 FAQ](https://docs.openarm.dev/faq/)說明 MIT PD 與前饋控制仍有重力造成的穩態誤差，需要依機體調整增益與補償並驗 TCP；沒有「換官方驅動就每次精準成功」的證據。保存的新 NUC URDF 兩臂重力補償係數為零，這是待量測的候選原因，不能單憑此值就上調增益或重力扭矩。

[ROS 2 Humble JTC](https://control.ros.org/humble/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html)支援位置、速度及加速度的 quintic 插值。過早替換短段會改變實際插值；本批保留共用時間基準、既有有限緩衝及煞停尾巴，不以無限重送或刪除追蹤檢查掩蓋誤差。

[MASt3R 官方方法](https://github.com/naver/mast3r)提供配對與 pointmap；公制深度仍受校正、尺度與幾何條件限制。近期 [StereoHand](https://arxiv.org/abs/2611.36203)採同步雙目、已知基線及跨鏡可靠性／幾何一致性檢查；它的固定 rig、手部模型與訓練條件不等於本系統的胸鏡加可動腕鏡，本批僅採用可重用的檢查原則，沒有為明日實測替換整套模型。

## 使用者指定 A–F 對齊與尚缺的 F

本次 runtime 的唯一指定依據是[使用者早上提供的原圖](../../results/motion_architecture/details/temporal-mast3r-runtime-reference.png)，原始要求為「系統要與此圖完全對齊，rviz也要跟demo video一樣」。[來源與 SHA](../../results/motion_architecture/details/temporal-mast3r-runtime-reference.json)已保存，圖檔原位元不變；歷史總圖或另一張 perception 圖不能替代此圖，也不能為迎合目前程式而改圖。

對齊鏈為 **A 同曝光胸／腕 RGB＋校正／FK → B MASt3R 幾何及特徵分支 → C 公制點位與 voxel lift → D 因果 H／G 記憶 → E 同曝光手部 support／voxels 及印花／袋體證據 → F 3D boxes、剩餘路線 swept-volume check 與 RViz**。詳細 A–F 資料對照見[實際接線](../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收)。

F 的兩個輸入是 **E 的 base-frame 3D hand box** 和 **MoveIt 的剩餘 arm、gripper、pouch sweep**。圖未要求整張 Temporal scene 加進 MoveIt，也未要求完整新鮮雙 RGB 無手時等待新 Thor 場景。上批這兩項延伸判讀已撤回；陽性手未知／過期 3D、真正影像失效或關節故障仍須停止。

真正的新 NUC 缺口是 `WorkspaceStop` 仍以整個 workspace AABB 判交集；`reach` 則任一鏡看到手就停，繞過 E–F。可重用 [Guard.assess_voxel_hands](../../hardware/retail_grasp/active/hand_stop.py) → [RouteSweep.metric_hit(remaining=True)](../../hardware/retail_grasp/active/sweep.py)，以當前姿態和剩餘 route 檢查手框，並記錄曝光、校正、E voxel／box、route／sweep 版本與停止／續跑理由。袋體印花、C 表面點及 gripper FK 應維持同一 tracking 身分；RViz 手／袋框與視角須依原圖及指定 demo 驗收。新 NUC F 接線及 RViz 一致性仍未完成實機驗收，直接 RGB gate 或僅顯示不能當作完成。後續代理依根 [AGENTS.md](../../AGENTS.md) 逐輪核對。

## 離線重跑

在本批 checkout、已有 ROS 2 Humble 與專案 Python 套件的工作站執行：

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/hardware/retail_grasp:$PWD/hardware/retail_grasp/single:$PWD/hardware/hand_guided:$PWD/.agents/skills/openarm-can-diagnostics/scripts:${PYTHONPATH:-}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=221
python3 -m pytest -q hardware/retail_grasp/test_field_reliability.py hardware/retail_grasp/test_fixed_stop.py hardware/retail_grasp/test_right_reach.py hardware/retail_grasp/single/test_grasp_cloud.py
```

這組 52 項測試已通過，使用 CPU 合成幾何、虛擬關節與隔離 ROS DDS，沒有實機動作。包含正確尺度／15% 尺度錯誤、重複特徵不得充當留出點、矩形內前後深度歧義、無表面支持、共線／轉角／反向／接觸停點、新鮮雙 RGB 無手可清場，以及陽性手未知／過期 3D 的停止。完整 retail 套件（排除 `sim3d`／肩視角外掛建置）在既有 `openarm_description` 的 `AMENT_PREFIX_PATH` 載入後通過 **603 項，27.40 秒**；第一次缺少該套件的八項環境失敗已保留，沒有刪除測試或修改程式來掩蓋。另外驗證 `test_temporal_pair.py`、`test_stereo.py` 與本批幾何測試，**41 項通過，3.90 秒**；其中五項與 retail 重疊，不可把這兩次結果相加為 644 個不同測試。

重跑完整套件前，將下方範例路徑換成含 `share/ament_index/resource_index/packages/openarm_description` 的已驗證套件前綴。本次使用既有的 `archived-description-2bzttuid`，沒有下載或改動模型：

```bash
openarm_description_prefix="/path/to/verified-description-prefix"
test -f "$openarm_description_prefix/share/ament_index/resource_index/packages/openarm_description"
export AMENT_PREFIX_PATH="$openarm_description_prefix:${AMENT_PREFIX_PATH:-}"
python3 -m pytest -q hardware/retail_grasp --ignore=hardware/retail_grasp/sim3d --ignore=hardware/retail_grasp/shoulder_view
python3 -m pytest -q hardware/retail_grasp/sim3d/test_temporal_pair.py hardware/retail_grasp/sim3d/test_stereo.py hardware/retail_grasp/test_field_reliability.py
```

重跑真實保存校正檢查使用 [audit_saved_calibration.py](audit_saved_calibration.py)。先依上方命令載入 ROS／Python 路徑，再指定原始證據檔；它不連線或操作手臂，且不會覆寫已有輸出：

```bash
python3 research/field_reliability/audit_saved_calibration.py \
  --calibration /path/to/real-rviz/surveyed-extrinsics.json \
  --camera-info /path/to/real-rviz/live-camera-info.json \
  --urdf /path/to/real-rviz/native.urdf \
  --captures /path/to/real-rviz/upright-final-rgb \
  --output /tmp/openarm-saved-calibration-audit-new.json
```

## 接續驗收順序

1. **恢復新機唯讀盤點。** 先確認 `tidybot_openarm_new` SSH 能連線，再在真正 CAN host 保存本次介面與前後計數、既有程序、controller claims、ROS namespace／domain 及版本。當次 `.140` 位址不可達，舊 NUC 的正常計數不能診斷新機。先保留既有支撐與控制器。
2. **完成實體校正。** 依新相機 serial、live CameraInfo 與 live URDF 收不同腕姿的同步資料，保留至少六個姿態及獨立留出驗證，再用 base 座標中的獨立已知參考點核對。合格前只做幾何診斷。通過後測固定表面、手部前景、遠處背景及單鏡遮擋，保存原曝光與誤差分布。
3. **補齊架構與低速實機驗收。** 依指定原圖將 E 的 3D hand box 與 MoveIt 剩餘 arm／gripper／pouch sweep 接到 F，明確區分干涉當前路線的手、範圍外的手及未知觀測；核對 RViz 與 demo。取得本次現場淨空／支撐授權後，再做空手低速追蹤、受控手部進入／撤出、斷流及續跑測試；記錄角度／TCP 誤差、速度連續性、停距、停止與恢復原因。全程接受後才做持袋取放。

上述結果仍可能失敗；PR 保持草稿至資料接線及實機驗收完成。沒有發送動臂指令、調整現場增益或重新啟動控制器來代替這些條件。
