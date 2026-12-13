# 新 NUC 實測可靠度查核 · 2026-12-14

本批修正可離線重現的追蹤、點雲關聯及失效放行問題；**尚未完成新 NUC 部署、物理校正與完整架構驗收**。使用者確認現場使用新 NUC 的 `openarm-dev-lab` 雙臂啟動路線。本批沿 [PR #33](https://github.com/Laiting20021202/social-safety-decision/pull/33) 續修，沒有改舊 NUC 的控制器或現場增益。實機手冊見 [FIXED_NEW_NUC.md](../../hardware/retail_grasp/FIXED_NEW_NUC.md)，架構差距見[實際資料流](../../docs/ARCHITECTURE.md#新-nuc-實際接線與架構驗收)。

[精選驗證紀錄](../../results/shelf_restock/field-reliability-20261214.json)保留本批程式 SHA、測試環境、原始 log SHA、未部署狀態及架構缺口；[校正逐對結果](../../results/shelf_restock/calibration-audit-20261214.json)另保留原始影像、校正與 URDF 的 SHA。原始測試 log 留在工作站忽略目錄 `~/.local/state/openarm-field-reliability-20261214-evidence/`。

## 證據與判斷

| 問題 | 已確認證據 | 本批改動及限制 |
|---|---|---|
| 角度落差就中止 | 保存的 12 月 13 日 `wide-reach.log` 有 `FixedSpanLag`；另一輪九次往返後，第十次因關節資料約 258 ms 未更新而停。兩者不是同一故障。 | 在既有 0.066 rad 持續追蹤檢查下提早保留有限煞停，記錄具體關節；空手 reach／recorded transit 最多兩次從實測保持位低速重驗。0.105 rad 硬上限及回授時效沒有放大。 |
| 一段一段停頓 | `Drive.arm()`／recorded replay 逐路點呼叫獨立 span，每個 span 都要求到站停穩。 | 合併同方向、嚴格共線的過途點，仍檢查實際直線；轉角、反向與接觸段保留停點。這不是全路徑曲線混合或「每次成功」保證。 |
| 兩鏡重建偏差 | 保存的 `surveyed-extrinsics.json` 明示平移與腕鏡安裝沿用 Isaac 初值；`real-camera-registration-evaluation.json` 的整體後驗重投影 P90 仍約 47.51 px。 | 新增同曝光、共同特徵的獨立檢查。未通過就不更新已驗證場景時間，不能靠兩台相機互相覆蓋誤差。現有外參尚不構成實體校正驗收。 |
| 二維框有、三維卻框背景 | 原 `hand_voxels` 將框內高信心背景點作支持，再合併所有高分細胞；矩形區域不能指定前景深度。 | 拒絕非有限點、沒有表面支持的細胞及同一矩形中的多個不相連深度群；只輸出被接受候選的細胞。歧義保留 unresolved。 |
| 無手時錯誤放行 | 原 `WorkspaceStop` 在檢查 Thor 時效前就讓完整無手 RGB 通過。 | 無手也須具備 1.25 秒內的已驗證 Thor 場景；雙鏡與關節仍各自檢查時效。這尚未補齊 Temporal 場景進 MoveIt 的接線。 |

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

## 完整架構仍缺什麼

每輪須依[共用運動圖](../../results/motion_architecture/openarm-unified-motion.drawio)及[Temporal 詳圖](../motion_architecture/details/temporal.md)核對：實體感測 → 同曝光校正／FK → MASt3R 與 Temporal → 幾何支持及物件身分 → 當輪規劃場景 → 剩餘路徑／掃掠檢查 → 停止或發布有限軌跡。紀錄必須能把場景版本、規劃採用版本和實際命令連在一起。

目前 `fixed_validate` 只驗登錄的靜態工位；Thor 的 live scene revision 沒有接入這個 MoveIt 場景。`reach` 繞過 Thor，且不區分手在工作範圍內外；`motion --isaac-recording` 不要求相機，也可在沒有 obstacle publisher 時預設 clear。這三者都不能當作完整研究架構的實機驗收。本批新增場景時效檢查沒有把缺少的接線變成已完成；後續代理須遵守根 [AGENTS.md](../../AGENTS.md) 的持久核對規則。

## 離線重跑

在本批 checkout、已有 ROS 2 Humble 與專案 Python 套件的工作站執行：

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/hardware/retail_grasp:$PWD/hardware/retail_grasp/single:$PWD/hardware/hand_guided:$PWD/.agents/skills/openarm-can-diagnostics/scripts:${PYTHONPATH:-}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=221
python3 -m pytest -q hardware/retail_grasp/test_field_reliability.py hardware/retail_grasp/test_fixed_stop.py hardware/retail_grasp/test_right_reach.py hardware/retail_grasp/single/test_grasp_cloud.py
```

這組 52 項測試已通過，使用 CPU 合成幾何、虛擬關節與隔離 ROS DDS，沒有實機動作。包含正確尺度／15% 尺度錯誤、重複特徵不得充當留出點、矩形內前後深度歧義、無表面支持、共線／轉角／反向／接觸停點、Thor 缺失與手部停止。完整 retail 套件（排除 `sim3d`／肩視角外掛建置）在既有 `openarm_description` 的 `AMENT_PREFIX_PATH` 載入後通過 **603 項，13.81 秒**；第一次缺少該套件的八項環境失敗已保留，沒有刪除測試或修改程式來掩蓋。另外驗證 `test_temporal_pair.py`、`test_stereo.py` 與本批幾何測試，**41 項通過，3.90 秒**；其中五項與 retail 重疊，不可把這兩次結果相加為 644 個不同測試。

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
3. **補齊架構與低速實機驗收。** 將已驗證 Temporal 場景版本綁定 MoveIt 剩餘路徑檢查和命令許可，明確區分工作範圍內／外的手與未知觀測。取得本次現場淨空／支撐授權後，再做空手低速追蹤、受控手部進入／撤出、斷流及續跑測試；記錄角度／TCP 誤差、速度連續性、停距、停止與恢復原因。全程接受後才做持袋取放。

上述結果仍可能失敗；PR 保持草稿至資料接線及實機驗收完成。沒有發送動臂指令、調整現場增益或重新啟動控制器來代替這些條件。
