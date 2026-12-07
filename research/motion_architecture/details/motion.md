# 示教 Gaussian RBF、逆運動學與 MoveIt 的詳細架構

![Demonstration-trained Gaussian RBF, constrained IK and MoveIt planning](../../../results/motion_architecture/details/rbf-ik-moveit-detail.png)

[論文英文／繁中圖說與補充參數](../../../results/motion_architecture/details/captions.md#motion--english-caption) · [圖稿下載與驗證](../../../results/motion_architecture/details/README.md)

本文件對應 2026-12-07 查核的研究版本。這套方法把「學習示教路線形狀」、「求解目標關節姿態」與「檢查／改寫路徑」交給不同模組：RBF 從示教資料擬合相位到關節參考的函數；IK 依機器人幾何求解取放姿態；MoveIt 依當前關節與場景驗碰，在必要時呼叫 RRTConnect。最後由專案的時間化與執行層提供模擬或實機命令。

目前 RBF 路線屬於單包 Isaac 的 indexed 示教策略；原生 `active` 使用示教路點、IK、MoveIt 與 JointTrajectoryController。兩者共用相同的邏輯分工，但尚不能宣稱原生控制器已直接執行這份 RBF 模型。下文將共同機制與實作參數分開說明。

## 1. 哪些部分有學習、activation、encoder 或 decoder？

RBF 是 **17 個固定 Gaussian basis 加上一個線性輸出層的淺層函數近似器**。它不是從 RGB 直接輸出動作的端到端影像策略，也沒有神經網路 encoder–decoder。影像參與其他感知與幾何模組，沒有作為本 RBF 設計矩陣的輸入。

| 模組 | 輸入與輸出 | 非線性或主要運算 | 是否訓練 |
|---|---|---|---|
| Gaussian feature mapping | 相位 scalar → 17 維 basis | Gaussian exponential，再除以 basis 總和 | centres 與 width 固定 |
| Linear regression head | 17 維 basis → 8 維示教參考 | 矩陣乘法；路線取前 7 軸 | carry／return 各擬合一組權重 |
| Endpoint adaptation | 示教路線＋起終點關節 → 新路線 | 線性端點修正、關節限位裁切 | 無 |
| Cartesian corridor shaping | 路線與 FK → 末端走廊 | FK、線性混合、sin 偏移、SLERP、逐點 IK | 無，係數是程式設定 |
| Bounded IK | 末端目標姿態＋seed → 7 軸關節 | 有 bounds 的非線性最小平方 | 無，每個目標重新數值求解 |
| Quintic Profile | 關節路點 → 帶時間的軌跡 | 五次多項式、導數界限、時間伸縮 | 無 |
| MoveIt／RRTConnect | robot state＋scene＋path／goal → 檢查結果或替代路線 | 碰撞檢查、取樣式雙向樹搜尋 | 無 |

因此，本圖的 activation function 應標為 **Gaussian basis**，不應加上不存在的 ReLU、GELU、sigmoid、Transformer encoder 或 decoder。IK 的迭代次數也不是訓練 epoch，RRTConnect 的 planning attempts 不是模型訓練步數。

## 2. RBF 的示教資料與訓練

### 2.1 先把整段示教切成可對齊的動作

訓練程式只接受狀態為 `complete`、錄製形式為 `continuous_three_bags` 且完成三包的 session。它檢查關節順序、基座座標慣例、frame 數量，以及胸鏡與腕鏡 RGB-D 檔案完整性。RBF 擬合本身使用關節訊號與由示教末端位置建立的相位；RGB-D 另用於場景幾何與校準。

保存的 `training.json` 記錄以下實際分割：

| 用途 | Session | 原始 frames | 時長 |
|---|---|---:|---:|
| Train | `20261201-201708-tubt5d21` | 1221 | 81.98 s |
| Train | `20261201-201901-peut63q7` | 883 | 59.27 s |
| Train | `20261201-202017-ee3eum6f` | 955 | 64.14 s |
| Holdout | `20261201-202203-jg58smbc` | 1016 | 68.23 s |

三個 training sessions 共 3059 frames；holdout 是完整獨立 session，不把相鄰影格隨機分到 train 與 test。

切段規則是先對 finger joint 訊號作長度 3 的 median filter，以 `<0.011 m` 判定閉爪。閉爪區段還須持續超過 1 s，且 TCP 的 x 位移超過 0.12 m，才視為 carry。每個 session 必須恰有三段明確 carry；相鄰 carry 之間產生兩段 return。

每段再對關節訊號作 median filter。為降低手帶暫停與編碼器抖動對時間對齊的影響，使用混合末端／關節弧長：

$$
d_j=\|p_{j+1}-p_j\|_2+0.018\|q_{j+1,1:7}-q_{j,1:7}\|_2,
\qquad
s_j=\frac{\sum_{i<j}\max(d_i,10^{-9})}{\sum_i\max(d_i,10^{-9})}.
$$

其中位置以 m、關節以 rad 表示，0.018 是混合兩種變化量的固定權重。接著在 $s\in[0,1]$ 上插值成每段 101 個樣本。

這得到 9 段 carry 與 6 段 return：carry 擬合用 909 列，return 擬合用 606 列。各段長短不同，經相位重採樣後具有相同的 101 點數量。來源：`research/three_bag_imitation/train.py`，`episode()` 第 21 行、`segment()` 第 65 行、`series()` 第 78 行。

### 2.2 固定 Gaussian 特徵，再擬合線性權重

17 個 centres 均勻分布於 [0,1]，相鄰間隔 0.0625；width 固定為 0.071875：

$$
c_i=\frac{i}{16},\quad i=0,\ldots,16,\qquad \sigma=\frac{1.15}{16}.
$$

給定動作相位 $s$，先算未正規化 Gaussian，再除以總和：

$$
a_i(s)=\exp\left[-\frac12\left(\frac{s-c_i}{\sigma}\right)^2\right],
\qquad
\phi_i(s)=\frac{a_i(s)}{\sum_{j=0}^{16}a_j(s)}.
$$

每個 basis 都是非負值，且其總和為 1。相位先轉為這組平滑特徵，再經 carry 或 return 專用的線性 readout：

$$
y_k(s)=\phi(s)W_k,\qquad k\in\{\mathrm{carry},\mathrm{return}\},\qquad
W_k\in\mathbb R^{17\times8}.
$$

八個輸出是右臂七軸與一個 finger joint 座標。`Policy.motion()` 只取前七軸構造手臂路線；夾爪開合也受任務階段邏輯控制，不能把第八個輸出解讀為整個取放流程唯一的夾爪控制來源。

訓練使用 ridge regression：

$$
W_k^*=\mathop{\arg\min}_{W}\|X_kW-Y_k\|_F^2+10^{-4}\|W\|_F^2,
$$

$$
(X_k^\top X_k+10^{-4}I)W_k=X_k^\top Y_k.
$$

程式以 `np.linalg.solve` 解線性方程，不顯式計算 inverse。carry 的 $X$ 是 $909\times17$、$Y$ 是 $909\times8$；return 分別是 $606\times17$ 與 $606\times8$。兩組權重共 272 個學習係數，centres 與 width 不更新。沒有 learning rate、optimizer momentum、batch size、epoch 或 backpropagation 設定。

`three-bag-bc.npz` 的實際 `weights.shape` 為 `(2,17,8)`、`centres.shape` 為 `(17,)`，且 SHA-256 與訓練紀錄一致。來源：`policy.py` 的 `basis()` 第 15 行、`Policy.learned()` 第 118 行；`train.py` 第 130–146 行。

### 2.3 保存的 holdout 評估代表什麼

| 動作 | 未適配 TCP RMSE | 端點適配後 TCP RMSE | 端點直線基線 TCP RMSE |
|---|---:|---:|---:|
| Carry | 48.76 mm | 32.73 mm | 95.20 mm |
| Return | 69.77 mm | 57.51 mm | 101.63 mm |

這些數字由示教 URDF 的 FK 比較預測與 holdout 路線的 TCP 位置得到。**端點適配使用 holdout 的真實起終點，量測的是已知端點下的路線形狀誤差。** 它不是未見場景自主抓取的定位誤差，也不是取放成功率、碰撞率或實機閉環驗收。

來源：`train.py` 第 150–175 行及 `results/three_bag_imitation/training.json`。模型／紀錄沒有提供跨物體、跨工位的泛化驗收。

## 3. 從示教參考到目標路線

### 3.1 IK 提供新的起終點，RBF 提供中間路線形狀

觀察到的夾取與放置目標先轉成末端目標姿態，再以 IK 求關節端點 $q_a,q_b$。例如夾取 IK 的 seed 可取 learned carry 的 $s=0$，放置高點的 seed 可取 $s=1$。這讓數值求解從示教姿態附近開始，但不表示 IK 本身由示教訓練。

端點適配以線性修正將 RBF 曲線接到指定端點：

$$
q_{\rm warp}(s)=q_{\rm rbf}(s)
+(1-s)[q_a-q_{\rm rbf}(0)]
+s[q_b-q_{\rm rbf}(1)].
$$

接著依 URDF 關節上下限裁切。`Policy.motion()` 預設輸出 45 點；實際 carry 的 `carry_above_deck()` 使用 31 點。來源：`policy.py:123`；`rollout.py:234`、`rollout.py:256`。

### 3.2 實際 carry 還有幾何走廊塑形與逐點 IK

端點適配後的 RBF 並不是最後直接執行的七軸命令。`carry_above_deck()` 會把路線轉回末端空間，保留一部分示教形狀，再加入搬運走廊偏移。

設 $A=FK(q_a)$、$B=FK(q_b)$，其位置為 $p_A,p_B$。先形成起終點直線：

$$
p_{\rm chord}(s)=(1-s)p_A+sp_B.
$$

中間位置使用：

$$
p(s)=p_{\rm chord}(s)
+0.45\,[p(FK(q_{\rm warp}(s)))-p_{\rm chord}(s)]
+\begin{bmatrix}0.018\\-0.055\\0.10\end{bmatrix}\sin(\pi s)\ \mathrm{m}.
$$

其中 0.45 保留部分示教偏離直線的形狀，sin 項在起終點為零。姿態以起終點 rotation 做 SLERP；每個中間點再解 IK，並使用前一解作 seed。這組偏移與混合權重是程式設定的幾何策略，沒有由 ridge regression 學出。

來源：`research/three_bag_imitation/rollout.py`，`carry_above_deck()` 第 135–146 行。接觸與升降階段另外使用 Cartesian 點列與 IK，不應把整個取放週期簡化成同一條 RBF 曲線。

## 4. 逆運動學的目標函數、限制與驗收

IK 的用途是找到使末端接近目標位置與姿態、同時符合關節上下限的七軸角度。第七個自由度的冗餘以很弱的 seed 姿態偏好處理。目前有兩套相關實作，參數不能混成同一份設定。

### 4.1 示教模擬的 `policy.Arm.ik`

`Arm` 從示教 URDF 沿 `openarm_body_link0` 到 `openarm_right_fingertip_center` 建立關節鏈，確認七個 revolute joints 的名稱順序，讀取 origin、axis 與 lower／upper limits。FK 同時能提供 geometric Jacobian。

IK 解以下有界最小平方：

$$
\min_{q_{\min}\le q\le q_{\max}}\|r(q)\|_2^2,
\qquad
r(q)=\begin{bmatrix}
p(q)-p^*\\
0.10\,\operatorname{Log}(R(q)R^{*\top})\\
0.0008(q-q_{\rm seed})
\end{bmatrix}.
$$

`Log` 在此表示 rotation vector。0.10 與 0.0008 是 residual 係數，在平方和 objective 中會被平方。位置以 m、關節與旋轉向量以 rad 表示；這些係數設定位置、方向與姿態偏好的相對權重。

求解器為 SciPy `least_squares`，提供自訂 Jacobian，`max_nfev=65`。seed 先裁切到 limits 內側 $10^{-7}$。`Arm.ik()` 本身回傳最佳數值解；外層 `rollout.solve()` 再檢查是否可接受。

`solve()` 嘗試原 seed 與兩組固定 seeds，以位置誤差、角度誤差與 seed 距離選較佳結果；小於 1 mm／0.012 rad 可提前結束。最終若大於 6 mm 或 0.065 rad 則拒絕。夾取另測試 $0,\pm5,\pm10,\pm15$ degree 的 grasp roll 候選。

來源：`policy.py` 的 `Arm.__init__()` 第 29 行、`fk()` 第 56 行、`ik()` 第 71 行；`rollout.py` 的 `solve()` 第 103 行與 `phases()` 第 230 行。

### 4.2 原生規劃的 `single.Planning.ik`

原生規劃使用 native URDF 與 `kinematics.Model`，其 residual 為：

$$
r_{\rm native}(q)=\begin{bmatrix}
p(q)-p^*\\
0.11\,\operatorname{Log}(R(q)^\top R^*)\\
0.001(q-q_{\rm seed})
\end{bmatrix}.
$$

同樣使用有 joint bounds 的 `least_squares`，`max_nfev=85`，沒有傳入自訂 Jacobian。求解後若末端位置誤差大於 3 mm，或角度誤差大於 2°，丟出 `IKResidual`。

這些門檻是程式接受條件，不是實機定位精度量測。IK 的可達姿態也不自動等於無碰撞路線，仍須交給後續碰撞檢查。來源：`hardware/retail_grasp/single/planner.py`，`Planning.ik()` 第 391–402 行。

## 5. Quintic Profile：把幾何路線變成時間軌跡

只有關節路點並不足以指定執行速度。專案的 `trajectory_profile.Profile` 以 `scipy.interpolate.BPoly.from_derivatives`，從各 knot 的位置、速度、加速度建立 C² 五次多項式軌跡。

| Base limit | Arm joints | Finger coordinate |
|---|---:|---:|
| Velocity | 0.035 rad/s | 0.005 m/s |
| Acceleration | 0.014 rad/s² | 0.010 m/s² |
| Jerk | 0.025 rad/s³ | 0.035 m/s³ |

以上是基礎常數，不是所有情境的實際最終限值。`arm_rate` 依任務階段調整手臂速度；加速度、jerk 的倍率使用 $\min(arm\_rate,4.5)$ 的二次、三次方。另有外部 `rate` 時間倍率：內部完成時間伸縮後，程式再將時間軸除以 `rate`；若 `rate` 不為 1，速度、加速度與 jerk 還會分別乘上其一次、二次與三次方。

時間化先估各段 duration，再以 Bernstein 係數的 convex-hull bounds 約束導數，拉長超限區段，最多反覆六次並加上最終統一伸縮。它還可在適用的直線 span 加入平滑加減速與巡航段。

重規劃路線使用 `stop_at_knots=True`：所有 knot 速度設為零，保留已驗碰的直線 span，避免將折線圓滑後切入鄰近障礙。時間化完成後仍會重新抽樣驗碰。

原生短段輸出由 `window()` 產生：base horizon 為 0.32 s、base braking window 為 0.36 s，依速度縮短；未接近終點時加上速度與加速度為零的煞停末點。這是執行緩衝設計，不是已量測的實機停車距離。

來源：`hardware/retail_grasp/trajectory_profile.py` 第 5–9 行、`Profile.__init__()` 第 100 行、`window()` 第 153 行。這裡使用的是專案 Profile；本地 MoveIt launch 將 `ompl.request_adapters` 設為空字串，不能把此流程標成 MoveIt TOTG。

## 6. MoveIt 的場景、路線檢查與改道

### 6.1 把當前機器人與持袋幾何放入檢查

MoveIt 檢查的不是單一 TCP 點。`Planning.state()` 建立完整 `RobotState`，包含兩臂、夾爪、左腕相機 envelope；持袋時將 `carried_pouch` 附加到右側 fingertip，使用相對抓取變換與 `[0.040,0.15,0.20] m` 的包覆盒，指定允許接觸的 gripper links。

`GetStateValidity` request 使用空的 `group_name`，檢查完整狀態。失敗時保存接觸物件名稱與可得的接觸深度；關節超出 URDF limits 也會拒絕。來源：`hardware/retail_grasp/single/planner.py` 第 181–261 行。

### 6.2 先確定 Temporal 場景屬於本回合且仍有效

`scene_command()` 接受場景前會確認：

- capture SHA 與本回合一致，且非空。
- frame 是 `openarm_body_link0`。
- 時戳為整數，場景 age 在 0–450 ms。
- `covered` 必須為 False，碰撞盒格式有效。
- 若沒有碰撞盒，須已累積至少三次 clear reconstruction。

原生 lane 另外追蹤持袋 context，以免把上一個物體／狀態的場景接到新的任務階段。450 ms 是輸入接受條件，不是感知、規劃與實機停車的已驗證總延遲。

### 6.3 從量測關節檢查完整剩餘路線

`active.temporal_control.evaluate()` 接收 current q、完整 remaining path、loaded flag 與場景。current q 長度為 15，順序是左臂七軸、右臂七軸與一個 finger command；remaining path 為 $N\times15$。

第一個檢查將 current q 接在 remaining path 前面。如果全部通過，回傳 `proceed`。如果失敗不是因新增 `temporal_workspace` 占用，直接 `hold`；不把其他錯誤視為可忽略的障礙更新。

若新占用擋住路線，持袋時呼叫 `refine`，先挑最多九個 suffix knots，嘗試從量測起點接到可行的後段，並驗證其餘 suffix；空手則呼叫 `connect` 到原定終點。直接重接不可行時才嘗試 RRTConnect。

RRTConnect 從 start 與 goal 各長一棵隨機搜尋樹，嘗試連接；它是取樣式規劃器，不需要訓練集或神經網路 activation。[OMPL 官方說明](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTConnect.html)

### 6.4 規劃 request 與替代路線的再次驗收

| 項目 | 本地實作設定 |
|---|---|
| Service | `GetMotionPlan` |
| Group | `right_arm` 或 `left_arm` |
| Pipeline／planner | `ompl`／`RRTConnect` |
| Allowed planning time | 2.0 s |
| Planning attempts | 2 |
| Velocity／acceleration scaling | 0.1／0.1 |
| Goal joint tolerance | ±0.0003 rad |
| Returned endpoint tolerance | 0.001 rad，通過後精確設回要求的 start／goal |

外層 `planned_connection()` 最多重試四輪；起點或終點碰撞即停止。每次候選再作 dense interpolation validity check，總 joint-space 路徑長度大於 6.0 會拒絕。這個長度是關節空間折線長度，不是末端公尺距離，也不能換算成已量測的停止時間。

`dense()` 根據每段 $\sum_i|q_{b,i}-q_{a,i}|$ 與 spacing 決定插值數量。suffix 直接重接使用 0.012，外層候選路徑重驗使用 0.010；這些是關節變化量解析度，不是障礙距離或連續碰撞檢查保證。

規劃回來的路線必須從當前量測右臂角度開始，並到達原定最後角度。控制層將七軸替代路線還原成完整姿勢，建立 `Profile(stop_at_knots=True)`，再用 `curve_samples()` 對時間化曲線抽樣並呼叫 `validate`。抽樣密度依 Bernstein velocity hull 約束總手臂角度變化 0.012、finger 變化 0.001；過長曲線拒絕，最多 15000 個檢查點含末點。

全部通過才回傳 `reroute`；任何失敗回傳 `hold`。因此決策鏈為：

`Measured state → Check remaining path → Reconnect / RRTConnect if blocked → Retime → Revalidate → Execution gate`。

來源：`active/temporal_control.py` 的 `evaluate()` 第 38–118 行；`active/worker.py` 的 `planned_connection()` 第 50 行及 `refine` 分支第 272 行；`active/client.py` 的 `curve_samples()` 第 106 行；`single/planner.py` 的 `dense()` 第 64 行及 `plan()` 第 320 行。

## 7. 執行端與實際驗證範圍

規劃容器中的 MoveIt 不直接驅動機器人：`single/planning.launch.py` 關閉 `allow_trajectory_execution`，也停用 MoveGroup 的執行能力。Isaac 最後將關節位置目標交由 PhysX 執行；原生控制端透過 ROS 2 JointTrajectoryController 執行短段軌跡，並讀取關節與 controller state 回授。關節回授更新的是下次規劃起點與控制檢查，不會在線更新 RBF 權重。

以下限制會影響本圖的解讀：

- 原生 `--temporal-3d` 是選用通路，Temporal 端到端實機取放仍待驗收；尚無依據把兩個執行端畫成已可直接切換同一份數值軌跡。
- 單包 sim3d 等待感知／規劃回覆時暫停物理步進，不能以該結果聲稱實時避人或已量測實機停車表現。
- `integrated` 三包流程的 Temporal 權限為 MONITOR，HOLD 不會停止繼承的三包研究流程；其 3/3 放置紀錄不能充當 Temporal 避障閉環成功證據。
- RBF holdout 是四次示教中的一次整段保留測試，且端點適配評估使用真實端點；未驗證跨工位／跨物體泛化。
- 本文件為架構與保存資料查核，沒有新訓練、新 PhysX 實驗或新實機驗證。

## 8. 可核對的固定來源

以下本地檔案已與對應公開提交逐 byte 比較一致。來源屬於研究開發版本；本文件發布不代表對應研究 PR 已完成實機驗收。文中的路徑／symbol／行號指這些固定版本，避免因未來 main 變動而混用參數。

| 內容 | 固定來源 |
|---|---|
| Gaussian basis、權重輸出、端點適配、示教 IK | [policy.py · ca52181](https://github.com/Laiting20021202/social-safety-decision/blob/ca52181e93832fe5a5ef59cc50954202ccb74f7e/research/three_bag_imitation/policy.py) |
| 資料切分、相位重採樣、ridge fitting、holdout 評估 | [train.py · ca52181](https://github.com/Laiting20021202/social-safety-decision/blob/ca52181e93832fe5a5ef59cc50954202ccb74f7e/research/three_bag_imitation/train.py) |
| 保存的 session 與指標 | [training.json · ca52181](https://github.com/Laiting20021202/social-safety-decision/blob/ca52181e93832fe5a5ef59cc50954202ccb74f7e/results/three_bag_imitation/training.json) |
| Grasp seeds、Cartesian corridor shaping、逐點 IK | [rollout.py · ca52181](https://github.com/Laiting20021202/social-safety-decision/blob/ca52181e93832fe5a5ef59cc50954202ccb74f7e/research/three_bag_imitation/rollout.py) |
| 場景 gate、剩餘路線與 proceed／reroute／hold | [temporal_control.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/temporal_control.py) |
| Dense validation、suffix refine、重試 | [worker.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/worker.py) |
| 完整時間化曲線的抽樣 | [client.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/client.py) |
| C² quintic、導數限制、短段 window | [trajectory_profile.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/trajectory_profile.py) |
| RobotState、attached pouch、原生 IK、RRTConnect request | [planner.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/planner.py) |
| MoveIt 規劃與執行能力設定 | [planning.launch.py · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/planning.launch.py) |
| Sim/native 路由與 integrated MONITOR 範圍 | [sim3d README · 1a9dcc6](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/sim3d/README.md) |

MoveIt 的場景與狀態檢查概念另可參考 [MoveIt Humble PlanningScene API](https://moveit.picknik.ai/humble/api/html/classplanning__scene_1_1PlanningScene.html)；專案中的數值、門檻與接線仍以表列固定程式為準。
