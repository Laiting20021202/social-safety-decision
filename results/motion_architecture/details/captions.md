# 論文模型架構圖說

英文主圖說可直接作為論文 caption；下方提供繁中對照與可另置於方法節或補充材料的參數表。圖面沿用總圖的底色分區與標題，Motion 對應大寫 A–D、Temporal 對應大寫 A–F；層數、維度、激活函數及訓練設定集中於本頁。[圖稿與下載](README.md) · [來源版本](source-audit.json) · [保存的訓練紀錄](training-summary.json)

## Motion — English caption

**Demonstration-guided motion generation.** (A) Recorded arm joints and gripper positions are segmented into carry and return motions and aligned by normalized motion phase. Phase enters 17 fixed, normalized Gaussian basis functions, while the aligned targets Y = [q, g] reach the ridge fit through a separate supervision path. The fit produces two 17 × 8 weight matrices W, containing 272 learned coefficients, which are transferred to the inference readout. (B) Phase and W generate a seven-joint reference. In parallel, bounded inverse kinematics (IK) solves pick and place poses using the robot model and a posture seed. Endpoint adaptation combines these solutions with the learned reference; Cartesian corridor shaping and per-knot IK then produce the candidate joint path. (C) A quintic Profile assigns timing under derivative limits. MoveIt checks the remaining trajectory against the updated scene from measured joint positions. A blocked path triggers suffix reconnection or RRTConnect; every replacement returns through Profile and collision checking before execution, while repair failure requests HOLD. (D) Accepted trajectories reach Isaac/PhysX joint targets or short ROS 2 JointTrajectoryController segments, and measured joints feed subsequent checks. The native implementation currently uses demonstrated waypoints in place of the simulation RBF reference. Only the RBF readout is fitted in this motion module; IK, shaping, timing, and MoveIt are not trained models. The photographs and scene views are examples from different recordings, not a synchronized successful trial; native Temporal-assisted end-to-end execution remains unvalidated.

## Motion — 繁中圖說

**示教引導的動作生成。**（A）將記錄的手臂關節與夾爪位置切成 carry／return，依正規化動作相位對齊。相位通過 17 個固定且正規化的 Gaussian basis；對齊目標 Y = [q, g] 由獨立監督支路進入 ridge fit，得到兩組 17 × 8 權重 W，共 272 個學習係數，再交給推論 readout。（B）相位與 W 產生七軸關節參考；並行的有界 IK 依機器人模型與姿態 seed 求取放端點。端點適配結合兩路結果，經 Cartesian 走廊塑形及逐路點 IK 形成候選路線。（C）Quintic Profile 依導數限制時間化；MoveIt 從實測關節位置檢查當前場景下的剩餘軌跡。受阻時嘗試重接剩餘路線或 RRTConnect，替代路線須回到 Profile 與驗碰，失敗則要求 HOLD。（D）通過的軌跡交由 Isaac／PhysX 關節目標或 ROS 2 JointTrajectoryController 短段執行，回授供下一輪檢查。原生實作目前使用示教路點，模擬使用此 RBF 參考。此運動模組僅擬合 RBF readout；IK、塑形、時間化與 MoveIt 均不做模型訓練。照片與場景來自不同時間的紀錄，並非同步成功回合；原生 Temporal 輔助端到端執行仍待驗收。

### Motion — 補充參數

| 項目 | 保存實作的設定 |
|---|---|
| 資料與對齊 | 3 個完整示教 session，共 3,059 frames；獨立 holdout 1 個 session、1,016 frames。每段以 TCP／關節混合弧長建立相位，重採樣 101 點；9 carry、6 return，分別為 909／606 列。 |
| Gaussian 特徵 | 輸入為 scalar phase s；cᵢ = i/16，i = 0…16；σ = 1.15/16 = 0.071875；aᵢ = exp[−0.5((s−cᵢ)/σ)²]，φᵢ = aᵢ/Σaⱼ。中心與寬度固定，非影像 encoder–decoder。 |
| Ridge readout | X 為 N × 17，Y 為 N × 8；W = solve(XᵀX + 10⁻⁴I, XᵀY)。carry／return 各 17 × 8；路線取前 7 軸，finger 另受任務邏輯控制。沒有 epochs、learning rate 或 backpropagation。 |
| 端點與塑形 | q_warp(s) = q_rbf(s) + (1−s)[qₐ−q_rbf(0)] + s[qᵦ−q_rbf(1)]，再裁切關節限位。carry 保留 0.45 倍示教相對直線的偏移，另加 [0.018, −0.055, 0.10] m · sin(πs)；姿態用 SLERP，逐點解 IK。 |
| IK | 有界 nonlinear least squares；模擬 residual 係數為位置 1、rotation vector 0.10、seed 0.0008，max_nfev = 65；原生為 1／0.11／0.001，max_nfev = 85。兩套設定不能混用。 |
| Profile 與改道 | C² quintic interpolation，限制速度、加速度與 jerk；改道路線使用 stop_at_knots，密集複驗時間化後曲線。RRTConnect 的保存設定為 2.0 s、2 attempts；規劃嘗試不是訓練步數。 |
| 評估與執行範圍 | 保存的 RBF holdout 誤差使用已知真實端點，衡量路線形狀，並非自主取放成功率。模擬在等待場景／規劃時同步停住 PhysX，不能由本圖推論即時控制頻率。 |

公式、分段門檻、求解驗收與來源行號見[完整動作文件](../../../research/motion_architecture/details/motion.md)。

## Temporal — English caption

**Temporal MASt3R perception with voxel memory.** (A) The chest camera supplies previous and current RGB frames. (B) Both share a pretrained ViT encoder and enter two asymmetric decoders. At each decoder layer, cross-attention uses the opposite view's previous-layer tokens. (C) The current-view output branches into pretrained geometry and adapted features: the original decoder tail is restored for the DPT head, which also receives multiscale encoder and intermediate decoder tokens, while the adapted tail feeds a learned projector in parallel. Initial depth D₀ determines a metric scale at t0; scaled pointmap depth subsequently supports both calibrated voxel lifting and scene construction. The diagram simplifies the projector to the current view; implementation embeds both views but assigns zero depth and geometric support to the previous view. (D) Current geometric evidence and lifted features update learned memory H and geometric memory G across time. Their fused, 27-channel voxel volume feeds (E) a three-scale 3D encoder–decoder, whose skip concatenations connect features within the same time step. These skips are distinct from temporal recurrence, which does not feed the image Transformer. (F) Three output logits yield free, fixture, and pouch labels by argmax; the scene builder combines labels with metric geometry. Thin adaptation trains 105,348 parameters in the decoder tail, projector, retention scalar, and 3D CNN for 22 epochs, selecting epoch 16. Training and saved evaluation use RGB-D; t0-only depth followed by RGB-only operation requires matched validation, and native end-to-end acceptance remains pending. Photographs and scene views illustrate different recordings, not a synchronized successful trial.

## Temporal — 繁中圖說

**具有體素記憶的 Temporal MASt3R 感知。**（A）胸鏡提供前一張與當前 RGB。（B）兩張影像共用預訓練 ViT encoder，再進入兩套非對稱 decoder；每層 cross-attention 使用另一側的上一層 tokens。（C）當前影格輸出分成並行的幾何與特徵支路：還原原始 decoder 尾端供 DPT 幾何 head 使用，並接入 encoder 及 decoder 中間層的多尺度 tokens；適配後的尾端則送入 learned projector。t0 的初始深度 D₀ 決定尺度，後續縮放的 pointmap 深度同時支援校準後的 voxel lifting 與場景建立。圖中簡化只畫當前側 projector；實作兩側都算 embedding，但前一側的 depth 與幾何 support 為零。（D）當前幾何證據與提升後特徵，跨時間更新 learned memory H 與 geometric memory G，形成 27 通道體素體積。（E）三尺度 3D encoder–decoder 的 skip concatenation 只連接同一時刻的空間特徵，與跨時間的 H／G 記憶不同；記憶不回饋到影像 Transformer。（F）三個 logits 經 argmax 得到 free／fixture／pouch，場景建模器結合分類與公制幾何。thin adaptation 共訓練 105,348 個 decoder 尾端、projector、retention scalar 與 3D CNN 參數，跑 22 epochs，選第 16 epoch。訓練及保存評估使用 RGB-D；t0 後只用 RGB 的部署仍需一致條件驗證，原生端到端取放待驗收。照片與場景來自不同時間的紀錄，並非同步成功回合。

### Temporal — 補充網路參數

| 模組 | 層數、尺寸與激活函數 |
|---|---|
| Image input／ViT-L | 320 × 240 RGB resize 至 512 × 384，正規化至 [−1,1]；16 × 16 patches，24 × 32 = 768 tokens／view，1024D；共享 encoder 24 blocks、16 heads、MLP 1024→4096→1024，LayerNorm、GELU、attention softmax、RoPE100。 |
| Asymmetric decoders | Linear 1024→768；每側 12 blocks、12 heads、MLP 768→3072→768；self-attention → cross-attention → MLP，含 residual 與 LayerNorm（ε = 10⁻⁶）、GELU。最終每側 768 tokens × 768D。圖中 current 為 Decoder A，previous 為 Decoder B。 |
| Original tail／DPT | 還原尾端 bias 與原始 final LayerNorm；DPT taps [0,6,9,12] 包含 encoder 與 decoder 中間特徵，feature 256、last 128，ReLU；XYZ 為方向 × expm1(norm)，geometry confidence 為 1 + exp(x)。 |
| 未畫出的 descriptor head | checkpoint 的 CatMLP 與 DPT 並存：encoder／decoder 拼接 1792→7168→6400，pixel shuffle 16，得到 24D descriptor 與 confidence；descriptor 用 L2 normalization，confidence 用 exp。24D descriptor 不進入 Temporal projector。 |
| Adapted tail／projector | 僅更新兩側最後 decoder block 的 fc2.bias，以及共享 final LayerNorm 的 weight／bias，共 3,072 個 backbone 參數。projector 為 768→48、SiLU、48→8、Sigmoid，共 37,304 參數；8 × 24 × 32 特徵提升到體素空間。 |
| Metric lifting | s₀ = median(D₀/Z₀)，至少 200 個有效對應；後續用 s₀Zₜ。相機 K／base-from-camera T 校準；bilinear grid_sample、zero padding、align_corners=False。網格 48 × 64 × 32，voxel 12.5 mm，origin (0.10, −0.44, 0.08) m。 |
| Memory 與 fused volume | 27 通道 = 當前幾何 7 + 當前 learned features 8 + geometric memory G 4 + learned memory H 8。H 的 scalar retention 經 Sigmoid 為 0.9636314；G 固定衰減 0.97，並依可見 free-space 清除。跨幀間隔超過 1 s 會重置 H／G、保留 t0 尺度。 |
| 3D encoder | Local 27→12，Conv 1³，48 × 64 × 32；pool 2 後 12→16→16，Conv 3³，24 × 32 × 16；再 pool 2 後 16→24→24，Conv 3³，12 × 16 × 8。hidden block 為 Conv3d(bias=False) → GroupNorm(4) → SiLU。 |
| 3D decoder／logits | nearest upsample + 同時刻 skip concat：40→16，再 28→12，均 Conv 3³；最後 12→3 Conv 1³，無 activation。訓練 loss 使用 softmax／log-softmax，推論 argmax。3D CNN 共 64,971 參數；加 retention 1 個、tail 與 projector，合計 105,348。 |

### Temporal — 補充訓練與假設

| 項目 | 保存的 thin adaptation 設定 |
|---|---|
| 資料與監督 | Isaac 合成 RGB-D；64／16／24 train／validation／test layouts，每 layout 2 frames（ticks 360、1680）。訓練 64 pair + 64 chest + 24 legacy replay = 152 sequences，batch 2。fixture 由 boxes、pouch 由 watertight PhysX mesh containment 標記，其餘 free。 |
| 初始化與更新範圍 | 由 parent mast3r_joint_rgbd.pt 初始化；使用快取 pre-normalization tokens，僅訓練上表 105,348 參數，其餘 MASt3R 固定。線上推論全部 eval／frozen。 |
| Loss | Weighted CE（class weights [1,3,14]）+ 0.8(1 − mean Dice of fixture/pouch) + 0.30 free-space penalty + 0.62 fixture-boundary penalty；Dice smoothing 1，hit 門檻 76/255。 |
| Optimizer／schedule | AdamW；tail LR 1.4 × 10⁻⁴，新模組 LR 5.5 × 10⁻⁴，weight decay 5 × 10⁻⁵；cosine 22 epochs、eta_min 4.5 × 10⁻⁵；gradient norm clip 3；seed 20261130。 |
| Checkpoint selection | 依 pair／chest 的 pouch IoU、fixture IoU、surface coverage，加 legacy replay pouch IoU 選擇；thin_epoch = 16。繼承 metadata 中的 epoch = 25 不代表此輪 epoch。 |
| 部署假設 | t0 一次 RGB-D 建尺度，此後胸鏡 RGB；仍依賴相機內外參與機器人幾何。RGB-D 合成評估與後續預測深度部署具有輸入差異，尚未提供對等 RGB-only 或原生端到端實機驗收。分類標籤須有幾何支持才能形成碰撞障礙。 |

詳細 memory 公式、loss masks、增強設定、保存指標與來源行號見[完整 Temporal 文件](../../../research/motion_architecture/details/temporal.md)。兩圖沿用[原素材來源清單](../asset-sources.json)；本輪只重排圖面與圖說，未增加訓練或實驗結果。[source-audit.json](source-audit.json)中的 20 個來源版本維持不變，包含尚未隨此圖稿發布的本地快照。
