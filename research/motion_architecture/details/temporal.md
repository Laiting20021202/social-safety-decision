# Temporal 點雲與時序體素模型：架構、激活函數與訓練

![MASt3R pointmap 與 Temporal voxel occupancy 的詳細架構](../../../results/motion_architecture/details/temporal-pointcloud-detail.png)

[論文英文／繁中圖說與補充參數](../../../results/motion_architecture/details/captions.md#temporal--english-caption) · [圖稿下載與驗證](../../../results/motion_architecture/details/README.md)

本文件對應 2026-12-07 查核的專案 runtime 與實際載入 checkpoint。圖中的 Temporal 系統包含兩條相互配合的支路：**MASt3R 幾何支路估計每像素的三維位置；Temporal 支路把影像特徵、幾何證據與歷史記憶組成三維體素，再預測 free／fixture／pouch。** 場景建模器結合幾何支持與分類結果，產生供 MoveIt 使用的碰撞盒。

這裡的 activation function 是「激活函數」。ViT／decoder 的 GELU、projector／3D CNN 的 SiLU、特徵與記憶的 Sigmoid，以及輸出 head 的幾何後處理，作用位置各不相同。Temporal memory 位於三維體素空間，不回饋到 ViT encoder 或雙影格 cross-attention。

## 1. 目前究竟載入哪一版模型？

`hardware/retail_grasp/single/runtime.json:2` 固定模型、vendor 與核心程式的版本。本次唯讀檢查已確認 cache 中的 thin chest checkpoint，以及 `openarm-temporal-mast3r/src/{joint,network,live,volume}.py` 與 runtime 指定版本相符。

| 項目 | 本次核對值 |
|---|---|
| Runtime 封裝 SHA-256（manifest 的 `runtime_sha256`） | `29bbb5a754371c34837d1228128a9a36a8ff02a86323070cc90fe94b4c63290d` |
| `runtime.json` 本身的 SHA-256 | `0c4ce202828e1544a13071ac23b08ce2a60f4b48d9839f64ea47bcbcb39af1fc` |
| Thin chest checkpoint SHA-256 | `b80d0c4d2e4859a42cf53e6e13850ae1a4b61f7c0e0768f05259d0c5897ed212` |
| MASt3R backbone SHA-256 | `e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2` |
| MASt3R-SLAM vendor commit | `e6f4e3d474fad0e11f561482012be864ba8c3f17` |
| MASt3R subtree commit | `f1d41c602346b83db40270e2667f62e58fca829d` |
| 本次 thin adaptation 的選中 checkpoint | `thin_epoch=16`，訓練共 22 epochs |

下列網路尺寸已由實際 backbone checkpoint 的 `args.model` 與 tensor shape 核對。`img_size=(512,512)` 是模型保存的配置欄位，這個部署實際送入的影像是 **512×384**，不應據配置欄位把圖畫成正方形輸入。

## 2. Image-pair encoder 與雙 decoder

線上輸入是固定胸鏡的當前 RGB 與前一張 RGB。每張原始影像為 320×240，經 resize 至 512×384，再把 RGB 數值正規化到 `[-1,1]`。兩張影像共用一個 ViT-L encoder，先各自提取特徵；接著送入兩套參數不同的 decoder，利用 cross-attention 交換兩張影像的資訊。

| 模組 | 實際尺寸／設定 | 功能 |
|---|---|---|
| Patch embedding | 16×16 patch；24×32＝768 tokens／view；token dimension 1024 | 將影像轉成空間 token 序列 |
| Shared ViT-L encoder | 24 blocks；16 attention heads；MLP 1024→4096→1024 | 各影格的視覺特徵提取 |
| Encoder normalization／activation | LayerNorm；GELU | 穩定特徵尺度與提供非線性 |
| Decoder projection | Linear 1024→768 | 將 encoder 特徵轉成 decoder 維度 |
| Two asymmetric decoders | 各 12 blocks；各 12 heads；MLP 768→3072→768 | 雙影格互相參照 |
| Decoder normalization／activation | LayerNorm，ε＝10⁻⁶；GELU | 特徵正規化與非線性 |
| Positional encoding | RoPE100 | 保留影像 token 的位置關係 |
| Final tokens | 每張 768 tokens × 768 dimensions | 幾何 head 與 Temporal projector 的特徵來源 |

每一個 decoder block 的主要順序是 self-attention → cross-attention → MLP，並有 residual connection 與 normalization。cross-attention 的 query 來自自己這側；key 和 value 來自另一影格。兩個 decoder 都以**上一層的兩側結果**計算這一層，不是先更新 A，再把已更新的 A 餵給 B。

注意力的權重經 softmax 正規化；GELU 是 MLP 中的逐元素非線性，兩者作用不同：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
\qquad \operatorname{GELU}(x)=x\Phi(x).
$$

來源：`openarm-temporal-mast3r/src/live.py:60`；固定 vendor `dust3r/dust3r/model.py:171` 與 `dust3r/croco/models/blocks.py:171`。MASt3R 的上游方法見[原論文](https://arxiv.org/abs/2406.09756)與[官方程式](https://github.com/naver/mast3r/tree/f1d41c602346b83db40270e2667f62e58fca829d)。

## 3. 幾何支路：Pointmap、confidence 與 descriptor

實際 checkpoint 使用 `head_type='catmlp+dpt'`、`output_mode='pts3d+desc24'`。它同時具有三維幾何 head 與 dense matching descriptor head；目前線上幾何主要取用 **current-frame pointmap 的 Z**。24 維 descriptor 沒有作為 Temporal occupancy head 的輸入。

| 支路 | 層級與輸出 | 激活／後處理 |
|---|---|---|
| DPT geometry head | 取 token 層 `[0,6,9,12]`；feature dimension 256、last dimension 128；輸出 XYZ pointmap 與 geometry confidence | fusion／regression head 使用 ReLU；XYZ 使用向量方向與 `expm1(norm)` 徑向映射；geometry confidence＝`1+exp(x)` |
| CatMLP descriptor head | 拼接 encoder 1024D 與 decoder 768D；1792→7168→6400；pixel shuffle 16；輸出每像素 24D descriptor＋1 confidence | descriptor 做 L2 normalization；descriptor confidence＝`exp(x)` |

因此「pointmap 的深度」「confidence」「descriptor」不是同一種張量，也不是全部經過 Sigmoid。幾何向量的後處理可概念化為：

$$
\hat{\mathbf X}
=\frac{\mathbf u}{\|\mathbf u\|}
\operatorname{expm1}(\|\mathbf u\|),
\qquad
c_{geom}=1+e^a.
$$

實作對零範數有數值處理；上式用來說明「方向 × 非線性長度」的映射，並不是一般分類機率。

### 保留預訓練幾何，另行適配 Temporal 特徵

本專案只適配 decoder 最後一層的部分 bias 與 final LayerNorm。為了讓幾何支路保留原始預訓練 head 的行為，`live.py:72` 在呼叫幾何 head 前還原原本的尾端 bias／LayerNorm：

```text
restored_tokens = pre_norm_tokens − trained_last_bias + original_last_bias
geometry_tokens = original_LayerNorm(restored_tokens)
```

Temporal projector 則使用適配後的尾端特徵。詳細圖因此把「原始 geometry head」與「適配後 Temporal projector」畫成兩條支路，不把 occupancy 類別預測當作所有三維點的生成來源。

來源：`openarm-temporal-mast3r/src/live.py:72`；固定 vendor `mast3r/catmlp_dpt_head.py:42`、`dust3r/dust3r/heads/postprocess.py:22`。

### t0 深度尺度與後續 RGB-only 幾何

目前 stream 在起始時刻以 RGB-D 對齊的深度 $D_0$ 與預測深度 $Z_0$ 求尺度：

$$
s_0=\operatorname{median}(D_0/Z_0).
$$

計算至少需要 200 個有效對應點。之後使用 $s_0Z_t$，不再把持續的真實深度串流當作輸入。原始 pointmap 下採樣為 160×120；進行 voxel lifting 前再放大到 320×240，輸出的 `optical_mm` 仍為 160×120。

這是「t0 一次深度初始化，後續用 RGB 預測幾何」，不是模型本身從來沒有接觸過深度監督。[目前 stream 實作](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/temporal_stream.py#L31)

## 4. Temporal projector、voxel lifting 與 27 通道

Temporal projector 把 decoder 的高維特徵壓成 8 維，再把這些特徵投影到以機身為基準的三維格子。這使不同時間的觀測可以在相同 voxel 位置累積，而不必把記憶保存在影像像素座標中。

```text
Adapted final tokens [B,T,2,768,768]
  → Linear 768→48 → SiLU
  → Linear 48→8 → Sigmoid
  → [B,T,2,8,24,32]
  → calibrated grid_sample
  → [B,T,2,8,48,64,32]
```

其中 `B` 為 batch、`T` 為序列時間、`2` 為兩個 view／影格。這個 8D feature 由新 projector 學得，與 MASt3R 原有的 24D matching descriptor 是不同表示。

投影使用已知相機內參 K 與 base-from-camera 外參 T，將 voxel 中心投影至影像特徵圖；`grid_sample` 設定為 bilinear、zero padding、`align_corners=False`。體素網格固定為：

| 項目 | 值 |
|---|---|
| Grid resolution | 48×64×32 |
| Voxel size | 12.5 mm |
| Grid origin | `(0.10, −0.44, 0.08) m` |
| Physical extent | `0.60×0.80×0.40 m` |

進入 3D CNN 前，實際按以下順序拼成 27 通道：

| 通道數 | 內容 | 提供的資訊 |
|---:|---|---|
| 7 | Current geometric evidence：surface-hit support 1、observed-free 1、behind-surface evidence 1、robot occupancy 1、weighted RGB 3 | 當前射線、表面、機器人與顏色證據 |
| 8 | Current lifted learned features | 當前影像學得的局部表示 |
| 4 | Geometric memory：surface-hit support 1＋RGB 3 | 過去幾何觀測的保存 |
| 8 | Learned temporal memory | 過去學得特徵的保存 |
| **27** | **3D CNN input** | **目前觀測與歷史證據的聯合表示** |

`joint.py` 用 `COLUMNS=[0…6,15…18]` 選取幾何欄位，刻意跳過舊 volume 的 descriptor 欄位；不是把 generic volume 的 19 通道完整接上去。

目前部署的兩個 view 都來自胸鏡：當前影格與前一影格。第二個 view 的 depth 明確置零，因此其 surface weight 為零；上一張影像主要經由 cross-attention 影響當前 tokens，不能把這條部署路徑理解為兩個都有量測深度的 stereo 相機。

來源：`openarm-temporal-mast3r/src/joint.py:15,18,66`、`openarm-temporal-mast3r/src/volume.py:12`；[stream 的第二個 view 處理](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/temporal_stream.py#L21)。

## 5. 兩種 memory：保存什麼、何時清除？

Temporal 使用兩種體素記憶。幾何 memory 保存「曾看見的表面與顏色」；learned memory 保存 8 維特徵。兩者都根據可見 free-space 證據清除舊資訊。這個機制是因果 voxel recurrence，沒有 GRU、LSTM 或 temporal Transformer。

設 $L_{t,v}$ 為第 $v$ 個 view 提升至 voxel 的特徵，$w_{t,v}$ 為該 voxel 的 surface weight，先形成當前特徵與 hit support：

$$
F_t=\frac{\sum_v w_{t,v}L_{t,v}}{\max(1,\sum_v w_{t,v})},
\qquad h_t=\max_v w_{t,v}.
$$

分母下限在程式中確實是 **1**。當支持不足時，這個式子保留低支持的衰減幅度，不會把微弱證據重新放大成滿強度的平均特徵。

Learned memory 的更新為：

$$
clear_t=(free_t>0.5)\land(h_t<0.12),
$$

$$
H_t=F_t+(1-h_t)\sigma(r)
\left[H_{t-1}\odot\mathbf1_{\neg clear_t}\right].
$$

初始記憶為零。部署 checkpoint 的 retention scalar 為 $r=3.277003765$，經 Sigmoid 得 $\sigma(r)=0.9636314$。新表面被看見時，$(1-h_t)$ 降低舊記憶的比例；沒有新 hit、也沒有可靠 free-space 清除證據時，舊記憶按 retention 保存。這不是對整個歷史序列重新作 attention。

另外 4 通道 geometric memory 使用固定 **0.97** 衰減。在可見 free evidence 且 hit 小於 0.12 時清除；其餘情況在目前觀測與衰減後舊觀測之間，保留較強 hit 所對應的 hit＋RGB。stream 的時間戳若中斷超過 1 秒，會重置這兩種 memory，但沿用 t0 尺度。

來源：`openarm-temporal-mast3r/src/joint.py:45`、`openarm-temporal-mast3r/src/volume.py:124`；[stream 記憶重置](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/temporal_stream.py#L119)。

## 6. 三維 encoder–decoder：三尺度 3D CNN

這一段才是專案新增的三維 encoder–decoder。它先降低體素解析度取得較大空間範圍的上下文，再逐步上採樣，並接回高解析度 skip features，以預測每個 voxel 的類別。

除最後 logits convolution 外，每個 hidden block 均為：

```text
Conv3d(bias=False) → GroupNorm(4 groups) → SiLU
```

| Stage | Channels | Spatial resolution | 操作 |
|---|---:|---:|---|
| Local encoder | 27→12 | 48×64×32 | Conv 1³ |
| Middle encoder | 12→16→16 | 24×32×16 | MaxPool 2；兩個 Conv 3³ |
| Deep encoder | 16→24→24 | 12×16×8 | MaxPool 2；兩個 Conv 3³ |
| Middle decoder | 24＋16＝40→16 | 24×32×16 | Nearest upsample；concat middle skip；Conv 3³ |
| Local decoder | 16＋12＝28→12 | 48×64×32 | Nearest upsample；concat local skip；Conv 3³ |
| Logits head | 12→3 | 48×64×32 | Conv 1³；無 activation |

這裡沒有 transpose convolution、BatchNorm 或可學習的 upsampling kernel。上採樣採 nearest interpolation，空間細節由 skip connection 與後續卷積整合。

三個類別固定為 `0=free`、`1=fixture`、`2=pouch`。訓練時 loss 使用 softmax／log-softmax；線上則直接對三個 logits 取 argmax。Sigmoid 出現在 8D projector 與 retention scalar，並不是三分類的最終 activation。

來源：`openarm-temporal-mast3r/src/network.py:7`；[線上 argmax](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/single/temporal_stream.py#L81)。

## 7. 哪些參數真的有訓練？

專案沿用官方預訓練 MASt3R，適配範圍限於 decoder 尾端的一小部分，以及新加入的 projector、memory scalar、3D CNN。**105,348 是這次可訓練參數數量，不是整個 MASt3R 系統的總參數數量。**

| 可訓練項目 | 參數數量 |
|---|---:|
| 兩個 decoder 最後一層 `mlp.fc2.bias` | 1,536 |
| Shared final LayerNorm weight＋bias | 1,536 |
| 768→48→8 projector | 37,304 |
| Memory retention scalar | 1 |
| 三尺度 3D completion head | 64,971 |
| **合計** | **105,348** |

Backbone 中實際可訓練的四個 tensor 是：

```text
dec_blocks.11.mlp.fc2.bias
dec_blocks2.11.mlp.fc2.bias
dec_norm.weight
dec_norm.bias
```

其餘 backbone 權重固定。訓練使用已快取的 pre-normalization tokens，再加上可訓練 bias 與 LayerNorm；不是每個 batch 都重新跑整個 ViT 並更新所有 encoder／decoder 權重。線上 inference 時，整個模型皆為 eval／frozen。

來源：`research/shelf_restock/train_thin.py:63`、`openarm-temporal-mast3r/src/live.py:39`；參數數量由實際 checkpoint 對應模型逐模組核算。

## 8. 這個 thin chest checkpoint 如何訓練？

### 資料、標籤與初始化

本次訓練使用 Isaac 的 thin-laminate 合成布局，train／validation／test 分別為 **64／16／24 layouts**。每個 layout 取 2 frames，對應物理 tick 360、1680。每個布局製作 synchronized pair 與 temporal chest 兩種輸入，因此訓練包含 `64 pair＋64 chest＋24 legacy replay＝152 sequences`，batch size 為 2 sequences。

標籤直接由合成場景產生：fixture boxes 對應 class 1；watertight PhysX mesh 的 voxel-center containment 對應 pouch class 2；其餘為 class 0。這些是合成幾何監督，不是人工為每張真實照片標點雲。

訓練初始化自 parent `mast3r_joint_rgbd.pt`。前一版 chest checkpoint 只用於 baseline 評估，不是此輪優化的初始化來源。資料增強包含低曝光 gain `[0.045,0.65]`、gamma `[0.95,1.35]`、RGB noise 標準差 1.5；訓練深度另加標準差 0.4–1.8 mm 的 noise，以及 0–4.5% dropout。

### Loss

主 loss 同時處理類別不平衡、occupied 類別重疊、可見 free space 與 fixture 邊界：

$$
L=L_{weightedCE}
+0.8\left(1-\operatorname{meanDice}_{fixture,pouch}\right)
+0.30L_{free}
+0.62L_{fixtureBoundary}.
$$

| 項目 | 實際設定與意義 |
|---|---|
| Weighted cross-entropy | class weights `[1,3,14]`，增加稀少 pouch 類別的權重 |
| Dice | 對 fixture、pouch 的平均 Dice；smoothing＝1 |
| Free-space penalty | mask 為 `geo.free>0 & ~hit & truth==0`；對 free 類別的 negative log probability |
| Fixture-boundary penalty | hit 且位於 GT fixture 的 3³ max-pool 鄰域，排除 pouch；對 fixture 類別的 negative log probability |
| Hit 判定 | packed support `>76/255` |

### Optimizer、schedule 與模型選擇

| 項目 | 實際設定 |
|---|---|
| Optimizer | AdamW |
| Decoder tail bias＋LayerNorm learning rate | `1.4e−4` |
| Projector＋retention＋3D CNN learning rate | `5.5e−4` |
| Weight decay | `5e−5` |
| Schedule | Cosine，22 epochs，eta_min＝`4.5e−5` |
| Gradient clipping | global norm 3 |
| Seed | `20261130` |
| 選中 checkpoint | 第 16 epoch；train loss `0.3010173`；validation selection score `0.5147014` |

Validation selection 結合 pair／chest 的 pouch IoU、fixture IoU、surface coverage，以及 legacy replay pouch IoU：

$$
S=\sum_{m\in\{pair,chest\}}
\left[0.30IoU_{pouch}^{m}+0.12IoU_{fixture}^{m}
+0.04\min(coverage^{m},0.8)\right]
+0.08IoU_{pouch}^{legacy}.
$$

checkpoint 同時保留 `epoch=25`，但這是 parent 的繼承 metadata；本輪 thin adaptation 的正確欄位是 **`thin_epoch=16`**。不能用舊欄位把這次訓練描述成 25 epochs。

來源：`research/shelf_restock/train_thin.py:23,63,95,124`、`openarm-temporal-mast3r/src/network.py:37`、`results/thin-pouch/model/training.json:18,1689`。

### 已保存的 held-out 結果

以下是 24 個 synthetic test layouts、每 layout 2 frames 的既有結果；本次架構整理沒有重新訓練或重跑評估。

| Mode | Free IoU | Fixture IoU | Pouch IoU | Pouch precision | Pouch recall | Surface coverage |
|---|---:|---:|---:|---:|---:|---:|
| Chest | 0.97943 | 0.62634 | 0.42847 | 0.54774 | 0.66303 | 0.89149 |
| Pair | 0.97763 | 0.61771 | 0.45722 | 0.57880 | 0.68520 | 0.92314 |

`surface_coverage` 計算的是「具有 ray-hit support 的 voxels 被分類為 occupied 的比例」，不是完整表面的三維重建 recall，也不是自主夾取成功率。來源：`results/thin-pouch/model/training.json:120`。

## 9. 點雲與分類結果如何轉成 MoveIt 障礙？

幾何 pointmap 經 t0 尺度轉成 metric depth／base-frame points；Temporal 支路提供 voxel 類別。`active/metric.py` 再以 t0 靜態表面重新註冊深度，使用 FK 排除機器人、已夾持物、已放置物及 shadow，最後以幾何支持聚類成障礙盒。

```text
MASt3R pointmap → t0 metric scale → registered base-frame points
                                               ↓
Temporal class labels ───────────→ supported clustering + ownership filtering
                                               ↓
                            retained obstacle boxes → MoveIt PlanningScene
```

目前的場景形成規則包括：

- voxel 至少有 3 個點，或具有 nonzero semantic label 且至少有 2 個點，才成為可用支持。
- 每個 component 至少有 10 個點，並分割成 0.08 m surface patches。
- 碰撞盒 padding 為 `12.5 mm＋registration error`。
- 遮擋時保留既有障礙；連續 3 次可見 free-space 證據才清除。

因此三類 occupancy 不是直接轉成「所有非零 voxel 都是碰撞物」。**純 labels 不會單獨建立或清除 collision volume**；分類結果只能與幾何支持共同影響場景。這也解釋了為何詳細圖需要保留 pointmap 與 voxel classifier 兩條支路。[場景支持、聚類與記憶程式](https://github.com/Laiting20021202/social-safety-decision/blob/1a9dcc6d0bd8a6da68d3a13baaf0418f69a33a3a/hardware/retail_grasp/active/metric.py#L133)

## 10. 上游預訓練、專案訓練與目前部署的界線

官方 MASt3R 提供 pointmaps 與 dense matching descriptors；本專案新增 voxel recurrence、27 通道三尺度 CNN 與 thin-pouch adaptation。上游來源可參閱[MASt3R 原論文](https://arxiv.org/abs/2406.09756)及[官方訓練說明](https://github.com/naver/mast3r#our-hyperparameters)。原論文寫 35 epochs，目前官方 released metric recipe 寫 50 epochs；本次能確認已下載權重的架構、SHA 與使用方式，不能把其中任一公開 recipe 冒稱這個權重的完整訓練日誌。

專案的 thin-chest 訓練和上表 held-out 指標使用 **RGB-D 幾何**；目前上線 adapter 則在 t0 後改用 pointmap-derived Z，仍載入同一個 RGB-D thin-chest checkpoint。沒有查到這個完整「t0 depth → 後續 RGB-only」部署分布的獨立重訓紀錄，或同規格的真實 GT 深度 benchmark。因此 synthetic RGB-D IoU 不能直接當作這個 RGB-only 線上閉環的精度。

最小補驗方式是固定 checkpoint、序列與 scene builder，對既有 chest replay 分別輸入「原 depth」及「t0 後 predicted Z」，比較幾何殘差、三類 IoU 與 scene-box retention。這是尚待執行的配對實驗，不是本次已新增的結果；原生 Temporal 端到端實機取放驗收仍待完成。

## 激活函數與訓練角色速查

| 位置 | 函數／操作 | 本專案是否訓練此處？ |
|---|---|---|
| ViT encoder MLP | GELU | Encoder 固定 |
| Attention weights | Softmax | Attention weights 固定；沒有 temporal memory 回饋 |
| Decoder MLP | GELU | 只適配最後一層兩個 `fc2.bias`，其餘 MLP 權重固定 |
| Final normalization | LayerNorm | 適配 weight＋bias；幾何支路還原原始值 |
| DPT hidden layers | ReLU | 預訓練幾何 head 固定 |
| Geometry output | 徑向 `expm1`；confidence `1+exp` | 固定後處理 |
| 24D descriptor | L2 normalization；confidence `exp` | 此 descriptor 不接入 Temporal head |
| New projector hidden | SiLU：$x\sigma(x)$ | 訓練 |
| 8D feature output | Sigmoid | 訓練 projector 的線性層 |
| Learned memory retention | Sigmoid：$1/(1+e^{-r})$ | 訓練一個 scalar $r$ |
| 3D CNN hidden | GroupNorm＋SiLU | 訓練 |
| 3-class logits | 無 activation；訓練用 softmax/log-softmax，推論用 argmax | 訓練 logits convolution |

本文件的專案數值以固定 runtime、實際 checkpoint 與保存的訓練紀錄為依據。尚未公開於主線的來源以 repository path／行號記錄，不假設讀者的乾淨 checkout 已包含模型權重或研究分支程式。
