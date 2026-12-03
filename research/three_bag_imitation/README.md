# OpenArm 逐包上架示範

右臂在白桌的同一處側夾一包鱈魚香絲。進料時袋子的長邊著桌，袋面靠著黑色泡棉側邊。右臂把袋子轉正，讓短底邊落在貨架上，鬆爪後用張開的手指輕推袋底。放穩一包、手臂離開補料區後，下一包才會出現在白桌上。三包都以同一條中心線為目標，印刷面朝前，從背板往外排。最後右臂回到示範起點。

右指尖的目標在 168 mm 長袋直立後距底封口 58 mm、距最近長側邊 41 mm。進料時沿袋面取這個位置，袋子橫放也會夾到同一塊填充區。抬升期間以兩個手指各自的接觸位置與接觸衝量核對實際夾點。

開發場景 21 的錄影全長 1 分 45 秒。右爪約在 00:04、00:35、01:06 閉合，01:36 開始回到示範起點，01:41 切到貨架正上方。三包的雙指平均接觸位置距直立袋底 63.2–71.8 mm，距最近側邊 30.2–47.2 mm。袋身各抬高 115–118 mm。上架後三包中心的橫向跨度為 6.5 mm，袋面相對背板的最大水平偏角為 2.94°。[完整模擬影片](../../results/three_bag_imitation/three-bag-demo.mp4) · [完成後俯視圖](../../results/three_bag_imitation/shelf-finish.jpg)

固定抓法與控制參數後，另測 12 組未參與調整的 Isaac 場景，預計 36 包。33 包實際進料，33 包全部量到雙指在下半填充區接觸並抬離白桌，接觸高度為距直立袋底 60.5–72.9 mm、最近側邊距離 26.5–50.6 mm。10 組執行完三次取放與回位，6 組通過完整三包驗收，含最後一秒的持續承重、袋面角度、單包橫移與全列 20 mm 跨度限制。兩組因前一包未站穩而提前結束。其餘四組完成動作後仍有橫移超標或支撐不穩。12 組均未記錄到手臂撞擊固定物、自碰或碰到其他袋子。這次的下半部深夾與上架後排齊分別記錄。實機使用固定工位參考，模擬則在放置時可讀取三維袋形與支撐面。[逐回合驗證](../../results/three_bag_imitation/qualification.json) · [Isaac 場景](../../results/three_bag_imitation/ThreeBagOpenArm.zip) · [示教權重](../../results/three_bag_imitation/three-bag-bc.npz)

## 多模態搬運與空手回程

動作分段 Transformer（ACT）和多模態徑向基底模型（RBF）使用相同的三回示教訓練，第四回整段留出。輸入包括胸口與固定左側的彩色畫面、胸口 temporal MASt3R 的袋子與設施網格、七軸角度、指位及驅動回授。每次預測接下來 0.1–0.8 秒的八組右臂關節及指位。示教的標籤來自手帶操作時實測的從臂動作。七軸力矩與單指關節力估計值可用，專家送出的馬達命令與指腹壓力分布均無紀錄。[多模態 ACT 權重](../../results/three_bag_imitation/multimodal-act.npz) · [多模態 RBF 權重](../../results/three_bag_imitation/multimodal-rbf.npz) · [示教資料與訓練方法](MULTIMODAL.md)

在保留回合的 417 個重疊視窗中，兩個模型根據當下與之前的觀測預測未來。0.8 秒後指尖位置的均方根誤差為 ACT **59.14 mm**、多模態 RBF **74.79 mm**、保持當前姿勢 **96.21 mm**。推論時遮住 MASt3R 幾何網格，兩者的誤差反而降至 **56.46 mm** 和 **59.88 mm**。加入幾何在這次獨立示教中未改善短期預測。417 個視窗都取自同一次示教，跨場景上架須另看三包物理驗收。[資料切分、訓練與消融](../../results/three_bag_imitation/multimodal-training.json) · [動作投影比較](../../results/three_bag_imitation/multimodal-projection.json)

Isaac Sim 4.5 在持袋搬運與空手回程使用模型建議的七軸動作，把每次修正的向量長度限制在 0.04 rad，保留各段終點。抓取與落架使用模擬器提供的袋姿和支撐面，夾爪由接觸回授控制。模擬輸入使用七軸力矩，並將兩指滑軸沿開口方向的量測力相加，取得共同開口力（N）。缺少有效軸力量測時會遮罩該輸入。評估夾持時另由 PhysX 接觸衝量換算每指法向力。持袋搬運段由隔離在 ROS domain 189 的 MoveIt 逐段檢查手臂、包裝、工位與手部區域，必要時重新規劃。空手回程執行有界的七軸修正，兩種動作皆由 PhysX 執行。[隔離規劃啟動器](run_planned.sh) · [三包比較程式](compare_stocking.py)

### 三包上架與架距

第一批在原工位比較，兩個學習模型使用 MoveIt。第二批將貨架移近 35 mm，以另外四組場景重測，並在兩個學習模型加上獨立的雙機位人手觀測器。同四組近架場景另做無人力學消融，停用該觀測器並保留時序幾何、MoveIt 與夾持控制。每格依次列出通過整輪數、通過單包驗收數及確認張爪次數。[原工位逐場結果](../../results/three_bag_imitation/multimodal-isaac-first.json) · [近架含觀測器](../../results/three_bag_imitation/multimodal-isaac-final.json) · [近架無人力學消融](../../results/three_bag_imitation/multimodal-mechanics.json)

| 四組配對場景，每組三包 | 原 `seam` | 多模態 RBF | ACT |
|---|---|---|---|
| 第一批，原工位 | 0/4 輪，5/12 包，8 次張爪 | 0/4 輪，0/12 包，8 次張爪 | 0/4 輪，1/12 包，8 次張爪 |
| 第二批，近架，學習組啟用觀測器 | 3/4 輪，10/12 包，12 次張爪 | 0/4 輪，0/12 包，5 次張爪 | 0/4 輪，0/12 包，3 次張爪 |
| 同四組近架，無人力學消融 | 3/4 輪，10/12 包，12 次張爪 | 1/4 輪，6/12 包，8 次張爪 | 2/4 輪，8/12 包，11 次張爪 |

第二批場景中沒有放入訪客。啟用觀測器的八個模型回合都因疑似人手、遮蔽或手部深度不足而提前停留。表中的單包欄只計通過驗收的袋子，提前停留仍以原訂 12 包為分母，無法由此推算掉袋數。原 `seam` 各列都沿用既有的示教及接觸控制，完整通過率包含各組加入觀測器及規劃器的差異。在無人力學消融中，RBF 還有兩回因 MoveIt 回覆逾時停留，ACT 有一回因搬運終點的右腕連桿與持袋幾何重疊而停留。

另在四個未參與調整的原架場景加入搬運前的夾持核對。控制器在搬運初段停穩，連續 0.5 秒以兩指法向力、雙機位和關節回授核對持袋後，再從實測姿勢規劃。ACT 與 RBF 都是 **0/4 輪**，各只確認一次張爪，八回都提前停止，沒有最終單包驗收。七回因相機無法確認疑似手部空間已淨空，一回 ACT 在觀測時限內未穩定。兩種候選仍限於模擬研究。[四組新場景與每次停留原因](../../results/three_bag_imitation/multimodal-verified-transfer.json)

為量測架距的影響，另用第二批相同的四個種子在兩種架距重跑 `seam`。原架距通過 **2/4 輪、7/12 包、10 次張爪**，貨架移近 35 mm 後為 **3/4 輪、10/12 包、12 次張爪**。架距在模擬中調整，實體工位仍須獨立量測。近架參考影片記錄原 `seam` 在場景 81223 完成三包，片長 2 分 47 秒，三包中心的橫向跨度為 6.43 mm。[同四種子的架距比較](../../results/three_bag_imitation/multimodal-rack-study.json) · [原策略近架參考影片](../../results/three_bag_imitation/near-rack-reference.mp4) · [該片的逐包驗收](../../results/three_bag_imitation/near-rack-reference.json)

**ACT 三包影片**採用同一近架場景 81223，在已知無人的模擬中單獨驗證力學與搬運軌跡，關閉獨立觀測器。片中記錄 15 次含 temporal MASt3R 幾何的模型查詢、9 段 MoveIt 搬運檢查。三包分別抬高 116.4、115.3、114.2 mm，在架上通過各項驗收，三包中心的橫向跨度為 2.69 mm，手臂回到起點。影片長 2 分 52 秒。使用完整觀測器的同場景結果另列於上表。[觀看 ACT 三包模擬](../../results/three_bag_imitation/multimodal-act-stock.mp4) · [錄影回合的接觸、軌跡及規劃紀錄](../../results/three_bag_imitation/multimodal-act-stock.json)

近架場景 81223 另比較兩種搬運時序。ACT 在段落間延續上一個指令（`--continuous-carry`）時，第一包的搬運由 4.467 秒縮至 4.100 秒，七軸加速度的均方根由 1.157 降至 0.878 rad/s²。兩種時序都通過三包驗收，完整任務的模擬時間由 172.50 秒縮至 170.63 秒，約少 1.1%。計時排除推論與規劃耗時。這項比較限於一組無人模擬。[三段搬運與每物理步的限值檢查](../../results/three_bag_imitation/multimodal-timing.json)

### 人手漏檢與中斷恢復

胸口時序重建使用前後兩張胸口 RGB 與當下對齊深度。固定左側提供另一視角。兩機位的人手偵測各自追蹤影像中的關鍵點與光流。模型封存檔附原訓練相機設定，示教回放採胸口相機的實測位姿，模擬採當次場景相機的位姿。重跑時需另備與清單相符、已取得使用權的 MASt3R backbone。[時序解碼頭與推論程式](../../results/three_bag_imitation/thin-chest-runtime.zip) · [檔案指紋](../../results/three_bag_imitation/temporal-runtime.json) · [各程序與介面](../../docs/ARCHITECTURE.md#三包上架的模擬規劃)

真實示教影像離線抽查 36 對畫面，其中 20 對可見人手。合用雙視角的時序偵測找到 17 對，餘下三對漏檢。進一步要求手部區域有足夠深度，只剩 12/20 對。在同批已看過的畫面補做旋轉與分區偵測，合計找到 19/20 對，仍漏一對。此指標以畫面中找到任一隻手計分。有兩個案例雖找到後方的手，前景的手仍漏檢。這項事後檢查只判讀二維影像中是否有手。[真實 RGB-D 手部抽查](../../results/three_bag_imitation/hand-observer-replay.json) · [旋轉與分區重播](../../results/three_bag_imitation/hand-regional-replay.json)

模擬在偵測到手、入口遮蔽或資料過期時停留。攝影機須重新看清疑似有人手的空間，並連續淨空 0.65 秒。搬運時還需確認雙臂靜止，從當下姿勢重新通過 MoveIt 檢查才繼續。單獨重播規劃時，淨空原路通過 267 個狀態檢查，只有靜止左臂受阻也會停留。確認人手撤出後，MoveIt 拒絕一條持袋擦到背板的路徑，找到另一條可通行的繞道，兩條候選共查 1,116 個狀態。進入人機共域實機前，仍需有安全等級的防護裝置，並在現場量測該工位的偵測涵蓋範圍、停臂距離與時間。[MoveIt 停留與重規劃重播](../../results/three_bag_imitation/moveit-hand-replay.json)

**四種遮蔽與人手情境共五回測試**，皆使用原架距、場景 81223、ACT 與獨立雙機位觀測器。左相機失去深度 1.5 秒的情境重跑兩次。兩回都於物理步 1005 進入停留，1007 確認雙臂靜止。深度恢復後，兩回都在第 1275 步以當下姿勢通過 MoveIt 的 546 個狀態檢查並續行。未錄影的一回完成三包，橫向跨度為 6.18 mm。錄影的一回在模擬時間 18.375 秒時，左機位回報可能有人手，未能確認淨空而再次停留，沒有完成第一次放貨。影片長 28.4 秒。[觀看深度恢復、續行與再次停留](../../results/three_bag_imitation/multimodal-depth-recovery.mp4)

另外三回讓虛擬訪客伸手後撤回、只伸入指尖再撤回，或讓手持續留在工位。三回均維持停留。FCL 以量得的關節位置和訪客表面獨立重算，最近間距分別為 112.08、112.07、112.08 mm。兩個撤手回合仍有相機無法看清的空間，持續留手回合後續有觀測逾時。[五回模擬事件、規劃回覆與獨立間距](../../results/three_bag_imitation/multimodal-hand-challenge.json)

另用原架距的 `seam` 示教路線與 MoveIt，停用 ACT／多模態 RBF 的軌跡修正，在同一個場景只改 Isaac 的第二機位。依序從原量測位置、桌面上方與桌外側觀看同一隻伸入再撤走的虛擬手，胸口相機固定。三回都在物理步 1215 偵測到介入、1223 確認雙臂停穩，全程沒有手部接觸。撤手後，三種配置仍有疑似被手佔用的空間遭遮蔽，觀測器無法確認淨空，雙臂均保持原位。[三種配置逐回量測](../../results/three_bag_imitation/multimodal-camera-coverage.json) · [相機位置與重跑指令](MULTIMODAL.md#第二機位與撤手後的遮蔽)

### 在隔離環境重播 ACT

要在原架距重播 ACT，先啟動時序推論服務，再於第二個工作站終端設定同一個 `OPENARM_STUDY_CACHE`，以及下節的 `ISAAC_ROBOT_USD` 與 `DEMO_URDF`。`DEMO_DESCRIPTION` 指向含 `meshes/` 的 V10 描述套件，預設為專案下的 `.openarm-vendor/nuc-v10-description`。下列指令在新目錄記錄一組有觀測器及 MoveIt 的模擬。將 `act` 改為 `rbf` 可另跑對照。[時序服務啟動步驟](MULTIMODAL.md#isaac-推論服務) · [工作站模型路徑](#在工作站重跑)

```bash
export STUDY_EXCHANGE="$OPENARM_STUDY_CACHE/exchange"
export TRIAL_OUTPUT="$(mktemp -d "$HOME/openarm-stock-sim.XXXXXXXX")"
ACCEPT_EULA=Y research/three_bag_imitation/run_planned.sh \
    --motion-policy seam --chunk-policy act --geometry-dir /exchange --seeds 81223
```

## 以實機紀錄校正軟袋夾持

抓點沿用示教的下半部填充區。使用 15:14、15:46 兩次實機搬運中爪位指令固定的資料，各自估計指位和馬達軸扭矩的關係，兩輪等權合併後為每指 1 mm 對應 0.113 Nm。持物時依量到的扭矩下降和指位變化提早補夾，並從指位變化扣除已下達的收爪行程。補夾速度最高每指 0.8 mm/s，每指累計最多 4.5 mm，到 0.75 Nm 即暫停加壓。另取三輪未參與估計的紀錄回放，12:01 袋子留在桌上的量測會被擋在抬升前。16:45 有操作員目視確認持袋，16:50 僅有控制器量測。[夾爪校正值](../../hardware/retail_grasp/grip-response.json) · [紀錄回放](../../results/three_bag_imitation/grip-replay.json)

模擬比較使用七段可彎折軟袋，每回合隨機變動袋重、厚度、摩擦及供料姿勢。對照組與新版收到相同材料和干擾。在第一包搬運中分別施加最多 2.85 mm 的單指預壓衰減、0.55 秒的右臂驅動停頓，以及兩者同時發生。另測夾指卡在張開位置、搬運途中夾指被撐開。模擬控制器讀取雙側接觸與指位，實機以指位及軸扭矩推估持袋狀態。模擬使用的軟墊等效剛度與實機新墊之間仍有待現場量測。[情境與資料分割](grip-study.json)

**12 月 2 日的獨立驗證**使用 12 組正常或可恢復的場景，另有 4 組刻意空夾或掉袋。兩種控制策略都依原生控制器的每指 5 mm/s 上限張爪，在架面停穩 1 秒後循原生退手軌跡離開。完整驗收包含三包的支撐、朝向、整列橫向跨度最多 20 mm，以及手臂回位。[逐場景量測](../../results/three_bag_imitation/grip-study-results.json)

| 未參與調整的場景 | 原始參考軌跡 | 編碼器與夾持回授 |
| --- | ---: | ---: |
| 實際供入後雙指夾住下半部、抬起並在架面張爪 | 33/33 包 | 32/32 包 |
| 三包都在架面張爪 | 10/12 組 | 10/12 組 |
| 三包整列、穩定承重與回位全部通過 | 5/12 組 | 8/12 組 |
| 兩次空夾在抬升前停留，兩次掉袋在架面張爪前停留 | 0/4 組 | 4/4 組 |

新版有兩組在第一包放開後站姿偏離，程式停止下一包補料。另兩組做完三次取放，最終橫向跨度為 33.1 和 74.9 mm。12 組均未記錄到手臂碰觸固定物、自碰或碰到其他包裝。原始策略在空夾時也有抬升後的檢查，表內最後一列以指定階段已經停留為準。

**示範影片**使用開發場景 21，第一包同時遇到夾持預壓衰減與右臂停頓。全片 2 分 40 秒，三包分別抬高 114、119、118 mm，最後橫向跨度為 10.4 mm。畫面含全景、固定左側、胸口與結束時的貨架俯視。[播放三包示範](../../results/three_bag_imitation/soft-pouch-feedback.mp4)

先前兩批獨立測試也保留完整結果。第一批新版完整成功 7/12，原始參考為 8/12。第二批加入關節移動方向判斷，兩者分別為 5/12 和 7/12。兩批模擬在 1.4 秒張爪。額外八組配對開發場景顯示，同時採用原生張爪、停穩及退手時序後，完整成功由 3/8 提升至 5/8，全程沒有手臂碰到其他包裝。另一項將袋底再壓低 1.5 mm 的試驗使四組開發場景的完整成功從 4/4 降至 2/4，實機繼續使用已登錄的架面高度。[第一批結果](../../results/three_bag_imitation/grip-study-first.json) · [第二批結果](../../results/three_bag_imitation/grip-study-encoder.json) · [架面時序比較](../../results/three_bag_imitation/shelf-release-development.json)

若要重現上表的 12 月 2 日數值，使用提交 `123e8c96` 的七帶材料與評估腳本，並依下方「在工作站重跑」設定模型路徑。相同指令也可在 12 月 3 日的複合碰撞模型上建立新的配對比較。每組材料會分別執行原始參考與回授控制。單獨測軟墊受壓加上關節停頓，可在 `simulate.sh` 加上 `--condition combined`。[12 月 2 日的方法與輸入](https://github.com/Laiting20021202/social-safety-decision/tree/123e8c96ddfb12e998f44bd9ff1d46a7a9798b2b/research/three_bag_imitation)

```bash
ACCEPT_EULA=Y python3 research/three_bag_imitation/evaluate_transport.py \
    "$TRIAL_OUTPUT" --simulate --out "$TRIAL_OUTPUT/grip-study-results.json"
```

## 示範與材料

四段完整雙 RGB-D 示範各含三包，共 4,075 幀。前三段共九次搬運用來擬合 17 個高斯徑向基底函數（RBF），以動作進度估計搬運及返程的七軸角度與單指開度。最後一整段留出測試。用這四回原始示範與同一切分重跑後，產出的 NPZ 與已發布的權重逐位元相同。給定留出段的起終點後，搬運段夾爪中心的均方根誤差為 32.73 mm，直線內插為 95.20 mm。回程分別為 57.51 mm 與 101.63 mm。這項指標評估軌跡形狀，袋子站穩及人員介入另看逐包驗收。[模型卡與下載](../../results/three_bag_imitation/README.md) · [示教模型權重](../../results/three_bag_imitation/three-bag-bc.npz) · [訓練分割與誤差](../../results/three_bag_imitation/training.json)

袋身沿用實驗室更新版的 laminate 模型，長 168 mm、寬 118 mm、填充厚 12–16 mm。每包有七個動態剛體，以六個帶扭轉彈簧的關節相連，外層由一張連續印刷袋面覆蓋。每次補料依該包外形將長邊落在白桌上，讓袋身靠到側邊。供料後袋子全程由重力、手指摩擦、袋身關節與環境接觸帶動。未補入的袋子留在工作區外。每次補料都驗證上一包及夾爪已離開白桌。

12 月 3 日的材料建模將每一帶的碰撞面細分為多個凸包，表示較厚的填充中心、漸薄的兩肩與熱封薄膜。12 月 2 日表中的各組成績使用每帶一個凸包的碰撞面。兩版的七帶都由彈簧連接，材質參數源自實驗室的 `laminate_body.py`、`semirigid_pouch.py` 與 `fish_geometry.py`。袋膜厚度、夾爪軟墊尺寸與摩擦係數仍是模擬參數。[材料與彎折模型](thin_pouch/laminate_body.py)

## 在工作站重跑

下列指令使用專案既有的 Isaac Sim 4.5.0 Docker 映像及現場 V10 模型，執行所在的模擬容器關閉網路。每回合的量測報告和取樣軌跡會以 JSON 寫入指定目錄。加上影片選項時，第一回合也會輸出 MP4、USD 場景與分階段觀測。解壓交付的 ZIP 後，可在 Isaac Sim 直接開啟其中的 `ThreeBagOpenArm.usdc` 查看場景。要重現動作與袋面變形，可執行以下指令。

```bash
cd '/home/david/Desktop/laiting/碩論'
export ISAAC_ROBOT_USD="$(realpath outputs/isaac_retail/usd/*/openarm_v10_bimanual.usd)"
export DEMO_URDF="$HOME/openarm-demos/20261201-201708-tubt5d21/robot.urdf"
export TRIAL_OUTPUT="$(mktemp -d "$HOME/openarm-sim-three-bag.XXXXXXXX")"
ACCEPT_EULA=Y research/three_bag_imitation/simulate.sh --seeds 21 --video
```

指令使用既有 NVIDIA 授權環境。若要評估完整測試集，沿用上述路徑，執行下列指令。程式逐包檢查夾起、供料順序、袋面朝向、前後間距、橫向偏移、承重和最後一秒的位置變化，並記錄手臂在途中有無碰到貨架或其他袋子。

```bash
task=research/three_bag_imitation
trained=results/three_bag_imitation
mapfile -t seeds < <(python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["qualification_seeds"],sep="\n")' "$task/qualification.json")
ACCEPT_EULA=Y "$task/simulate.sh" --seeds "${seeds[@]}"
python3 "$task/qualify.py" --model "$trained/three-bag-bc.npz" \
    --out "$TRIAL_OUTPUT/qualification.json" "$TRIAL_OUTPUT"
```

下半部抓點的放置補償使用 13 組開發場景的 39 次有效搬運樣本。以完整場景為單位留一驗證，在既有樣本上估計的橫移均方根為 6.20 mm，加入七項觀測的嶺迴歸為 6.95 mm，因此保留零額外補償。另用自由軟袋的實際試放比較落架位置。依背板、第一包及第二包三種後方支撐，設定鬆爪前的橫向偏移分別為 +9、+2 與 0 mm，另將放置與推袋兩段一起沿 Y 分別修正 −10、−7、−6 mm，以開發場景的鬆爪橫移為依據。三包最後仍以同一列為目標。鬆爪後沿夾爪進入的方向退回，再用張開的指面輕推袋底。[放置補償資料](../../results/three_bag_imitation/release-calibration.json)

重新訓練使用 `hardware/hand_guided/teach` 已完成的整段示範。最後一個參數位置的示範會保留做測試。指定獨立輸出目錄以保留已驗證的模型。

```bash
task=research/three_bag_imitation
demos="$HOME/openarm-demos"
refit="$(mktemp -d "$HOME/openarm-three-bag-fit.XXXXXXXX")"
episodes=("$demos/20261201-201708-tubt5d21" "$demos/20261201-201901-peut63q7"
          "$demos/20261201-202017-ee3eum6f" "$demos/20261201-202203-jg58smbc")
OPENBLAS_NUM_THREADS=1 python3 "$task/train.py" "${episodes[@]}" \
    --survey hardware/hand_guided/chest-survey.json --out "$refit"
python3 "$task/fit_vision.py" "${episodes[@]}" \
    --fixture "$refit/fixture.json" --out "$refit/source-vision.json"
python3 "$task/release_calibration.py" --samples results/three_bag_imitation/release-samples.json \
    --out "$refit/release-calibration.json"
```

## 相機與實機邊界

兩台 D415 的唯讀量測顯示，貨架上的袋面相對背板偏轉約 4.1°，同時向後倚約 26.6°。模擬分別量測正面朝向和後傾。模擬中的手臂採重力補償近似，袋身則全程受重力作用。黑色泡棉在模擬中用作進料靠邊。為保留有足夠腕部活動空間的側夾角度，下半部版本將進料點較上一版模擬沿底座正 Y 移 87 mm。第一包錄影的袋中心為 (0.055, −0.216, 0.100) m。這次現場影像呈現已上架的袋子，白桌進料點仍需以第一包實物核對。[現場幾何量測](../../results/three_bag_imitation/measured-display.json)

模擬可從袋面與支撐面的三維幾何決定放置位置。實機候選用胸口 D415 的對齊深度在底座座標中量測紅色封口、背板及可見的手部範圍，固定左側也偵測手部佔用。原胸口估計來自同一標靶，仍需以獨立的底座已知點驗證。單用左側影像找紅色封口時，留出示範三次的抓點誤差達 16.6、78.7、42.8 mm。[胸口外參估計](../../hardware/hand_guided/chest-survey.json) · [左側影像留出測試](../../results/three_bag_imitation/source-vision.json)

`shadow.py` 可離線讀入實測姿態並匯出關節參考檔案。基座座標系為 `openarm_body_link0`，位置單位為公尺，七個右臂關節使用弧度，夾爪數值為單指開口公尺。輸入包含 `packet`、`frame`、`right_q_rad`、`feed_center_m`、`feed_rotation` 與當次量測的 `fixture`。第二及第三包另帶入已上架各包的 `previous_centers_m`。初始只有進料姿態也可以預覽至懸停。後續各階段需要當下袋緣、印刷面方向與支撐平面，缺資料時會在輸出中標示下一個所需觀測。這個入口只寫本機檔案。[離線推論](shadow.py)

## 原生控制器使用的參考軌跡

工作站 `openarm-cod-test run --route taught` 使用由 Isaac 開發場景 21 預先匯出的 `taught-route.json`。`openarm-dev` 用編碼器、右爪指位與軸扭矩追蹤路線，操作者按登錄位置逐包補料。匯出檔記錄抓點偏移與工位，並以雜湊核對示教權重、URDF 及場景來源。[原生三包路線](../../hardware/retail_grasp/taught-route.json) · [參考軌跡匯出](export_native.py)

## 實機基準與自適應候選

12 月 3 日 13:10 的實機 `taught` 回合有三次 `release_at_shelf`、三次 `gripper_open_verified` 及最終 `returned_to_rest=true`。現場錄影中，第一包於 02:35 張爪後傾斜，02:49 由人扶正。第二包在 08:09 放開後向前傾，靠到第一包。第三包靠架時，背板在 12:47 傾倒，12:54–13:18 有人將背板扶回。16:15 雙臂垂下，袋子仍互相倚靠。實機紀錄應列為完成三次張爪與回位、有人介入。獨立上架驗收須逐包核對鬆爪後的站姿、背板和手臂退出後的穩定性。

### Isaac 軟袋與轉腕

模擬的 `--motion-policy measured` 候選在抬離白桌後讀取袋面相對夾爪的朝向，於空中規劃一次腕部轉向，再靠近架面。使用上節同一組模型與工位，可執行 `ACCEPT_EULA=Y research/three_bag_imitation/simulate.sh --motion-policy measured --seeds 21`，並以相同材料及種子的 `--motion-policy recorded` 作對照。模擬中這筆袋面姿態來自物理場景，實機可取得的量測另由相機及編碼器提供。[模擬路線](rollout.py)

`centered` 只在 Isaac 將名義抓點改為袋底以上 64 mm、距近側邊 53 mm，實機 `taught` 與 `adaptive` 均沿用袋底以上 58 mm、距側邊 41 mm。在 `centered` 的開發場景 21，三包各抬升 114–116 mm 並在貨架張爪。退手後三包橫向跨度為 53.6 mm，超過整列 20 mm 的驗收值。後續 `seam` 候選保留此模擬抓點，增加架上的張爪寬度，放開後沿袋面切線退指。五個開發場景中有兩組通過完整三包驗收。

每一列的對照與候選都使用相同材質、種子與三包驗收。放手側移回歸沿用沿袋面退指的四組場景，空爪回程試驗另外預留四組。[逐場景比較與控制器重播](../../results/three_bag_imitation/field-adaptation.json)

| 比較方法 | 對照完整三包 | 候選完整三包 |
|---|---:|---:|
| 空中依袋姿轉腕 `measured` | 原路線 2/6 | 0/6 |
| 向厚區中央移動抓點 `centered` | 原路線 2/4 | 0/4 |
| 放寬張爪並沿袋面退指 `seam` | 原路線 2/4 | 1/4 |
| 由開發集重擬有界的放手側移量 | `seam` 1/4 | 1/4 |
| 空爪回程加 14 mm 機身淨距 | `seam` 0/4 | 0/4 |

`centered` 使配對場景第一包從閉爪到抬起時的袋身相對夾爪旋轉中位數由 12.94° 降至 3.97°。`seam` 的 12 包全部滿足單包條件，原路線為 8/12 包。三個 `seam` 回合的空爪回程右指擦到機身，這三組中場景 73939 還有整列橫向跨度 23.8 mm，超過 20 mm。候選尚未通過跨場景驗收。

新的放手側移回歸只用開發場景的 11 次放置樣本擬合。按場景留一檢核時，橫向均方根誤差由 12.04 mm 降至 9.64 mm。獨立四組三包的整體通過數仍是 1/4，17 個徑向基底的示教權重和實機路線維持原版本。[放手側移模型](../../results/three_bag_imitation/field-release-ridge.json) · [開發放置樣本](../../results/three_bag_imitation/field-release-samples.json)

以原先暴露擦碰的四個場景重播，回程預留 14 mm 淨距後，右指與機身的接觸由三組降至零，完整上架由 1/4 變成 2/4，通過單包條件的數量卻由 12/12 降至 7/12。另用未參與這次修正的場景 75133、75253、75377、75511 比較，修正前後都沒有機身或設施接觸，完整上架均為 0/4。單包通過數從 0/12 變為 2/12，多場仍有前包傾倒。加淨距的版本在開發場景 23 也未通過，公開的正例影片及候選匯出維持原 `seam`。實機繼續使用原示教抓點與回程。

開發場景 23 的 `seam` 影片全長 2 分 47 秒。三包分別抬高 114.5、113.7、114.4 mm，完成上架後，袋面相對背板的最大水平偏角為 1.29°，整列橫向跨度為 0.81 mm，回位最大關節誤差為 0.000023 rad。此場景通過完整驗收，匯出路線供研究重播。以工作站上節設定的模型與工位，可執行 `ACCEPT_EULA=Y research/three_bag_imitation/simulate.sh --motion-policy seam --seeds 23 --video`。[觀看場景 23 完整示範](../../results/three_bag_imitation/field-pouch-demo.mp4) · [研究候選路線](../../results/three_bag_imitation/seam-candidate-route.json) · [開發與獨立配對場景](field-study.json)

新版場景可在 Isaac Sim 4.5 解壓後開啟 `ThreeBagOpenArm.usdc`。封包包含 185 個網格、三袋共 21 個動態帶體、18 個彎折關節與四個相機。獨立重開時所有資源均可解析。場景 23 的逐包結果、袋緣、袋面姿態及後方支撐平面觀測與研究路線一併保存。[新版 USD 場景](../../results/three_bag_imitation/ThreeBagOpenArm-field.zip) · [逐包驗收](../../results/three_bag_imitation/field-demo/seed-23.json) · [三包模擬觀測](../../results/three_bag_imitation/field-demo/seed-23-observations.json.gz)

使用上節的 `DEMO_URDF` 與 `TRIAL_OUTPUT` 重建同一份研究路線。

```bash
trained=results/three_bag_imitation
python3 research/three_bag_imitation/export_native.py \
    --observations "$trained/field-demo/seed-23-observations.json.gz" \
    --report "$trained/field-demo/seed-23.json" --model "$trained/three-bag-bc.npz" \
    --release "$trained/release-calibration.json" --fixture "$trained/fixture.json" \
    --urdf "$DEMO_URDF" --out "$TRIAL_OUTPUT/seam-candidate-route.json"
```

### 實機候選與控制器重播

實機 `adaptive` 候選沿用同一份預匯出路線。抓取時由胸口量到的封口點和編碼器算出的指尖中心估計握點高度，再把縱向握點誤差換算成架面座標的三軸位移，連續修正下放、張爪與退出位置。離桌抬升並靜止後，胸口 D415 再量三筆紅封口位置，和閉爪時同一特徵比較，估計相對指尖的偏轉與徑向滑移。紅封口暫時被遮住時，雙臂靜止、右爪保持夾持，等新畫面重新取得一致位置後再繼續。量到偏轉超過 5° 或徑向差超過 4 mm 時會降低持袋巡航速度。若偏轉超過 18° 或徑向差超過 14 mm，則停留並保持夾持。在 `seam` 四組配對場景中，用 PhysX 的包裝及指尖姿態構成的虛擬封口訊號判定 12/12 次抬升正常。同一批原路線的 11 次可量測抬升中，5 次觸發較慢的搬運，兩策略均無位移超界。真實紅封口的可見度、遮蔽及深度誤差仍需兩機位現場驗證。

搬運中偵測到手、觀測過期或背板位置異常時先停留。確認撤手及雙臂靜止後，持袋搬運可繞開胸口相機量到的三維手部區域。若僅左側看見手而無法將其定位到底座，手臂繼續停留。FCL 逐段檢查手部區域、手臂自身與另一臂、持袋、已上架包裝及工位。候選僅調整部分巡航速度，接觸、張爪、角度及加減速仍受控制器限制。這條候選尚待實機驗證。[觀測與待機驗證](../../hardware/retail_grasp/README.md#自適應候選的待機驗證)

在工作站隔離的 `mock_components/GenericSystem` 和原生關節軌跡控制器中，`adaptive` 完成三次模擬有包裝夾持、三次架面張爪與回位。退手後，只有整段指尖都高出架面至少 12 cm、位於背板前方至少 10 cm，才提高空中轉腕速度。三次原路線轉腕均符合，合計由 109.45 秒降至 71.34 秒（縮短 34.8%）。全程運動曲線由 727.67 秒降為 655.02 秒（縮短 9.98%），夾合、落架和張爪的速度仍依原限制。這些曲線時間未包含停穩、觀測及人工補料。

三包各以 −8、0、+8 mm 的握點高度偏移重播，共 9/9 組取得落架解，最大指尖中心誤差 0.464 mm、最大角度誤差 1.52°。另將合成人手放在原搬運路線上，FCL 判定直行會碰到手，確認撤手後找到一條九路點繞道。繞道接回示教路線的位置受阻，或影格過期時，控制器保持停留。原生控制器相關的 105 項離線回歸與 14 項研究回歸均通過，包含模擬紅封口消失四秒、重新看清後從靜止狀態續行的案例。
