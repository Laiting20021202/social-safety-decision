# OpenArm 三包貨架取放模型

[示教權重](three-bag-bc.npz)以行為複製學得搬運與回手兩條關節軌跡。每條曲線使用 17 個高斯徑向基底，輸出右臂七個關節和一個手指位置。訓練使用三段完整示範中的九包，保留第四段的三包作測試。此版本使用監督式回歸，無強化學習更新。給定保留示範的兩個端點時，搬運與回手的指尖軌跡 RMSE 分別是 32.73 和 57.51 mm。此指標衡量軌跡形狀。逐段指標和資料切分可在[訓練報告](training.json)核對。

[推論程式](../../research/three_bag_imitation/policy.py)讀取權重，再以起點、終點及逆運動學調整參考。可在專案根目錄離線查看兩條曲線各五個相位的輸出。

```bash
PYTHONPATH=research/three_bag_imitation python3 - <<'PY'
import numpy as np
from policy import Policy

model = Policy('results/three_bag_imitation/three-bag-bc.npz')
for phase in ('carry', 'return'):
    print(phase, model.learned(phase, np.linspace(0, 1, 5)).round(4))
PY
```

NUC 上的三包示教控制器讀取[原生關節參考](../../hardware/retail_grasp/taught-route.json)，由 ROS 2 的 Joint Trajectory Controller 追蹤。訓練程式、場景登錄與原始示範的回合識別碼可供重現。[訓練入口](../../research/three_bag_imitation/train.py) · [場景參數](fixture.json)

12 月 3 日的[可編輯 Isaac Sim 4.5 場景](ThreeBagOpenArm-field.zip)以七個可動區段建模，中間填充區有厚度，四周留有薄封邊。解壓縮後開啟其中的 USD。種子 23 的三包各抬起 113.7 至 114.5 mm，三包放手後均有架面與後方支撐，列向跨度 0.81 mm。影片保留三次逐包補料、放開與回位。這是一個通過的開發場景，跨場景評估見[控制器候選研究 PR](https://github.com/Laiting20021202/social-safety-decision/pull/10)。[完整模擬影片](field-pouch-demo.mp4) · [該場景的控制參考](seam-candidate-route.json)

## 多模態 ACT 與 RBF 研究權重

兩個候選用相同的三回示教訓練，根據雙機位 RGB、胸口 temporal MASt3R 幾何和驅動回授，預測接下來 0.1–0.8 秒的七軸角度與指位。第四回完整留出，0.8 秒指尖誤差為 ACT 59.14 mm、RBF 74.79 mm。推論時遮住幾何，兩者分別降至 56.46、59.88 mm。[ACT 權重](multimodal-act.npz) · [多模態 RBF 權重](multimodal-rbf.npz) · [資料切分與消融](multimodal-training.json) · [模型輸入與重跑步驟](../../research/three_bag_imitation/MULTIMODAL.md)

在貨架移近 35 mm 的四組無人力學模擬中，ACT 通過 2/4 輪、RBF 通過 1/4 輪，各以完整三包和回位驗收。啟用雙機位人手觀測時，同四組場景的兩模型都因無法確認工位淨空而提前停留。這兩份權重供模擬研究，實機仍使用上方的原生參考。[ACT 三包模擬影片](multimodal-act-stock.mp4) · [深度恢復後再度停留的影片](multimodal-depth-recovery.mp4) · [模擬比較與人手漏檢](../../research/three_bag_imitation/README.md#多模態搬運與空手回程)

### 夾住後的視覺伺服

同一組權重另用於人工逐包補料的 Isaac 試驗。閉爪後，胸口與固定左側的 RGB-D、胸口 temporal MASt3R 袋子點雲和編碼器共同估計袋身相對夾爪的姿態，供控制器在架前重算手腕與落架位置。這項候選僅供工作站模擬。[資料流與重跑方法](../../research/three_bag_imitation/MULTIMODAL.md#夾住後的視覺伺服)

右爪輕擦前包、後一包靠著前包都可以，前包要繼續由架面支撐。33 秒原速片段擷取自場景 83911 的一次 ACT 回合，第三包張爪及退爪時碰到第二包。第二包最大傾角為 27.61°，最後仍由架面承重。同場景另一次回合，袋與袋相靠，三包放置和回位都完成，最終橫向跨度 27.05 mm，整齊度未過。提前停留的回合則記為排面未驗收。[觀看擦碰後仍站穩的片段](shelf-brush.mp4) · [上架驗收條件](../../research/three_bag_imitation/shelf_stability.py)

完整影片是用工作站的 `run_visual.sh` 在場景 83911 重跑 ACT 的無人力學對照。這一回關閉人手觀測器，保留袋身估姿與避障。前兩包保持站立，三包都放妥並通過整列驗收，手臂回到起點。最終三包水平偏航角為 −0.10°、−0.51°、−2.11°，橫向跨度 17.60 mm。影片為原速 190.60 秒。[ACT 持袋視覺伺服影片](visual-servo.mp4)

最後用相同的兩組材料條件比較 ACT 和 RBF。場景 99317 的 RBF 通過三包與整列驗收，ACT 放妥兩包，第三包因視野不足停在放手前。場景 99623 的兩個模型都在首包抬起時遇到腕部與持袋模型干涉，由 MoveIt 保持。這兩組無人模擬中 RBF 通過 1/2，ACT 通過 0/2。研究紀錄也保留開啟人手觀測器的回合。[逐回驗收與錯位測試](visual-servo-study.json)
