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
