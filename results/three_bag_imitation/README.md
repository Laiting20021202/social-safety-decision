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
