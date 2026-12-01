# OpenArm 逐包上架示範

右臂在白桌的同一處側夾一包鱈魚香絲。進料時袋子的長邊著桌，袋面靠著黑色泡棉側邊。右臂把袋子轉正，讓短底邊落在貨架上，鬆爪後用張開的手指輕推袋底。放穩一包、手臂離開補料區後，下一包才會出現在白桌上。三包都以同一條中心線為目標，印刷面朝前，從背板往外排。最後右臂回到示範起點。

影片取自開發場景 21，全長 1 分 37 秒。右爪在 00:04、00:34、01:04 分別夾住三包。01:29 開始回位，01:34 切到貨架正上方，可以直接比較三條紅色封口與背板的方向。[完整模擬影片](../../results/three_bag_imitation/three-bag-demo.mp4) · [完成後俯視圖](../../results/three_bag_imitation/shelf-finish.jpg)

另外 12 組未參與訓練的 Isaac 場景都完成三包上架與右臂回位，共 36 包。鬆爪後，袋面相對背板的水平偏角最大為 1.70°。同一列三包中心的最大左右差為 19.55 mm。每包在最後一秒都持續由架面和後方支撐承重。測試時由模擬器提供袋身與支撐面的三維量測。[逐包驗證紀錄](../../results/three_bag_imitation/qualification.json) · [Isaac 場景](../../results/three_bag_imitation/ThreeBagOpenArm.zip) · [示教權重](../../results/three_bag_imitation/three-bag-bc.npz)

## 示範與材料

四段完整雙 RGB-D 示範各含三包，共 4,075 幀。依關節量測的夾合、搬運方向與時間辨識每段的三次取放。前三段共九次搬運用來學習由 17 個基底函數表示的關節軌跡，最後一整段用來測試。對齊測試時給定的起終點後，搬運段的夾爪中心誤差為 32.73 mm，直線內插為 95.20 mm。回程分別為 57.51 mm 與 101.63 mm。這是軌跡形狀的誤差。上架成功另由接觸模擬檢查。[訓練分割與誤差](../../results/three_bag_imitation/training.json)

袋身沿用實驗室更新版的 laminate 模型，長 168 mm、寬 118 mm、填充厚 12–16 mm。每包有七個獨立動態碰撞體、六個扭轉彈簧與一張連續印刷袋面。每次補料依該包外形將長邊落在白桌上，讓袋身靠到側邊。供料後袋子全程由重力、手指摩擦、袋身關節與環境接觸帶動。未補入的袋子留在工作區外。每次補料都驗證上一包及夾爪已離開白桌。

材料原始檔來自同工作站的「碩論測試」專案，包含 `research/shelf_restock/laminate_body.py`、`semirigid_pouch.py` 及該專案的 `fish_geometry.py`。這裡的 `thin_pouch/fish_display.py` 把印刷拓樸連到場景材質。填充剛度、彈簧、袋面摩擦與碰撞外形沿用材料原檔。夾爪接觸墊尺寸及摩擦係數仍屬模擬參數。[材料與彎折模型](thin_pouch/laminate_body.py)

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

逐包的放置補償另用 37 次模擬搬運結果訓練。它根據懸停時量到的袋面、夾爪和支撐面估計袋子鬆爪後的橫移量。每次保留整個場景做預測，橫向偏差的均方根由 7.79 mm 降為 3.90 mm。[上架補償](../../results/three_bag_imitation/release-calibration.json)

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

兩台 D415 的唯讀量測顯示，貨架上的袋面相對背板偏轉約 4.1°，同時向後倚約 26.6°。模擬分別量測正面朝向和後傾。模擬中的手臂採重力補償近似，袋身則全程受重力作用。黑色泡棉在模擬中用作進料靠邊，其位置是依使用者描述與示範抓點重建。這次現場影像呈現已上架的袋子，白桌進料點仍需以第一包實物核對。[現場幾何量測](../../results/three_bag_imitation/measured-display.json)

模擬中的控制程式會讀取袋面的三維外形與支撐面，再決定下降、鬆爪與整列的動作。實機需要兩台相機在同一基座座標中提供對應量測。只用固定左側相機找紅色封口時，保留示範三次的抓點誤差為 16.6、78.7、42.8 mm，還無法據此執行自動抓取。實機馬達驗證仍待完成。[真實影像測試](../../results/three_bag_imitation/source-vision.json)

`shadow.py` 可離線讀入實測姿態並匯出關節參考檔案。基座座標系為 `openarm_body_link0`，位置單位為公尺，七個右臂關節使用弧度，夾爪數值為單指開口公尺。輸入包含 `packet`、`frame`、`right_q_rad`、`feed_center_m`、`feed_rotation` 與當次量測的 `fixture`。第二及第三包另帶入已上架各包的 `previous_centers_m`。初始只有進料姿態也可以預覽至懸停。後續各階段需要當下袋緣、印刷面方向與支撐平面，缺資料時會在輸出中標示下一個所需觀測。這個入口只寫本機檔案。[離線推論](shadow.py)
