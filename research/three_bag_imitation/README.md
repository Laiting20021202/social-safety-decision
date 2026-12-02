# OpenArm 逐包上架示範

右臂在白桌的同一處側夾一包鱈魚香絲。進料時袋子的長邊著桌，袋面靠著黑色泡棉側邊。右臂把袋子轉正，讓短底邊落在貨架上，鬆爪後用張開的手指輕推袋底。放穩一包、手臂離開補料區後，下一包才會出現在白桌上。三包都以同一條中心線為目標，印刷面朝前，從背板往外排。最後右臂回到示範起點。

右指尖的目標在 168 mm 長袋直立後距底封口 58 mm、距最近長側邊 41 mm。進料時沿袋面取這個位置，袋子橫放也會夾到同一塊填充區。抬升期間以兩個手指各自的接觸位置與接觸衝量核對實際夾點。

開發場景 21 的錄影全長 1 分 45 秒。右爪約在 00:04、00:35、01:06 閉合，01:36 開始回到示範起點，01:41 切到貨架正上方。三包的雙指平均接觸位置距直立袋底 63.2–71.8 mm，距最近側邊 30.2–47.2 mm。袋身各抬高 115–118 mm。上架後三包中心的橫向跨度為 6.5 mm，袋面相對背板的最大水平偏角為 2.94°。[完整模擬影片](../../results/three_bag_imitation/three-bag-demo.mp4) · [完成後俯視圖](../../results/three_bag_imitation/shelf-finish.jpg)

固定抓法與控制參數後，另測 12 組未參與調整的 Isaac 場景，預計 36 包。33 包實際進料，33 包全部量到雙指在下半填充區接觸並抬離白桌，接觸高度為距直立袋底 60.5–72.9 mm、最近側邊距離 26.5–50.6 mm。10 組執行完三次取放與回位，6 組通過完整三包驗收，含最後一秒的持續承重、袋面角度、單包橫移與全列 20 mm 跨度限制。兩組因前一包未站穩而提前結束。其餘四組完成動作後仍有橫移超標或支撐不穩。12 組均未記錄到手臂撞擊固定物、自碰或碰到其他袋子。這次的下半部深夾與上架後排齊分別記錄。實機使用固定工位參考，模擬則在放置時可讀取三維袋形與支撐面。[逐回合驗證](../../results/three_bag_imitation/qualification.json) · [Isaac 場景](../../results/three_bag_imitation/ThreeBagOpenArm.zip) · [示教權重](../../results/three_bag_imitation/three-bag-bc.npz)

## 以實機紀錄校正軟袋夾持

抓點沿用示教的下半部填充區。使用 15:14、15:46 兩次實機搬運中爪位指令固定的資料，各自估計指位和馬達軸扭矩的關係，兩輪等權合併後為每指 1 mm 對應 0.113 Nm。持物時依量到的扭矩下降和指位變化提早補夾，並從指位變化扣除已下達的收爪行程。補夾速度最高每指 0.8 mm/s，每指累計最多 4.5 mm，到 0.75 Nm 即暫停加壓。另取三輪未參與估計的紀錄回放，12:01 袋子留在桌上的量測會被擋在抬升前。16:45 有操作員目視確認持袋，16:50 僅有控制器量測。[夾爪校正值](../../hardware/retail_grasp/grip-response.json) · [紀錄回放](../../results/three_bag_imitation/grip-replay.json)

模擬比較使用七段可彎折軟袋，每回合隨機變動袋重、厚度、摩擦及供料姿勢。對照組與新版收到相同材料和干擾。在第一包搬運中分別施加最多 2.85 mm 的單指預壓衰減、0.55 秒的右臂驅動停頓，以及兩者同時發生。另測夾指卡在張開位置、搬運途中夾指被撐開。模擬控制器讀取雙側接觸與指位，實機以指位及軸扭矩推估持袋狀態。模擬使用的軟墊等效剛度與實機新墊之間仍有待現場量測。[情境與資料分割](grip-study.json)

**最新獨立驗證**使用 12 組正常或可恢復的場景，另有 4 組刻意空夾或掉袋。兩種控制策略都依原生控制器的每指 5 mm/s 上限張爪，在架面停穩 1 秒後循原生退手軌跡離開。完整驗收包含三包的支撐、朝向、整列橫向跨度最多 20 mm，以及手臂回位。[逐場景量測](../../results/three_bag_imitation/grip-study-results.json)

| 未參與調整的場景 | 原始參考軌跡 | 編碼器與夾持回授 |
| --- | ---: | ---: |
| 實際供入後雙指夾住下半部、抬起並在架面張爪 | 33/33 包 | 32/32 包 |
| 三包都在架面張爪 | 10/12 組 | 10/12 組 |
| 三包整列、穩定承重與回位全部通過 | 5/12 組 | 8/12 組 |
| 兩次空夾在抬升前停留，兩次掉袋在架面張爪前停留 | 0/4 組 | 4/4 組 |

新版有兩組在第一包放開後站姿偏離，程式停止下一包補料。另兩組做完三次取放，最終橫向跨度為 33.1 和 74.9 mm。12 組均未記錄到手臂碰觸固定物、自碰或碰到其他包裝。原始策略在空夾時也有抬升後的檢查，表內最後一列以指定階段已經停留為準。

**示範影片**使用開發場景 21，第一包同時遇到夾持預壓衰減與右臂停頓。全片 2 分 40 秒，三包分別抬高 114、119、118 mm，最後橫向跨度為 10.4 mm。畫面含全景、固定左側、胸口與結束時的貨架俯視。[播放三包示範](../../results/three_bag_imitation/soft-pouch-feedback.mp4)

先前兩批獨立測試也保留完整結果。第一批新版完整成功 7/12，原始參考為 8/12。第二批加入關節移動方向判斷，兩者分別為 5/12 和 7/12。兩批模擬在 1.4 秒張爪。額外八組配對開發場景顯示，同時採用原生張爪、停穩及退手時序後，完整成功由 3/8 提升至 5/8，全程沒有手臂碰到其他包裝。另一項將袋底再壓低 1.5 mm 的試驗使四組開發場景的完整成功從 4/4 降至 2/4，實機繼續使用已登錄的架面高度。[第一批結果](../../results/three_bag_imitation/grip-study-first.json) · [第二批結果](../../results/three_bag_imitation/grip-study-encoder.json) · [架面時序比較](../../results/three_bag_imitation/shelf-release-development.json)

使用下方「在工作站重跑」的模型路徑，可在無網路的 Isaac 容器重跑相同的所有比較。每組材料會分別執行原始參考與回授控制。單獨重現軟墊受壓加上關節停頓，可在 `simulate.sh` 加上 `--condition combined`。

```bash
ACCEPT_EULA=Y python3 research/three_bag_imitation/evaluate_transport.py \
    "$TRIAL_OUTPUT" --simulate --out "$TRIAL_OUTPUT/grip-study-results.json"
```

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

模擬中的控制程式會讀取袋面的三維外形與支撐面，再決定下降、鬆爪與整列的動作。實機需要兩台相機在同一基座座標中提供對應量測。只用固定左側相機找紅色封口時，保留示範三次的抓點誤差為 16.6、78.7、42.8 mm，還無法據此執行自動抓取。實機馬達驗證仍待完成。[真實影像測試](../../results/three_bag_imitation/source-vision.json)

`shadow.py` 可離線讀入實測姿態並匯出關節參考檔案。基座座標系為 `openarm_body_link0`，位置單位為公尺，七個右臂關節使用弧度，夾爪數值為單指開口公尺。輸入包含 `packet`、`frame`、`right_q_rad`、`feed_center_m`、`feed_rotation` 與當次量測的 `fixture`。第二及第三包另帶入已上架各包的 `previous_centers_m`。初始只有進料姿態也可以預覽至懸停。後續各階段需要當下袋緣、印刷面方向與支撐平面，缺資料時會在輸出中標示下一個所需觀測。這個入口只寫本機檔案。[離線推論](shadow.py)

## 原生控制器使用的參考軌跡

工作站 `openarm-cod-test run --route taught` 使用已驗證錄影的三段右臂取放參考，並根據 `openarm-dev` 的即時編碼器控制。匯出時會核對模型、URDF、場景登錄、抓點與驗收條件，僅接受三包都完成的錄影。實物必須在登錄的白桌進料位置。實機靠指位、馬達扭矩、實測工具姿態判斷能否抬升與鬆爪；每次補料由操作員確認。[本機測試指令與逐包操作](../../hardware/retail_grasp/NOTES.md#白桌逐包補料與下半部深夾) · [參考軌跡匯出](export_native.py)
