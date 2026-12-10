# 手動驅動接入與 Temporal MASt3R

2026-12-09，基準提交 `0a9fc2545c4282e55fceade23c0327839ee81306`。`shelf-auto` 已增加沿用 NUC `openarm-dev` 原生控制器的接線；本批實測為唯讀胸鏡推論及隔離測試，未接管實機控制器、移臂或取放。[行為與資料流](../../../hardware/retail_grasp/active/README.md#手動控制器與-thor-感知) · [機器可讀結果](validation.json)

## 實測

工作站原先無有效 ntpd 同步來源，曾比 NUC／Thor 快約 7.2 秒。改用 `systemd-timesyncd` 後，`NTP=yes`、`NTPSynchronized=yes`。各主機在同一條已建立 SSH 通道量測五次，相對 NUC 偏移 7.8–8.8 ms、Thor 11.15–11.20 ms。修復後取得下列真實即時胸鏡結果：

| 後端 | 幀數 | 模型推論 P50／P95 | 曝光至結果 P50／P95 | 450 ms 內 |
|---|---:|---:|---:|---:|
| Thor thin-chest | 312 | 277.2／287.1 ms | 446.4／513.7 ms | 162／312 |
| 本機 GPU | 151 | 236.6／248.5 ms | 396.1／457.1 ms | 本次未彙總 |

Thor 能正常運算；依當次曝光時效，工作站的 `~/.config/openarm/temporal-backend` 設為 `local`。本機啟動檢查確認當時沒有需關閉的 Isaac Kit 程序。兩個後端均無即時關節配對，`motion_authority=false`；本機 P95 仍超過 450 ms，較晚資料依原條件停止續送。這些數值不能當作實機制動或整輪上架驗收。

`MetricLane.wait` 保留由新鮮關節與相機獨立證明的停穩，短暫地圖過期仍停送；來源曝光間距超過 450 ms 或倒退時重置。恢復仍需當下新鮮場景、至少兩個曝光、0.30 秒停穩及重新驗路。458 項隔離 Humble 測試通過，兩項既有警告；測試涵蓋接管分支、被動回授、保持既有驅動、後端選擇、同輪外參及短空窗／1.8 秒斷流。模型、權重與 450 ms 控制期限未變。

模型 runtime、backbone 與 head 的固定 SHA-256 均列於 [validation.json](validation.json)。原始輸出、時鐘量測和測試紀錄保存在本機忽略目錄 `~/.local/state/openarm-manual-thor-20261209/`，此處只收精選摘要。

## 重跑

在專案根目錄執行。`CAPTURE` 請填使用者新一輪產生的 `active-data`，其中含 `data.npz`、`native.urdf`；若有 `request.json`，會核對同一 capture 並使用其修正外參。下列指令只接即時影像／關節回授和推論，不送實機控制命令。

```bash
CAPTURE='/本次紀錄目錄/active-data'
OPENARM_TEMPORAL_BACKEND=thor python3 hardware/retail_grasp/single/verify_inference.py "$CAPTURE" --seconds 30
OPENARM_TEMPORAL_BACKEND=local python3 hardware/retail_grasp/single/verify_inference.py "$CAPTURE" --seconds 30
```

輸出每個結果的後端、原始曝光時戳、模型時間、資料年齡、capture SHA 和關節配對狀態。當前唯讀暖機服務 `openarm-shelf-temporal-preview` 使用本機；正式 `shelf-auto` 會先停止暖機，再啟動本輪綁定的 worker。明確的 `OPENARM_TEMPORAL_BACKEND` 優先於個人設定；兩者都未設時為 `auto`、優先 Thor。

隔離測試使用既有 `laiting-openarm-test:humble`，不掛入 CAN 或主機網路：

```bash
docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/repo:ro" -w /repo/hardware/retail_grasp \
  --entrypoint bash laiting-openarm-test:humble -ec '
    source /root/openarm/environment.sh 189 >/dev/null
    export PYTHONPATH="$PWD/single:$PWD:/repo/.agents/skills/openarm-can-diagnostics/scripts:${PYTHONPATH:-}"
    python3 -m pytest -q -p no:cacheprovider --ignore=sim3d
  '
```

手動控制器實際接管、運動、取放及停止距離仍待操作者現場驗收。
