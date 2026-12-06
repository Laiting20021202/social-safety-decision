# 碩論參考資料

查核及下載日：2026-12-06（Asia/Taipei）。這次保存 **10 份原文 PDF**，並為 VoxWAM、InfraBot 保存作者專案/程式文件快照。PDF 與快照放在本機忽略子目錄；Git 保存本索引、[完整來源/版本/頁數/SHA-256](manifest.json) 與 [BibTeX](references.bib)。乾淨 checkout 須依下方方式下載，不能假設忽略的 PDF 已存在。

研究接續見 [RGB-only 上架計畫](../research/rgb_only_restock/README.md)。本文獻角色只是選用建議，不代表模型已在 OpenArm 或 4060 Ti 上驗證。

## 原文與用途

下表 PDF 連結對應本機閱讀副本。書目以實際下載版本為準，避免引用到早期不同標題。

| 原文 | 版本／頁數 | 本機副本 | 本研究的用途 |
|---|---|---|---|
| [Molmo3: Unifying Visual Grounding and 3D Understanding in a Fully Open Vision-Language Model](https://allenai.org/papers/molmo3) | Ai2 作者報告／94 頁；以 SHA 固定內容 | [PDF](papers/molmo3_ai2_report.pdf) | 袋子計數、指向、分割與空間理解的離線候選 |
| [Recovering the View: Benchmarking Physical Active Vision for Occlusion Recovery in Robotic Manipulation](https://arxiv.org/abs/2609.37292v2)（BAVO-Bench） | v2，2026-11-25／17 頁 | [PDF](papers/bavo_bench_2609.37292v2.pdf) | 遮擋介入時序、可見性恢復與操作成功分開評估 |
| [Language-Guided Grasping under Partial Observation for Mobile Manipulation in Field Inspection and Maintenance](https://arxiv.org/abs/2603.07866v4) | v4，2026-09-15／8 頁 | [PDF](papers/language_guided_grasping_2603.07866v4.pdf) | 物件幾何、預抓與執行可行性排序；靜態 RGB-D 對照 |
| [Depth Anything 3: Recovering the Visual Space from Any Views](https://arxiv.org/abs/2511.10647v1) | v1，2025-11-13／32 頁 | [PDF](papers/depth_anything3_2511.10647v1.pdf) | RGB 幾何/深度候選，metric 與 relative 輸出須區分 |
| [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137v5) | v5，2024-10-14／19 頁 | [PDF](papers/diffusion_policy_2303.04137v5.pdf) | 可重現的動作 diffusion 基線 |
| [Real-Time Iteration Scheme for Diffusion Policy](https://arxiv.org/abs/2508.05396v1) | v1，2025-08-07／7 頁 | [PDF](papers/rti_diffusion_policy_2508.05396v1.pdf) | 使用前次解暖啟動、減少去噪負擔 |
| [DiscreteRTC: Discrete Diffusion Policies are Natural Asynchronous Executors](https://arxiv.org/abs/2604.25050v3) | v3，2026-06-03／17 頁 | [PDF](papers/discretertc_2604.25050v3.pdf) | 異步 action chunk 接續及已承諾前綴 |
| [πR²: Reactive Real-time Flow Policies](https://arxiv.org/abs/2607.26055v1) | v1，2026-07-28／20 頁 | [PDF](papers/pi_r2_2607.26055v1.pdf) | 快關節回授、慢視覺通道及延遲感知 |
| [Asynchronous Reasoning and Control for Efficient Robot Manipulation](https://arxiv.org/abs/2611.05155v2)（ARP） | v2，2026-12-01／22 頁 | [PDF](papers/asynchronous_reasoning_control_2611.05155v2.pdf) | 推理/執行分頻、舊語意記憶及延遲計畫協調 |
| [AnyH: One Action-Chunking Policy for Any Execution Horizon](https://arxiv.org/abs/2612.04360v1) | v1，2026-12-02／12 頁 | [PDF](papers/anyh_2612.04360v1.pdf) | 可變執行長度；最新候選之一，非本機速度保證 |

## 只有專案／軟體來源的項目

- **VoxWAM**：使用者已確認為 [VoxWAM: 4D Semantic Occupancy Fields for World-Action Manipulation from Multi-View RGB](https://yanty123.github.io/voxwam/)。截至本次查核，作者頁的 Paper & BibTeX 跳到站內書目，尚未找到正式論文 PDF。保存[作者頁](source-snapshots/voxwam-project.html)、[程式 README](source-snapshots/voxwam-README.md)；[官方程式](https://github.com/yanty123/voxwam) 提供 LIBERO 推論釋出，不能據此宣稱有完整訓練管線。輸入仍需要相機內外參；完整管線的 DA3、文字編碼器等相依也要納入資源盤點。
- **InfraBot**：是 [7 軸機械臂硬體/韌體/SDK 專案](https://github.com/YaolinDong/infrabot)，本次未識別到對應正式論文。保存 [README](source-snapshots/infrabot-README.md)、[阻抗控制文件](source-snapshots/infrabot-impedance-control.md) 及 [ROS 2 README](source-snapshots/infrabot-ros2-README.md)。重力/阻抗/導納與視覺避障是不同層，控制介面和實機條件不能直接外推至現有 OpenArm。

可用性額外核對：Molmo3 官方 GitHub README 尚寫 Code coming soon，但 HF 模型庫已提供自訂推論程式；完整訓練程式與推論能力不可混稱。BAVO 的公開 benchmark 環境不代表 A-FAR 策略及預訓權重已經釋出。相關 repo commit 與來源快照指紋記在 manifest，浮動的作者頁另以本次快照固定內容。

## 核對與重取 PDF

以下在專案根目錄執行，只下載 manifest 中的原文，不下載模型、資料集或影片。既有本機檔案也會檢查 SHA-256；作者修改未標版本的 URL 時，不會靜默覆寫成另一份原文。

```bash
python3 - <<'PY'
import hashlib, json, pathlib, urllib.request
root = pathlib.Path('參考資料')
catalog = json.loads((root / 'manifest.json').read_text())
for item in catalog['papers']:
    if item['kind'] != 'paper':
        continue
    path = root / item['local_file']
    data = path.read_bytes() if path.exists() else urllib.request.urlopen(item['pdf_url'], timeout=90).read()
    assert data.startswith(b'%PDF-'), item['id']
    assert hashlib.sha256(data).hexdigest() == item['sha256'], item['id']
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(item['id'], 'verified')
PY
```

本次驗證：10/10 PDF magic、SHA-256、Poppler 可解析頁數及首頁標題已核對，並渲染檢視首頁。Molmo3 作者報告沒有假造 arXiv ID；VoxWAM 和 InfraBot 在 BibTeX 明確標為專案/軟體來源。後續正式寫作需依投稿格式選 arXiv、正式出版或技術報告條目，並再次核對出版資訊。
