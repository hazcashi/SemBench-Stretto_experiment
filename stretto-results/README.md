# 實驗結果與換機還原

完整 batch＝1～64：[合併分析 HTML](batch_sweep_1_64/report.html)／[Markdown](batch_sweep_1_64/report.md)／[CSV](batch_sweep_1_64/comparison.csv)。新增 8／16／32／64 均完成，原始封存已下載並核對遠端 SHA256。這次 4／8 的查詢時間接近，16～64 變慢；64 的顯存採樣峰值約 37.66 GiB，尚未碰到 OOM。細節、推論時間分解與限制見合併報告。

最新：[728 篇、單題 batch＝1／2／4 對照 HTML](batch_sweep_728/report.html)／[Markdown](batch_sweep_728/report.md)／[比較 CSV](batch_sweep_728/comparison.csv)。三輪皆完成；原始封存已下載並核對遠端 SHA256，保存在本機 `downloads/batch-sweep-728-20261029.tar.gz`。正式執行均為 3B points＋8B assists vanilla，尚未測得容量極限，也不是強制 KV 開／關對照。

目前另有 [51／60 題部分結果分析 HTML](analysis_51/report.html)／[Markdown](analysis_51/report.md)，涵蓋已停止的 2026-10-28～29 實驗之品質、實測耗時、KV／cascade 使用、記憶體與故障限制。此批原始 768MB 封存在本機 `stretto-results/downloads/`，不進 Git；分析輸出與來源 hashes 保留於 `analysis_51/`。它不是下方 2026-10-22 的單題結果，也不是新 batch＝1／2／4 對照。

2026-10-22 的完整結果已隨 Git 保存，不需要 Git LFS、不需要連回租借 GPU，也不需要下載模型才能閱讀報告。

- [記憶體與整體瓶頸分析 HTML（先看這份）](analysis/report.html)：只保留三張重點圖，說明量到什麼、不能推論什麼，以及下一步驗證方向；下載後用瀏覽器開啟。
- [同一份瓶頸分析 Markdown](analysis/report.md)：可直接在 GitHub 或 VS Code 預覽。
- [原始完整技術附錄](analysis/technical_appendix.html)：保留先前各階段與 trace 的詳細圖表；[附錄 Markdown](analysis/technical_appendix.md)。
- [原技術附錄的 10 頁圖表 PDF](analysis/charts.pdf)：另有每張圖的 PNG／SVG。
- [原始結果 ZIP](raw-results-20261022.zip)：249 個檔案，原始大小 378,616,879 bytes，壓縮後約 29.3 MB。
- [封存清單與 SHA256](archive-manifest.json)、[原遠端逐檔 SHA256](remote-inventory.json)、[下載驗證紀錄](download-verification.json)。

ZIP 完整保存成功與失敗兩輪先前嘗試、成功 100／728 profile、所有 trace、raw JSONL、資源採樣、輸出 CSV、執行設定與 logs。分析目錄另存衍生數據、答案差異及分析輸入 hashes。舊驗證紀錄內的 Downloads／遠端路徑是歷史證據；目前還原位置如下。

## 回自己的電腦

已有此 repository，先在專案根目錄執行：

```bash
git pull --ff-only
```

尚未下載 repository：

```bash
git clone https://github.com/hazcashi/SemBench-Stretto_experiment.git
cd SemBench-Stretto_experiment
```

只看分析不需要 Python 或 Docker，直接開 `stretto-results/analysis/report.html` 或 PDF。

若要讀原始 JSONL／trace 或重新產生圖表，在專案根目錄使用 Python 3.9 以上（無額外套件）：

```bash
python scripts/restore_results.py
```

此指令先檢查 ZIP SHA256，再還原到 `stretto-results/results/`，逐檔核對原遠端 SHA256；已有相同檔案就略過，遇到不同檔案會停止而不覆寫。也可只驗證已還原的檔案：

```bash
python scripts/restore_results.py --verify-only
```

Windows 沒有 Python 時，可在專案根目錄 PowerShell 使用內建解壓指令（目標 results 目錄應尚未存在）：

```powershell
Expand-Archive -LiteralPath .\stretto-results\raw-results-20261022.zip -DestinationPath .\stretto-results
```

兩個成功結果資料夾：

| 輪次 | 目錄 |
|---|---|
| 100 篇 profile | `results/20261022T093856Z-9f1aa934` |
| 728 篇 profile | `results/20261022T094727Z-ab3bbe42` |
| 成功批次設定／進度 | `results/suites/20261022T093839Z-7a6ccad7` |

`.env`、API token、SSH 私鑰、模型權重與可重新生成的 KV cache 沒有上傳。要重跑推論，需在自己的電腦另行設定憑證；此備份足以閱讀及重新分析現有結果。新程式已提交並不代表舊 GHCR image 自動更新，後續部署要另行建置／發佈。

重建新版瓶頸報告：先還原結果，再執行 `python scripts/build_bottleneck_report.py`（需要 matplotlib、markdown-it-py）。它只讀取封存資料，不呼叫模型或 API，也不操作遠端正在執行的 60 題。
