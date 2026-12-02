# 728 篇單題：正常 Stretto 流程，batch 1／2／4

三輪已完成且下載核驗：[結果分析](../stretto-results/batch_sweep_728/report.md)、[HTML](../stretto-results/batch_sweep_728/report.html)、[比較 CSV](../stretto-results/batch_sweep_728/comparison.csv)。原始封存約 57.3 MiB，SHA256 `7ebdd86b7fb2f9b7a90e9b81a1438d050ff98d39508953e1ac9630aa69ad728c`，位於本機 `stretto-results/downloads/batch-sweep-728-20261029.tar.gz`，不進 Git。可執行 `python scripts/analyze_batch_sweep.py` 由已解壓資料重建報告（需 matplotlib、markdown-it-py）。

## 延伸 batch＝8／16／32／64

四輪均已完成、exit 0，與前輪合併的 [完整分析](../stretto-results/batch_sweep_1_64/report.md)／[HTML](../stretto-results/batch_sweep_1_64/report.html)／[CSV](../stretto-results/batch_sweep_1_64/comparison.csv) 已保存。新增原始封存為本機 `stretto-results/downloads/batch-sweep-728-b8-64-20261029.tar.gz`，69,190,628 bytes，SHA256 `696785379060affea9655b5e0b8d47a13a2cf52606b30c6202dc3c50b36e8ba0` 與遠端一致。下載含四輪所有紀錄與 16 份代表 backend traces。執行 `python scripts/analyze_batch_sweep_full.py` 可由兩套已解壓資料重建合併報告。

使用同一正常 profile 流程，各跑一次、不強制 plan。擴大 batch 白名單，沒有更換模型或優化實作。遠端啟動前 GPU 空閒，磁碟約剩 113 GiB；依前輪每 namespace 約 14 GiB，四輪約再需 56 GiB。為保留既有資料，僅把 preflight 磁碟保留門檻調為 40 GiB；此參數不改變推論，但會隨 profile 雜湊產生新 cache namespace。預期未來 KV 暖快取比較須另外控制 cache 狀態。

```bash
cd /workspace/SemBench-Stretto_experiment
/opt/venv/bin/python scripts/run_batch_sweep.py \
  --env-file /workspace/stretto-run/.env \
  --output /results/batch-sweep-728-b8-64-20261029 \
  --batches 8 16 32 64 --min-free-disk-gib 40
```

tmux session：`stretto-batch-large`；console：`/workspace/stretto-run/batch-sweep-728-b8-64-console.log`。launcher：`/workspace/stretto-run/launch-batch-sweep-large.sh`。進度記錄為 output 下 `suite.json`，末尾 exit code 為 `launcher-exit-code`。若 backend OOM／其他程序錯誤，保留失敗輸出並停止後續輪次，不偷偷降低 batch，也不自動退租。

目前實驗依使用者指示停用 60 題工作負載及其自動重試。保留已完成的 51 題，改跑上游 `ROTOWIRE_QUERIES` 的一題：`Which players scored how many points and assists in which games?`

每個 batch 各跑一次原本的 `runner profile`：query configurator、候選集合、KV 準備、抽樣／全域 optimizer、正式執行、8B vanilla reference、評分、資源採樣與代表 GPU traces 都保留。不強制選 vanilla 或固定 physical plan，不另外加暖機／重複試驗。原本個別與並存 backend smoke 檢查仍會執行。

唯一的批次相關修改是允許 profile 的 `batch_size` 為 1／2／4，並將它傳入 vanilla、KV 與 direct backend 路徑；原先這些位置把 batch 寫死為 1。維持 8B＋3B、BF16、sample=100、precision/recall=0.9、cr=0.8、GPU 0。沿用已記錄的 metadata 暫存索引相容性修正，不在這輪新增其他優化。

## 舊結果已下載

- 本機原始封存：`stretto-results/downloads/rotowire60-stopped-20261029.tar.gz`
- SHA256：`8dcb8f3e4bf97ea557ddb4dc52eae45c18d5744afed5b4a715d622bad2bf5427`
- 大小：804,912,456 bytes。
- 驗證：`stretto-results/downloads/rotowire60-stopped-20261029.tar.verification.json`，51 個 scored checkpoints 與 benchmark／silver CSV 雜湊全部通過。
- 已擷取的精簡結果：`stretto-results/downloads/rotowire60-stopped-20261029-compact/`；完整 JSONL／traces 保存在原始封存中。
- 不含 `.env`、模型權重或可再生 KV cache。新下載的檔案依既有 `.gitignore` 排除，不會誤推大型結果至 Git。

## 遠端啟動

在目前已部署好 source 與相容性腳本的 Vast 主機，於 tmux 執行：

```bash
cd /workspace/SemBench-Stretto_experiment
/opt/venv/bin/python scripts/run_batch_sweep.py --env-file /workspace/stretto-run/.env --output /results/batch-sweep-728-20261029
```

只做離線設定檢查時，加上 `--check`。已有實際結果的 output 目錄不會被覆寫或靜默跳過；重跑完整比較時選擇新目錄。

目前執行 session 是 `stretto-batch`，接回：

```bash
tmux attach -t stretto-batch
```

若已在另一個 tmux 裡，使用 `tmux switch-client -t stretto-batch`。離開按 Ctrl+B、放開，再按 D。不要重啟舊的 60 題 watchdog。

## 結果與比較限制

`/results/batch-sweep-728-20261029/suite.json` 記錄執行順序、source hashes、各 batch 狀態、完整查詢結果與實際 batch 驗證。各輪原始輸出位於 `batch-1/<run-id>/`、`batch-2/<run-id>/`、`batch-4/<run-id>/`；設定在 `configs/`。每個 run 的 `runtime_overlay.json` 記錄相容性修正，manifest／pip-freeze 記錄環境。launcher 不會自動退租或刪除實例。

比較時同時看選定 plan、query wall、execution、reference、peak VRAM、品質與 backend 回報的 batch_size。各輪 optimizer 可能選不同模型／KV 路徑，cache namespace／狀態也可能不同，因此這是正常完整流程的 batch 對照，不是嚴格固定執行方案的 backend 因果實驗。Reference 本身也跟著 batch 改變。Profiling 一致開啟，但其開銷未獨立量測；各一輪沒有統計信賴區間。

51 題封存分析亦確認，上游 LLM 回覆快取命中會把先前 runtime 補進 `SimulatedClock`，內部 `component_times` 可能高於真實經過時間。新 batch 比較以 `queries.json` 的外層 `wall_s` 與 backend 實際 request 時間為主；不要把所有內部 phase 直接相加成 wall 分解。詳見 [51 題分析](../stretto-results/analysis_51/report.md)。

驗證後才標示 completed：程序成功、manifest completed、恰有一題已評分，且推論紀錄的實際 batch 與設定相符。若任一輪失敗，保留輸出並停止，不把失敗當成完成或改成 batch=1 偷跑。
