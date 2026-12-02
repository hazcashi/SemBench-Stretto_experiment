# 交接：Baseline 5 題 × 3 次（租 GPU → 執行 → 分析）

寫給：負責租 GPU、執行並分析的 Claude（電腦版）。日期：2026-12-03。
使用者會在你執行期間睡覺，**整個流程要能無人值守完成**。中途需要判斷的地方，本文件已經替使用者做好決定（第 4 節）。
用中文回報；數字一律從結果檔讀取，不能自己估或湊；推論要標「推測」。

先讀：`docs/baseline_runbook.md`（操作步驟）。本文件補充「為什麼做」「要看什麼」「怎麼分析」，以及無人值守時的規則。
兩者衝突時，以本文件第 4 節為準。

## 1. 研究背景與初衷

使用者在較小的硬體上復現 Stretto（arXiv 2602.04430）的 text-only 路徑：單張 48 GB GPU，以 Llama-3.1-8B（large）
與 Llama-3.2-3B（small）取代論文的 70B/8B。目標是在記憶體受限的環境裡找到系統瓶頸，再做優化，而不是宣稱加速。

Stretto 會先為每篇文件預先算好壓縮後的 KV（precompute KV，`expected_attention`，cr 0.8，只留約 20%）。
查詢時有兩種做法：讀取這份 KV、只 prefill 問題（KV 路徑）；或每列都把整篇文件重新 prefill（vanilla 路徑）。
最佳化器依**實測執行時間**（`CostType.RUNTIME`）在兩者之間選擇。

先前的發現（細節見 `docs/stretto_kv_trace.md`、`stretto-results/batch_sweep_1_64/`、`stretto-results/analysis_51/`）：

- vanilla 的 prefill 時間與 padding 後的 token 數成線性關係（8B 的 R² 約 0.9996）。大 batch 時浪費主要來自 padding，
  以及同一篇文件被重複 prefill。
- 走 KV 時 prefill 小很多：舊 batch-4 sweep 中 8B 處理同樣 200 列，vanilla prefill 129,512 token、15.7 s；
  KV 只 prefill 問題，10,840 token、3.2 s。
- 但每批的總時間 KV 反而比較慢：8B 是 464 ms 對 401 ms。KV 每批約 0.26 s 對不到任何步驟，**推測**是舊的 detailed
  telemetry 每個 span 多約 1 ms 造成的：KV 每批約 260 個 span，vanilla 只有個位數。
  最佳化器用量到的時間做決定，所以**推測舊的量測讓最佳化器偏向選 vanilla**。
- 上游已經在背景提前讀檔（磁碟→CPU）：舊資料中讀檔共 16.0 s，主執行緒只等了 0.08 s。
  但 CPU→GPU（H2D）是主執行緒同步搬運，每列每層各搬一次，舊資料約每批 50 ms；而且 KV 從不留在 VRAM 裡。
- 使用者的下一步想法：既然事先知道要用哪些 KV、VRAM 也還有空間，就**提前把 KV 搬上 GPU（或讓 KV 常駐 GPU），
  省下 H2D 的等待**。這次的 baseline 是為了先量出可靠的現況，判斷這個想法值不值得做、最多能省多少。

## 2. 這次實驗要回答的問題

1. **量測本身的成本**：新的 `light` telemetry 比完全不量多花多少？舊的 `detailed` 又多花多少？
   detailed 對 KV 的拖慢是否明顯大於對 vanilla？（這可以驗證上面「舊量測讓最佳化器偏向 vanilla」的推測。）
2. **低干擾量測下的 baseline**：5 題各自的端到端時間、3 次之間的變異（雜訊有多大）、品質（對 8B 的 F1）。
3. **最佳化器的選擇**：每題、每次重複，正式執行時選了哪些 operator（3B 或 8B、KV 或 vanilla、有沒有 cascade）？
   3 次是否一致？和舊 run 中同樣題目的選擇比起來，KV 用得比較多嗎？
4. **時間花在哪裡**：KV 批次中 H2D、等讀檔、組 cache、prefill、decode 各佔多少？vanilla 批次呢？
5. **記憶體**：auto batch 實際選了多大？VRAM 峰值多少？剩下的 VRAM 放得下全部壓縮 KV 嗎？
6. **想法的上限**：如果 H2D 完全被藏起來，正式執行時間最多能少多少？只能是推估，要標「推測」。

## 3. 執行

照 `docs/baseline_runbook.md` 第 0–6 節，設定檔用 `configs/baseline_rotowire5x3.json`。重點：

- clone 分支 `baseline-5x3`；`git log -1` 要是該分支最新的 commit。
- 先做 A/B（`--action overhead`），過了再跑 baseline（`--action profile-light`），並開監控。
- `.env` 由使用者提供在本機 repo 根目錄，用 `scp` 傳到 VM，不要讀出或顯示內容。
  OpenAI key 已在 2026-12-03 檢查過，可以呼叫三個模型。

## 4. 無人值守時的決定（使用者要求跑完直接分析；以下規則事先寫給使用者看過）

| 情況 | 處理 |
|---|---|
| A/B：light 最大成本 ≤ 2% | 照常跑 baseline（`profile-light`） |
| A/B：light 最大成本在 2–5% | 仍用 `profile-light`，在報告開頭標明實測成本 |
| A/B：light 最大成本 > 5% | baseline 改用 `--action run`（不開 telemetry），報告中說明原因；第 4 個問題就只能用 A/B 的資料回答 |
| A/B 答案不一致（`outputs_identical_across_modes` 有 false） | 記錄並繼續，報告中列出是哪些情況 |
| CUDA OOM（A/B 或 baseline） | 停止。不要改 batch 或改程式。下載所有結果，destroy instance，把錯誤和當時的 batch size 寫進報告 |
| 其他失敗 | 交給監控（`--max-restarts 3`）自動接續；超過上限仍失敗：下載結果、destroy instance、寫報告 |
| 全部完成 | 下載、在本機核對 SHA256，確認無誤後 **destroy instance**（避免整晚計費） |

任何情況都不要：在 VM 上改程式、把金鑰寫進檔案或對話、commit 或 push、刪除本機任何結果。

## 5. 分析（跑完後直接做）

把下載的 tar 解到 `stretto-results/downloads/baseline-5x3-<日期>/`（這個目錄不進 Git）。
分析腳本放 `scripts/analyze_baseline_5x3.py`，輸出放 `stretto-results/baseline_5x3/`：`report.md`、圖、CSV。
只讀結果檔，不呼叫模型或 API。

### 資料在哪

| 檔案 | 內容 |
|---|---|
| A/B 的 `/results/<RUN_ID>/overhead_ab_summary.json`、`overhead_ab.csv` | 各模式的中位數時間、相對 off 的成本、每個請求的 batch size |
| baseline 的 `/results/<RUN_ID>/metrics.csv`、`queries.json` | 每題每次：`wall_s`、各階段時間、F1、選到的 plan（`tuned_pipelines`）|
| `EXP/state/query-XXX/repeat-R/completed.json`、`reference/completed.json` | 每次的 checkpoint、reference 時間 |
| `/results/<RUN_ID>/*_requests.jsonl` | 每個 HTTP 請求：`elapsed_s`、`stage`、`phase`、`query_index`、`repeat`、`prefill_s`、`decode_s`、VRAM 峰值、`inference_stats`（`batch_size`、`n_batches`、`vanilla`）|
| `/results/<RUN_ID>/profiling/batches.csv` | 每批：`batch_wall_s`、`prefill_gpu_s`、`decode_gpu_s`、`h2d_cpu_s`、`h2d_count`、`h2d_bytes`、`prefetch_wait_s`、`cache_assembly_s`、`output_tokens`、`peak_allocated_bytes`。路徑（kv/vanilla）在 `batch_id` 的第二段 |
| `profiling/summary.csv`、`per_query_spans.csv`、`*_phases.jsonl`（`kind: span_agg`）| 依 stage/phase/名稱彙總的時間；背景讀檔是 `cache_file_load`（`batch_id` 為空）|
| `resources.jsonl` | 每秒一筆：行程 RSS、`nvidia-smi` 的 VRAM 與使用率 |
| `manifest.json` | 設定、版本、page cache 大小（`host_memory_at_start/end`）、KV cache 大小 |
| 舊 run 對照：`stretto-results/analysis_51/per_query.csv`、`execution_operators.csv` | `number` 從 1 開始：這次的 1、6、15、24、50 對應舊的 2、7、16、25、51。舊 run 中只有 2 號用了 KV |

### 要做的分析

1. **A/B 表**：每個角色 × 路徑 × 題型，off／light／detailed 的中位數與成本百分比。比較 detailed 對 KV 和對 vanilla 的影響差多少。
2. **每題每次的表**：`wall_s`，拆成 configuring／candidate sampling／optimizer solve／execution；F1。
   每題 3 次的平均、最小、最大、變異係數。第 1 輪包含 KV cache 建立與暖機，要另外標出，並分別報告含與不含第 1 輪的結果。
   注意：GPT-4o 命中快取時，上游會把當初的 API 時間加回各階段時間（`reasoning/llm.py:84`），所以實際時間以 `wall_s` 為準。
3. **plan 表**：每題每次，正式執行（`phase == execution`）用到哪些模型、KV 或 vanilla、各處理幾列。3 次是否一致；
   與舊 run 同題比較。舊 run 是 batch 1 加 detailed，設定不同，只能說「選擇是否改變」，不能歸因到單一原因。
4. **時間拆解**：從 `batches.csv`，依角色 × 路徑 × phase（profiling／execution／reference）加總，算出 H2D 佔 KV 批次時間的比例，
   以及等讀檔、組 cache、prefill、decode 各自的比例。各 span 可能重疊，不要硬加成總時間；用 `batch_wall_s` 當分母。
5. **記憶體與 batch**：auto batch 的分布（依端點、模型、phase）；VRAM 峰值；KV cache 總大小；
   扣掉峰值後，剩下的空間能否放下全部壓縮 KV。
6. **想法的上限（推測）**：每題正式執行中，KV 批次的 `h2d_cpu_s` 加總除以該題 `execution_s`，作為「H2D 完全藏起來」的上限；
   如果這幾題正式執行幾乎都走 vanilla，就明說這組題目無法評估這個想法，並寫出下一步要怎麼取得 KV 路徑的資料
   （例如用固定 plan 強制走 KV 的對照）。
7. **限制**：只有 12 種形狀中的 5 種；KV 讀取都來自 page cache（沒量冷讀 SSD）；同一個 seed 重跑；接續過的 run 要分開說明。

### 報告格式

`stretto-results/baseline_5x3/report.md`，中文，讀者是使用者本人。開頭用 5–8 行寫結論，再依上面 1–7 的順序展開。
每個數字都要能追溯到檔案。最後列出「下一步建議」：只寫有資料支持的。

最後在 `docs/experiment_log.md` 新增一筆紀錄（照範本），並在對話中給使用者一段簡短摘要，附上報告路徑。
