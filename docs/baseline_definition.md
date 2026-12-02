# Baseline 定義（第 0 步）

狀態：程式已準備好（2026-12-02）。主要設定檔 `configs/baseline_rotowire5x3.json`（5 題 × 3 次）；
完整 60 題的 `configs/baseline_rotowire60.json` 保留備用。下面的「待決定」項目都先採用建議的預設值，
使用者要改的話，改設定檔再重新打包即可。操作見 `docs/baseline_runbook.md`，與上游的完整差異見 `docs/changes_vs_upstream.md`。

| 項目 | 目前採用 | 理由 |
|---|---|---|
| batch size | `"auto"`（上游依剩餘 VRAM 自動估算） | 這才是 Stretto 原樣；固定 batch 改當對照 |
| workload | Rotowire 5 題 × 3 次（2026-12-02 使用者提議）：從同一組 60 題分層隨機抽 5 題（`random.Random(42)`，12 種形狀抽 5 種、每種抽 1 題 → 0-based 1、6、15、24、50），輪流跑 3 輪；8B reference 每題一次 | 60 題估計要一天以上；3 次重複才看得出時間的變異，之後比較改進版時才知道差異是否大於雜訊。代價：只涵蓋 12 種形狀中的 5 種；舊 run 中這 5 題只有 1 題（#1）在正式執行用到 KV（推測：改用 light telemetry 後可能不同） |
| 小環境 | 48 GB 照用，不限制 VRAM | 先有原樣的 baseline；限制 VRAM 留到後面的實驗 |
| GPT-4o 回應 | 沿用舊 run 的 phase 0 與 operator 參數 pin（84 組），新題目才呼叫 GPT-4o；跑完下載 `llm_cache` | 同一組題目、同一組參數，之後的改進版才能比 |
| metadata | workaround v2（暫存 HNSW 索引改成精確掃描） | 不開會卡住或崩潰；已記錄為偏離上游 |
| profiling | `light`；先跑 `overhead` A/B 量成本 | 見下方 profiling 一節 |

## 一句話定義

Baseline = 上游 Stretto（commit `6a540eab0581fa7e4b2605421839bfc3dde77eae`）的 text-only 執行路徑，
邏輯不改，只把模型換成 Llama-3.1-8B（large）+ Llama-3.2-3B（small），兩個模型放在同一張 GPU。

本 repo 內的 `stretto-main/stretto-main/` 與上游逐檔比對過（`configs/source_provenance.json`：690 檔、
683 檔相同，不同的 7 檔都是 CSV 資料檔）。我們對 Stretto 本體的修改只有兩類：

1. `reasondb/reproduction/`（新增目錄）：單 GPU 啟動、profile 設定、實驗 driver、telemetry。
2. `backends/kv_cache_text_qa_server.py` 等：把 `.to()`、`torch.load`、`generate` 等呼叫包上
   `_probe`（`git diff -w 24012ee HEAD`，53 行增、46 行刪）。只是包一層，行為不變；
   但會帶來量測成本，見「profiling」一節。

## 與上游相同（已核對程式碼）

| 項目 | 上游 | 我們 | 出處 |
|---|---|---|---|
| 候選 operator | small cr0.8、large cr0.8、small vanilla、large vanilla | 相同（3B/8B） | 上游 `interface/default_operator_toolbox.py:152-155`；我們 `reproduction/profile.py:42-53` |
| 品質/成本先驗 | `TEXT_SPECS` | 沿用 8B/70B 那幾列，當作 3B/8B 的先驗 | `default_operator_toolbox.py:104-112` |
| 最佳化器 | GLOBAL 模式、`CostType.RUNTIME` | 相同 | `coordinator/producers/run_benchmark.py:143`、`optimizer/gd_optimizer.py:132`；我們 `reproduction/runner.py:193-195` |
| profiling 樣本數 | 100 | 100 | `coordinator/producers/*.py`（`DEFAULT_SAMPLE_SIZES = [100]`） |
| 自然語言轉 logical plan | 預設跳過，用 benchmark 內建的 logical plan | 相同 | `executor.py:290`（`skip_nl_translation: bool = True`） |
| KV 壓縮方法 | `expected_attention` | 相同 | server `--press-name` 預設 |
| KV 放 RAM（`-in-memory`） | 預設不啟用，pin 預算 0 | 相同 | `default_operator_toolbox.py:175`；`backends/kv_cache_base.py:291` |
| CPU→GPU 搬運 | 同步（`H2D_NON_BLOCKING = False`） | 相同 | `backends/kv_cache_reconstruct.py:45` |
| GPT-4o 回應快取 | 開啟，存於 `$REASONDB_CACHE_DIR/llm_cache` | 相同（VM 上是 `/data/cache`） | `reasoning/llm.py:22, 343-370`；`utils/cache.py:4` |

## 與上游不同，但屬於必要的適配

- 模型：70B/8B 換成 8B/3B（`configs/*.json`，含 revision）。
- 單 GPU：兩個 server 都在 GPU 0。
- server 只開 cr 0.8：上游 server 開 0.0–0.99（`kv_cache_text_qa_server.py:3404-3420`），
  但上游預設候選本來就只用到 0.8，所以不影響最佳化器能選什麼。
- `strict_errors=True`：推論出錯時直接失敗，避免默默降級。

## 與上游不同，需要決定（待決定）

### 1. batch size（最重要）

- 上游：`batch_sizes=[None]*10`、`--vanilla-batch-size` 預設 None，代表**依當下 GPU 剩餘記憶體自動估算**
  （`kv_cache_base.py:596-637` 的 KV 路徑、`kv_cache_base.py:976` 的 vanilla 路徑）。
  `/text_qa_direct` 預設 128。
- 我們：固定 batch size（`configs/*.json` 是 1；batch sweep 是 1–64；
  `reproduction/backend.py:35-43` 把 direct 也蓋成同一個值）。
- 建議：baseline 用**上游的自動估算**，因為這才是「Stretto 原樣」，而且它會隨 VRAM 大小調整，
  正好符合小環境的主題。每次 run 都要把實際選到的 batch size 記下來。固定 batch 的結果改當對照組。
- 風險（推測，未驗證）：兩個模型同一張卡時，估算器看的是當下的剩餘記憶體
  （`torch.cuda.mem_get_info`），另一個 process 之後再長大就可能 OOM。

### 2. workload

- 候選：Rotowire 60 題（`configs/rotowire_full60.json`，728 篇報導，`RotowireRandom`），
  或之前的 51 題。建議 60 題，已有完整 driver（`reproduction/full_workload.py`）。

### 3. 「小環境」的定義

- 選項 A：48 GB 照用，只是模型變小。
- 選項 B：人為限制 VRAM（例如 24 GiB）。
- 注意：如果用 `torch.cuda.set_per_process_memory_fraction` 限制，`mem_get_info` 看到的仍是整張卡的
  剩餘量，上游的自動 batch 估算會估太大。要選 B，就得一起處理估算器看到的上限。

### 4. GPT-4o 的回應要固定

- 目前的 run 沒有把 `/data/cache/llm_cache` 下載回來（本機 `stretto-results/` 裡找不到），
  所以舊 run 的 operator 參數無法重播。
- baseline run 結束時要把 `llm_cache` 一起存下來，之後的改進版用同一份，
  確保兩邊拿到相同的 question template 與參數。

## profiling（第 1 步完成前，baseline 的時間不算定案）

- 現有 telemetry 每個 span 結束後還要做記憶體統計等工作，KV 路徑每批約 260 個 span，
  估計每批多約 0.26 s（推測，由時間缺口反推）。最佳化器用量到的時間做決定，所以可能因此改變選擇。
- baseline 的「計時 run」要用第 1 步做好的低成本 profiling，並附上 A/B（profiling 關/開）的成本數字。

## 每次 run 要記錄

git commit、image tag/digest、GPU 型號、driver、CUDA、Python/PyTorch 版本、模型 revision、
workload 與題數、實際 batch size（每個 operator 呼叫）、壓縮率、VRAM 上限、page cache 冷/熱、
profiling 模式與量到的成本、GPT-4o 快取是否命中、最佳化器選出的 plan、品質（precision/recall）。

## baseline 完成的標準

1. 上面的「待決定」都已決定，並寫回本文件。
2. 第 1 步的 profiling 完成，A/B 成本在可接受範圍（目標：KV 與 vanilla 各自 < 2%）。
3. 60 題（或決定的 workload）全部跑完，結果、plan、`llm_cache` 都已下載保存。
