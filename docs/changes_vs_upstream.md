# 與上游 Stretto 的差異清單

上游：<https://github.com/DataManagementLab/stretto>，commit `6a540eab0581fa7e4b2605421839bfc3dde77eae`。
本 repo 的 `stretto-main/stretto-main/` 與它逐檔比對過（`configs/source_provenance.json`：690 檔中 683 檔相同，
不同的 7 檔是 benchmark/footprint CSV 資料，Rotowire 五張表都相同）。

路徑都相對於 `stretto-main/stretto-main/reasondb/`。分三類：
**A. 會改變行為**、**B. 只有量測，不改變結果**、**C. 新增的實驗工具**（上游沒有的檔案）。

## A. 會改變 Stretto 行為的修改

| # | 檔案 | 改了什麼 | 為什麼 | 對結果的影響 |
|---|---|---|---|---|
| A1 | `reproduction/profile.py`、`configs/*.json` | 模型 70B/8B → 8B/3B（`llama8B` 當 large、`llama3B` 當 small，固定 revision） | 單張 48 GB GPU 放不下 70B | 品質與時間都不能和論文直接比較 |
| A2 | `reproduction/profile.py:build_configurator` | 候選 operator：3B cr0.8、3B vanilla、8B cr0.8、8B vanilla。品質/成本先驗沿用上游 `TEXT_SPECS` 的 8B 列與 70B 列 | 與上游預設的 4 個候選對應（`default_operator_toolbox.py:152-155`） | 先驗不是 8B/3B 的實測值；最佳化器之後會用實測的 profiling 修正 |
| A3 | `reproduction/backend.py` | server 只開 cr 0.8（上游開 0.0–0.99）、`strict_errors=True`、pin 預算 0 | 上游預設候選只用到 0.8；出錯就失敗，避免默默降級 | 不影響最佳化器能選的方案 |
| A4 | `reproduction/backend.py` | batch size：`"auto"` 時沿用上游自動估算；設成整數時 KV、vanilla、direct 三條路徑都固定 | baseline 用 `"auto"`（上游行為）；batch sweep 用固定值 | 固定 batch 的結果不是上游行為，要另外標示 |
| A5 | `database/sql.py`、`operators/filter/traditional_filter.py` | `FilterConditionAvailableData` 為每個欄位保留自己的實體表（`column_bindings`），自 join 改名時一起改 | 修上游 bug：輸入是多張實體表 join 成的虛擬表時（例如含 LLM extract 的隱藏表），上游把所有欄位都換成同一個 `<input_table>`，條件會指到錯的表。測試：`tests/test_filter_column_bindings.py` | 修正錯誤；沒有這個修正，部分 RotowireRandom 題目的條件會查錯表（推測，依程式碼與測試） |
| A6 | `reproduction/metadata_workaround.py`（baseline 設定 `"metadata_workaround": "v2"`） | metadata prepare 後、clean_up 前刪掉主連線的暫存 HNSW 索引 `main.cos_idx`；原本的 cosine SQL 改成逐筆掃描 | 2026-10-28 實機：DuckDB 1.3.0/VSS 在 clean_up 卡住，之後 embedding INSERT 發生 SIGSEGV。v2 跑完第 22–51 題 | 暫存 metadata 的查找從近似索引變成精確掃描，邊界情況結果可能不同；持久化索引、LLM 推論、KV、最佳化不變 |
| A7 | `reproduction/full_workload.py`（baseline 設定 `seed_state`） | 不重跑 phase 0，直接複製舊 run 的 8B filter 統計、60 題、GPT-4o operator 參數 pin | 省下約 2.41 小時（舊 run 實測 8693 s），並讓 baseline 與舊 51 題用同一組題目、同一組參數 | 題目由 8B 統計產生（不是論文的 70B）；檔案以 SHA256 驗證，資料表不同就拒絕使用 |
| A8 | `reproduction/full_workload.py`、`runner.py` | 品質以 8B vanilla 結果（LabelOptimizer）當 silver 評分 | 沒有人工標註可用 | precision/recall 是「與 8B 的一致性」，不是正確率 |
| A9 | `reproduction/full_workload.py:run_selected`（設定 `query_indices`、`repeats`） | 只跑選定的題目、每題重複數次，輪流執行；8B reference 每題只跑一次，所有重複都用它評分 | 降低成本並量時間變異 | 每次重複用同一個 seed，取樣相同，差異只來自實測時間（以及最佳化器因此改選的 plan）；結果只代表抽到的 5 種形狀 |

## B. 只有量測、不改變結果的修改

| # | 檔案 | 改了什麼 | 成本 |
|---|---|---|---|
| B1 | `backends/kv_cache_text_qa_server.py`（上游檔案） | 把 `.to()`、`torch.load`、`torch.save`、`generate`、prefill 等呼叫換成 `_probe.*` 包裝（`git diff -w 24012ee HEAD`：+53/−46 行）。`torch.cuda.synchronize()` 原本就在上游 | `off` 模式直接呼叫原函式；`light` 每次只加一次 `perf_counter` 和一次 dict 更新；`detailed` 每個 span 約 1 ms（推測，由時間缺口反推） |
| B2 | `backends/text_qa.py`（上游檔案） | 每個 HTTP 請求加 `X-Stretto-Phase` header，讓 server 知道目前在 profiling、執行還是 reference | 每次請求讀一次小檔 |
| B3 | `reproduction/telemetry.py` | 三種模式：`off`、`light`（baseline 用）、`detailed`（診斷用，含 torch/nsys trace） | 由 `overhead` A/B 實測，結果在 `overhead_ab_summary.json` |
| B4 | `reproduction/backend.py` | 每個請求寫一列 `*_requests.jsonl`（延遲、記憶體、batch size、prefill/decode）；`/_telemetry` 只給 A/B 切換模式用 | 每次請求一次寫檔 |
| B5 | `reproduction/runner.py` | 每秒取樣一次資源（psutil + `nvidia-smi`，在另一個執行緒與子行程）；每 120 秒 dump 一次所有執行緒的堆疊（只用於找卡住的位置） | 不在推論路徑上；未單獨量測 |

## C. 新增的實驗工具（不屬於上游）

- `reproduction/`：`runner.py`（實驗入口）、`backend.py`（單 GPU 啟動 server）、`profile.py`、`full_workload.py`（60 題、checkpoint、接續）、`subset.py`、`processes.py`、`resources.py`、`nsight.py`、`telemetry.py`、`overhead.py`（telemetry A/B）、`metadata_workaround.py`。
- `scripts/`：`package_full_rotowire.py`（打包、算 hash）、`run_full_rotowire.py`（VM 上的單一入口）、`watch_rotowire_overnight.py`（卡住時有限次數的自動接續）、`fetch_rotowire.py`（下載並驗證資料）、分析與畫圖腳本。
- `configs/baseline_rotowire60.json`、`configs/baseline_seed/`。

## 沒有改的（刻意保留上游）

查詢最佳化（GD optimizer、GLOBAL、`CostType.RUNTIME`）、cascade 門檻的調整、KV 壓縮方法（expected_attention）、
KV 讀取與 prefetch 流程、同步 H2D（`H2D_NON_BLOCKING=False`）、不開 `-in-memory`、`skip_nl_translation=True`（上游預設）、
GPT-4o 填 operator 參數的流程、取樣 100 筆。

## 已知、但 baseline 不修的上游問題

在 2026-10-28/29 的 51 題中觀察到（`stretto-results/analysis_51/report.md`）：

- Python codegen extract 候選拿不到 observation，共 20 次（被跳過的是候選，不是整題）。
- 日期型別 `datetime64[ns]` 讓部分 `TraditionalFilter` profiling 失敗，共 31 次、涉及 21 題。

這兩個都會影響候選集合。baseline 照上游行為保留，不修；之後的比較要用同一份程式，兩邊受到的影響才一樣。
