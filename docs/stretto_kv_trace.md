# Stretto 原始碼追蹤：precompute KV 從準備到使用

路徑都相對於 `stretto-main/stretto-main/reasondb/`。以下皆為上游原始邏輯；我們只在其中包了 `_probe`。

## 什麼時候知道會用到哪些 KV

| 時間點 | 知道什麼 | 程式碼 |
|---|---|---|
| T0 系統啟動 | 整個文字欄位（全部 728 篇報導）**可能**會用到 | `executor.py:531-534` → `optimizer/configurator.py:198` → `operators/extract/text_qa_extract.py:131-146` |
| T1 最佳化器選完 plan | 每個 operator 用哪個模型、哪個壓縮率，也就是要讀哪個 cache 目錄 | `optimizer/gd_optimizer.py` |
| T2 operator 開始執行 | 這次呼叫**確切**要處理哪些列、各對應哪篇報導、順序如何 | `backends/text_qa.py:516`（依 (question, context) 去重）→ server `kv_cache_text_qa_server.py:1638-1690`（`load_plans`） |
| T3 每一批 | 下一批要哪幾篇 | `kv_cache_text_qa_server.py:1838-1876` |
| T4 模型每一層 | 第 L 層只在第 L 層的 attention 用到自己的 KV | `generate` 內部 |

### T0：啟動時的 prepare

- 每個 TextQa operator 的 `prepare()` 對資料庫裡**每個 TEXT 欄位**下 `SELECT` 取出全部文字，
  呼叫 `/prepare_caches`（`backends/text_qa.py:402-485`，用 `prepare_memo` 避免重複）。
- server 端 `prepare_caches`（`kv_cache_text_qa_server.py:220`）檢查每篇的 cache 檔是否存在，缺的就生成，
  也就是我們看到的 `cache_build_prefill` 728 次。
- 若 operator 是 `-in-memory`（`keep_in_memory=True`），這時就把全部 cache 讀進 RAM 並 pin 住
  （`_pin_prepared_caches`；預算由 `KV_CACHE_PIN_GB` 決定，預設 0）。之後完全不碰磁碟。

### T2：一次 operator 呼叫

1. client 端把列依 (question, context) 去重，送 `/text_qa`（`backends/text_qa.py:590-625`）。
   去重的單位是「問題 + 文件」，不是文件，所以同一篇報導搭配不同問題時會出現多次。
2. server `_run_kv_cache_text`（`kv_cache_text_qa_server.py:1601`）：
   - vanilla 直接轉去 `_run_vanilla_inference`（L1615-1621）。
   - 否則先為**全部** texts 算 hash、組 `load_plans`（L1638-1690），再估 batch size（L1745）。
3. 迴圈開始前先送出第一批的讀檔（L1838-1841）。

### T3：每一批

| 步驟 | 在哪個執行緒 | 程式碼 |
|---|---|---|
| 從磁碟讀 `.pt`（`torch.load`，一篇一個檔），最多 4 個執行緒並行 | 背景 | `_load_batch_to_cpu` L1776-1834 |
| 等這一批讀完（`prefetch_wait`） | 主執行緒 | L1863 |
| 立刻送出下一批的讀檔 | 主執行緒送出、背景執行 | L1869-1876 |
| CPU→GPU：每篇、每層、K 和 V 各一次 `.to()`，同步 | 主執行緒 | L1897-1913 |
| 每篇各做一次 chat template、encode 問題 | 主執行緒 | L1958 起 |
| 把同一批不同長度的 KV 補齊成同一長度（KV 也有 padding） | 主執行緒、GPU | `cache_assembly` L2026 起 |
| 問題部分的 prefill + decode | GPU | `generate` L2078 |

## 實測（batch-4 sweep 的 profiling 階段，8B，200 列 = 50 批）

| 項目 | 時間 |
|---|---|
| 讀檔 `cache_file_load` 總和（背景） | 16.0 s |
| 主執行緒等讀檔 `prefetch_wait` | 0.08 s |
| CPU→GPU（約 12,800 次以上） | 2.5 s |
| 問題 prefill（10,840 token） | 3.2 s |
| 對照：vanilla 整篇 prefill（129,512 token） | 15.7 s |

資料：`stretto-results/downloads/batch-sweep-728-20261029/.../batch-4/*/profiling/large_phases.jsonl`。

## 對「提前知道，能不能也省掉 SSD→CPU」的回答

1. **在我們量到的情況下，SSD→CPU 已經被藏起來了。** 上游本來就提前一批在背景讀檔，
   16 s 的讀檔裡主執行緒只等了 0.08 s。
2. **但這些讀取其實沒碰到 SSD。** 正式執行的磁碟讀取是 0 MB，檔案都在 OS page cache 裡，
   所以 44–87 ms/檔主要是 `torch.load` 反序列化的 CPU 時間。冷讀 SSD 的情況還沒量過。
3. **還沒藏住的地方（推測）：**
   - 每次 operator 呼叫的第一批：讀檔在呼叫開始才送出，沒有東西可以重疊。
     呼叫次數多、每次列數少時（例如 profiling 的樣本、cascade 交給 8B 的少數列）比例會變大。
   - 計算變快之後：拿掉 H2D 和 profiling 成本、或 batch 變大後，每批計算時間變短，
     只提前一批可能就不夠。
   - 冷讀 SSD：檔案不在 page cache 時，讀取時間會增加。
4. **不需要做到「前一層」那麼細。** 在 T2 就知道整個呼叫的完整清單，在 T0 就知道全部文件。
   逐層讀取只在「很晚才知道要用哪個」時才有必要；而且現在一篇是一個 pickle 檔，
   本來就無法只讀其中一層。逐層重疊比較適合用在 CPU→GPU 這一段
   （問題 prefill 每層約 2 ms、每層 H2D 約 1.5 ms，數量級相近；推測）。
5. **最簡單的做法上游已經有了：** `-in-memory` operator 在 T0 把全部 cache pin 在 RAM，
   SSD→CPU 完全離開關鍵路徑，而且 pinned memory 也讓 CPU→GPU 可以真正非同步。
   壓縮後約 8 GB（8B）+ 7 GB（3B），是估計值。baseline 沒開，可以當成改進時的第一個對照組。

## 順帶發現

- 同一篇報導在一次呼叫裡會被重複讀取（平均約 6.5 次），因為去重單位是 (問題, 文件)。
  讀檔被藏住時不影響時間，但會浪費 CPU 和 RAM 頻寬；冷讀或 RAM 吃緊時才會顯現。
- 從 `torch.load` 讀出的 tensor 是一般（pageable）記憶體，所以就算把 `H2D_NON_BLOCKING` 打開，
  CPU→GPU 也不會真正和計算重疊；要先 pin 住才行。
