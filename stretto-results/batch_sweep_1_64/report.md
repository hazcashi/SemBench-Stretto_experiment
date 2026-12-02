# 728 篇單題：batch 1～64 完整分析

**七個 batch 均完成、各輸出 4,699 列，沒有已回報的 OOM 或 backend 錯誤。較大 batch 能跑，但沒有持續加速：本次查詢最快為 batch 4，正式模型請求最快為 batch 4。各只跑一次，不能把細小差距解讀為穩定排名。**

## 1. 主要結果

| Batch | 查詢分鐘，不含 reference | 正式模型請求分鐘 | VRAM 採樣峰值 GiB | 各輪 silver F1 |
|---|---:|---:|---:|---:|
| 1 | 22.56 | 15.66 | 23.36 | 0.9666 |
| 2 | 19.43 | 13.14 | 23.60 | 0.9662 |
| 4 | 17.77 | 11.68 | 23.98 | 0.9657 |
| 8 | 17.80 | 11.79 | 24.90 | 0.9660 |
| 16 | 18.70 | 12.55 | 26.71 | 0.9655 |
| 32 | 19.33 | 13.14 | 30.37 | 0.9664 |
| 64 | 19.87 | 13.63 | 37.66 | 0.9662 |

![查詢與推論時間](latency.png)

查詢時間採外層實測 `wall_s`，包含本輪 KV 準備、設定、候選抽樣、optimizer 與正式執行。正式模型請求是其中一部分，不可再相加。Reference 為額外評估成本，正式使用不需要產生它。內部 component_times 可能包含 `SimulatedClock` 的 LLM 快取歷史耗時補記，因此不拿它直接加總畫百分比。

batch 4 與 8 查詢時間只差 **1.77 秒**，沒有重複量測，應視為接近。從 8 增至 64，查詢時間增加 **11.7%**；這輪沒有繼續放大 batch 以求加速的證據。

## 2. 是否比較了相同工作？

已核對所有 manifest：同一份 728 篇 reports、相同表格雜湊、模型 revision、BF16、seed 42、sample 100、precision/recall 0.9、max_new_tokens、concurrency 1、Python/PyTorch/CUDA 設定。每輪固定同一 logical query：`Which players scored how many points and assists in which games?`

Optimizer 仍自由選 physical plan，精確 plan 見 `plan_batch_*.json`。進一步核對正式執行 operator 與 request：**七輪正輸入工作皆為 3B vanilla 抽 points、8B vanilla 抽 assists，各 4,699 筆，各一個正式 request**。部分 plan 有 8B points 備援節點，但沒有正輸入執行證據，不能當成實測同欄位 cascade。

| Batch | 3B points 秒 | 8B assists 秒 | 3B 筆／秒 | 8B 筆／秒 |
|---|---:|---:|---:|---:|
| 1 | 392.32 | 547.54 | 11.98 | 8.58 |
| 2 | 288.51 | 499.80 | 16.29 | 9.40 |
| 4 | 223.26 | 477.38 | 21.05 | 9.84 |
| 8 | 218.40 | 488.97 | 21.52 | 9.61 |
| 16 | 229.60 | 523.23 | 20.47 | 8.98 |
| 32 | 240.84 | 547.71 | 19.51 | 8.58 |
| 64 | 250.10 | 567.58 | 18.79 | 8.28 |

實際 backend batch 回報與設定一致，另以 profiling/batches.csv 核對 batch 數為 ceil(4699/batch)。筆／秒使用 request wall，並非 tokens/s。

兩輪 suite 的 working-tree hash 不同：增加 batch 白名單及啟動參數支援；各自的 source hashes 保存在原始 suite.json。磁碟啟動門檻從 100 降至 40 GiB，為保留舊資料並容納新快取；不是推論優化。cache namespace 隨設定不同，且依序執行，不能假設快取／OS page cache 狀態一致。

## 3. 主要線索：decode 受益，prefill 成本增加

![模型推論分解](inference.png)

| Batch | 8B prefill 張量 token 數 | Prefill GPU 秒 | Decode GPU 秒 | 生成 token 數（含 EOS） |
|---|---:|---:|---:|---:|
| 1 | 2,219,709 | 309.43 | 188.66 | 9,399 |
| 2 | 2,621,301 | 339.92 | 128.11 | 9,399 |
| 4 | 2,980,291 | 390.66 | 64.83 | 9,399 |
| 8 | 3,282,175 | 439.44 | 32.11 | 9,399 |
| 16 | 3,570,071 | 491.78 | 16.31 | 9,399 |
| 32 | 3,803,559 | 524.09 | 8.69 | 9,399 |
| 64 | 3,992,967 | 546.45 | 6.11 | 9,399 |

Prefill／decode 是 forward CUDA event interval sums，沒有涵蓋完整 pipeline；其餘 request wall 包括 tokenizer、Python、同步與其他工作，不能全部稱為 CPU 計算。生成 token 數依 instrumentation 計至第一個 EOS（包含 EOS），排除其後補齊的 padding，不代表答案文字本身的 token 數。

`input_ids.numel()` 包含 padding。相同 4,699 筆問題，batch 64 的 prefill 張量 token 數為 batch 1 的 **1.80 倍**。backend 使用 `padding=True`，同批不同長度文字會補到批內長度；這提供了張量 padding 增加的直接線索。FlashAttention 等 kernel 可能移除部分 padding，張量 token 數不能直接當成實際 attention 計算量。

較大 batch 減少 decode 批次與小批排程成本，但 prefill 的計算效率和額外 padding 可能抵銷收益。**這是目前值得優先研究的路徑；不能僅憑這些累計值就宣布 GPU compute-bound 或 bandwidth-bound，也不能把全部增時歸因於 padding。** 現存 trace 是每模型／路徑第一個 benchmark batch，可能落在抽樣，並非完整正式執行時間線。要確認因果，可另做固定輸入的長度分組對照；這次沒有修改順序或實作該優化。

## 4. 容量不是目前已觀察到的限制

![記憶體與 padding](memory_padding.png)

| Batch | 程序 RSS 峰值 GiB | 程序 PSS 峰值 GiB | cgroup 峰值 GiB | 採樣筆數 |
|---|---:|---:|---:|---:|
| 1 | 6.53 | 5.28 | 63.90 | 1105 |
| 2 | 6.72 | 5.48 | 78.28 | 946 |
| 4 | 6.90 | 5.65 | 92.57 | 878 |
| 8 | 7.13 | 5.88 | 106.98 | 860 |
| 16 | 7.54 | 6.30 | 121.51 | 901 |
| 32 | 8.14 | 6.89 | 136.23 | 925 |
| 64 | 9.13 | 7.89 | 151.39 | 940 |

只取成功 benchmark query 的時間窗，排除模型載入與 reference。VRAM 是整卡採樣峰值，包含兩個常駐模型和服務；採樣可能漏掉瞬間尖峰。RSS／PSS 不能相加。cgroup 含 page cache，跨輪快取逐漸增加，不能直接當成模型 RAM 或 memory leak。

本題 batch 64 可以完成，證明這個工作負載在此設定下可容納 64；**沒有找到 OOM 邊界或最大穩定 batch**。更長輸入、輸出或增加並行請求會改變容量。若研究目標是改善延遲，沒必要只為填滿 VRAM 而繼續提高 batch。

## 5. 正式部署到底要等哪些時間？

| Batch | KV prepare 請求分鐘 | 候選 profiling 請求分鐘 | 查詢扣掉正式請求的剩餘分鐘 | Reference 分鐘 | 整輪分鐘 |
|---|---:|---:|---:|---:|---:|
| 1 | 3.71 | 1.79 | 6.89 | 18.44 | 42.58 |
| 2 | 3.71 | 1.53 | 6.29 | 16.79 | 37.85 |
| 4 | 3.74 | 1.29 | 6.09 | 16.10 | 35.70 |
| 8 | 3.69 | 1.24 | 6.01 | 16.46 | 36.13 |
| 16 | 3.72 | 1.25 | 6.16 | 17.59 | 37.91 |
| 32 | 3.73 | 1.31 | 6.19 | 18.38 | 39.28 |
| 64 | 3.74 | 1.36 | 6.24 | 19.02 | 40.53 |

前兩欄包含在第三欄內，不可重複加總。第三欄還包括 optimizer、設定與其他工作，不能說全是 API 或 CPU。prepare 請求耗時包含整個 prepare 路徑，不能當成純 GPU 預算時間；namespace 已存在也不代表所有 KV 檔案原本就已齊全。

**七輪都有 KV 準備和候選測試，最後正式執行都沒有使用 precomputed KV。** 因此這份結果能分析正常系統下 batch 的行為，仍無法比較正式執行 vanilla 對 KV 的因果效果。正式部署是否能移出準備成本、重用 plan，需要另外定義及驗證，不宜直接從本報告扣除所有前置時間。

## 6. 品質、錯誤與可信範圍

每輪均完成評分，precision／recall／F1 在各輪相等，約 0.966；各輪 reference 也隨 batch 重新產生，不是人工標註，也不是統一固定 reference。這些分數不能證明所有 batch 答案相同、品質不變或一般自然語言規劃可靠。

已逐條檢查 backend HTTP／inference_stats；兩份 console 未見 candidate observation failure、traceback、CUDA OOM 或 segmentation fault。兩套 launcher exit 0，各輪 manifest completed，總共 28 份代表 GPU traces 完整下載。各設定只有一次執行，沒有信賴區間；profiling 一致開啟但開銷未獨立量測。不同 cache namespace、順序、source snapshot 與磁碟門檻是已記錄的限制，不宜宣稱嚴格單一變因或論文等級定論。

## 7. 下一步建議

1. 先在 batch 4／8 重複量測，確認哪一段吞吐穩定；這兩個值比追求最大可容納 batch 更有實用意義。3B 與 8B 可有不同最佳 batch，不能由整題最小值推斷兩者各自最佳。
2. 固定同一 operator、同一模型、同一輸入／prompt、相同 batch，再比較 vanilla 和 precomputed KV。分開記錄 prepare、KV 載入／搬移、prefill、decode 與品質。
3. 固定一份 reference，分開測冷啟動與暖快取，保留有效 token、padding token 與輸出長度資訊。
4. 若要驗證 padding 是否造成 prefill 增時，另做長度分組前後的成對比較；還原順序後檢查答案與工作量，再判斷改善是否來自少做 padding。

## 8. 原始封存與重建

封存位於本機 `stretto-results/downloads/`，兩份均與遠端 SHA256 一致：

- `batch-sweep-728-20261029.tar.gz`：60,031,102 bytes，SHA256 `7ebdd86b7fb2f9b7a90e9b81a1438d050ff98d39508953e1ac9630aa69ad728c`。
- `batch-sweep-728-b8-64-20261029.tar.gz`：69,190,628 bytes，SHA256 `696785379060affea9655b5e0b8d47a13a2cf52606b30c6202dc3c50b36e8ba0`。

包含原始結果、JSONL、資源採樣、代表 traces、console 與對應 logging；不含 .env、模型權重或 KV 本體。遠端資料保留，沒有自動退租。解壓兩份下載資料後，執行 `python scripts/analyze_batch_sweep_full.py` 可重建本報告（需 matplotlib、markdown-it-py）。

[比較 CSV](comparison.csv) · [backend 請求](backend_requests.csv) · [operator 證據](operators.json) · [摘要與輸入 SHA256](summary.json)
