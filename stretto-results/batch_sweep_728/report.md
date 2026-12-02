# 728 篇、同一題：batch 1／2／4 結果

**三輪皆完成。batch 4 查詢時間最低，但還沒有找到容量或吞吐極限。正式執行三輪都是 3B vanilla 抽 points、8B vanilla 抽 assists，各 4,699 筆，沒有正式使用預算 KV。**

## 1. 一眼看懂結果

| Batch | 查詢分鐘 | 正式模型請求分鐘 | Reference 分鐘 | 整輪分鐘 | VRAM GiB | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 22.56 | 15.66 | 18.44 | 42.58 | 23.36 | 0.9666 |
| 2 | 19.43 | 13.14 | 16.79 | 37.85 | 23.60 | 0.9662 |
| 4 | 17.77 | 11.68 | 16.10 | 35.70 | 23.98 | 0.9657 |

查詢時間使用外層 `wall_s`，包含該輪文件 KV 準備、規劃、抽樣、求解與執行；不含另外產生 reference。整輪還包含服務啟動、smoke 與 reference。正式模型請求是實測 backend request wall，不是純 CUDA kernel 時間，也不可再加到查詢時間上。

batch 4 相對 batch 1：查詢 **1.27×**，耗時降低 **21.2%**；正式模型請求 **1.34×**。每個 batch 只跑一次，沒有誤差範圍，不能視為穩定的保證改善。

![實測時間](time.png)

## 2. 實際做了哪些工作？

相同 728 篇 reports 與 4,699 筆 players_to_games，兩個結構化 join 形成球員／比賽／報導資料，再抽 points 與 assists。三輪都有 4,699 列輸出。

選定 plan 中都有 8B points 補查節點，但正式 operator／request 證據顯示它沒有接到正輸入列；不能因為 plan 有寫兩模型 points 就宣稱測到同欄位 cascade。三輪實際正輸入工作皆為 3B points、8B assists，各一個 vanilla request。batch 2／4 的 plan 節點順序與暫存表名與 batch 1 有差別；精確 plan 保存在 `plan_batch_*.json`。

| Batch | 3B points 秒 | 8B assists 秒 | 3B 筆／秒 | 8B 筆／秒 | KV prepare 請求秒 |
|---|---:|---:|---:|---:|---:|
| 1 | 392.32 | 547.54 | 11.98 | 8.58 | 222.61 |
| 2 | 288.51 | 499.80 | 16.29 | 9.40 | 222.62 |
| 4 | 223.26 | 477.38 | 21.05 | 9.84 | 224.16 |

筆／秒分母為該模型正式 request wall；這不是 tokens/s。實際 batch 記錄為 1／2／4，n_batches 分別為 4,699／2,350／1,175，包含最後不足一批的尾批。

**準備 KV 和抽樣測試 KV，三輪都有做；最後正式執行都選 vanilla。** 因此這輪無法回答開／關 precomputed KV 的加速效果。`cache_existed_before_run=true` 只表示 cache 路徑已存在；每輪仍有實際 prepare 請求，不代表全部 KV 都是已準備好的暖快取。

## 3. 目前看得到的瓶頸

![推論時間](inference.png)

較大的 batch 對 3B 改善較明顯；8B 改善較有限。batch 4 的 8B prefill forward 累計約 **390.7 秒**，decode 約 **64.8 秒**，所以 8B prefill 值得優先深入。這些是 instrumentation 的 GPU forward interval sums；非完整 prefill/decode pipeline，也不能據此判定算力或 DRAM 頻寬瓶頸。

特別是 batch 增大時，decode 累計下降，但 8B prefill 累計增加；可能與 padding、kernel 效率及量測開銷等有關，現有彙總不足以斷定原因。下一輪應核對有效／padding token 量並檢查 backend trace。現有 trace 只擷取每模型／路徑第一個 benchmark batch，可能位於 optimizer 抽樣，不能當成完整正式執行 trace。

| Batch | 8B prefill 輸入張量 token 數 | Prefill 秒 | Decode 秒 | 顯式 H2D＋D2H GPU 秒 |
|---|---:|---:|---:|---:|
| 1 | 2,219,709 | 309.43 | 188.66 | 0.962 |
| 2 | 2,621,301 | 339.92 | 128.11 | 0.503 |
| 4 | 2,980,291 | 390.66 | 64.83 | 0.266 |

這裡 token 數來自 `input_ids.numel()`，包含 padding；不是有效文字 token 數。原始 backend 使用 `padding=True`，相同 4,699 筆輸入在 batch 4 的張量 token 數比 batch 1 多約 **34.3%**，已提供 padding 工作量增加的證據，但不能把全部 prefill 增時都歸因於它。顯式搬移計時很小，只涵蓋已攔截的 tensor transfer，不包括 GPU 內部權重／activation 讀寫，因此不能排除 DRAM 頻寬瓶頸。

查詢時間扣除正式 backend 請求的剩餘部分，仍包含 KV 準備、optimizer 與其他工作；圖中將它保留為一塊實測剩餘時間，沒有硬拆成純 CPU 或純 API。內部 component_times 會受 `SimulatedClock` 快取歷史 runtime 補記影響，不能直接加總成真實 wall 百分比。

## 4. 記憶體與壓力極限

![記憶體](memory.png)

| Batch | RSS 峰值 GiB | PSS 峰值 GiB | cgroup 峰值 GiB | 採樣筆數 |
|---|---:|---:|---:|---:|
| 1 | 6.53 | 5.28 | 63.90 | 1105 |
| 2 | 6.72 | 5.48 | 78.28 | 946 |
| 4 | 6.90 | 5.65 | 92.57 | 878 |

記憶體只取各輪成功 benchmark query 的 start/end 時間窗，排除啟動與 reference。整卡 VRAM 採樣包含另一個常駐模型，約 48 GiB 容量尚有餘裕；但採樣可能漏過瞬間峰值，不代表任意更大 batch 都能跑。RSS／PSS 是不同口徑，不能相加；cgroup 包含檔案 page cache，且跨輪可能累積，不應解讀為模型 RAM 或記憶體洩漏。

三輪 HTTP／inference_stats 無已回報錯誤，manifest completed、launcher exit 0。沒有 OOM 只證明 1／2／4 在這一題能完成；沒有測到 8 以上，也沒有重複試驗，**尚未找到最大穩定 batch 或吞吐飽和點**。

## 5. 品質與比較限制

各輪 precision／recall／F1 相同，約 0.966；這是相對於各自那一輪產生的 8B vanilla silver，非人工標註。Reference 也跟著 batch 改變，不能用這些分數直接宣稱三輪答案完全相同或 batch 對品質無影響。下一輪固定同一份 reference。

保持相同資料雜湊、模型 revision、BF16、seed 42、sample 100、precision/recall 0.9、request concurrency 1。沿用 metadata 暫存索引 scan 相容性修正。profiling 一致開啟，但未獨立量測開銷；GPU 為 RTX 6000 Ada，Python 3.12.3／PyTorch 2.9.1+cu128。source revision 與 working-tree hash 保存在 summary.json；image digest 未由 provider 獨立驗證。

## 6. 下一輪如何使用這個結果

1. batch 4 可作為後續候選設定，但目前不能稱為最佳或極限。
2. 若繼續容量／吞吐測試，固定實際執行方案、輸入與生成設定，再測較大 batch，並重複量測。
3. KV 對照需明確執行 vanilla／KV 各一組；此輪 optimizer 自動選 vanilla，無法替代那個對照。
4. 將一次性 KV 準備、查詢前置優化、正式 backend 與 reference 分開報告。要分析正式部署延遲，主要使用查詢 wall，reference 為評估成本。

## 7. 原始資料與驗證

原始封存：`stretto-results/downloads/batch-sweep-728-20261029.tar.gz`，60,031,102 bytes；本機與遠端 SHA256 相同：`7ebdd86b7fb2f9b7a90e9b81a1438d050ff98d39508953e1ac9630aa69ad728c`。封存包含 suite、三輪原始結果／資源紀錄／GPU traces、對應 logging 與 console log，不含 .env、模型權重或 KV 資料本體。遠端結果保留，沒有退租或刪除。

[比較 CSV](comparison.csv) · [全部 backend requests](backend_requests.csv) · [operator 證據](operators.json) · [摘要與逐檔 SHA256](summary.json)
