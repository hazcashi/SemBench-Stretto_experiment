# 上次單題實驗：記憶體與整體瓶頸

先看結論：這次沒有顯示顯存／RAM 容量不足。最主要的耗時是把 4,699 組球員與報導，逐組交給模型抽取兩個欄位；KV 候選另外暴露了載入、反序列化與細碎搬送成本。至於 GPU 是否受 VRAM 頻寬限制，目前證據不足。

這份報告只分析 **2026-10-22 的一個固定查詢**，以 728 篇為主、100 篇為對照。不是目前正在執行的 60 題，也不把新一輪的資料庫崩潰混進本輪瓶頸。環境為 RTX 6000 Ada 48GB、3B＋8B、BF16、LLM batch＝1、請求並行度＝1。

## 1. 先弄清楚「一題」有多少工作

題目是：把球員、比賽與報導 join 起來，再為每個球員抽出 points 和 assists。728 篇報導並不等於只做 728 次判斷；join 後共有 **4,699 個球員—報導組合**。

| 正式執行實際做的事 | 工作量 | Backend request wall |
|---|---:|---:|
| 3B vanilla 抽 points | 4,699 items | 377.8 秒（6.30 分鐘） |
| 8B vanilla 抽 assists | 4,699 items | 527.7 秒（8.80 分鐘） |

這是 **9,398 個抽取 items**，不是 9,398 次 OpenAI API 呼叫。正式 execution 的 backend 紀錄是兩個大 request，服務內部用 batch＝1 逐筆推論。計畫裡也有 points 的 8B fallback，但本次正式執行沒有資料送到那一階段；不能稱為已驗證每筆資料的雙模型 cascade 加速。

兩模型依序服務這兩個抽取階段，不代表兩個模型同時把 GPU 算滿。8B 那個 request 約佔正式執行時間的 58.1%，是值得先檢查的主要工作段。

## 2. 整體瓶頸：不要把 41.72 分鐘都算成查詢

| 時間口徑 | 耗時 | 怎麼解讀 |
|---|---:|---|
| 真正 benchmark 查詢 | **21.41 分鐘** | 準備候選、建立 KV、抽樣最佳化、正式執行等 |
| 額外 8B silver reference | 19.30 分鐘 | 為評分另跑的參考答案，不是使用者每次都要付的成本 |
| 其他整輪工作 | 1.00 分鐘 | 啟動檢查等未逐項歸因的剩餘時間 |
| 整輪總計 | 41.72 分鐘 | 含評測附加工作，不能直接當單題服務延遲 |

![單題時間分解](bottleneck_time.png)

**第一大項：正式執行 907.6 秒，佔查詢 70.7%。** 候選設定和 optimizer 不是目前最大的時間來源。只加速 optimizer 的 28.2 秒，無法解決 15.13 分鐘的正式推論。

**第二大項：文件 KV 準備 203.4 秒，佔 15.8%。** 這輪在選出最終方案之前，已為兩模型各建立 728 篇 cache。它們有供候選試跑使用，但正式執行最終選了 vanilla。這表示本輪先付了 cache 準備成本，卻沒有在正式執行回收；未證明跨查詢重用後仍然不划算。

**第三大項：候選抽樣 123.0 秒，佔 9.6%。** 這是 optimizer 試跑候選的時間；不要再把包含它的 tuning 整段加一次。圖中已拆成互不重複的時間。

## 3. 記憶體瓶頸：容量、搬送、頻寬是三件事

### A. 容量是否不夠？目前沒有這個證據

![整卡顯存峰值與容量](bottleneck_memory.png)

| 量測口徑 | 728 篇觀測值 | 可以說什麼／不能說什麼 |
|---|---:|---|
| 整卡 VRAM 採樣峰值 | **23.35 GiB／47.99 GiB** | 約使用 48.7%；batch＝1 沒有接近用滿，但一秒採樣會漏尖峰 |
| 所有程序 RSS 加總峰值 | 17.12 GiB | 包含載入與 smoke 階段；共享頁可能重複算，不是模型權重本身 |
| benchmark 階段 RSS 加總峰值 | 6.56 GiB | 與全生命週期峰值不同；不能把兩個數字相加 |
| cgroup 記憶體峰值 | 42.00 GiB | 包括檔案 page cache 等其他計帳；不能說程式需要 42 GiB 私有 RAM |
| cache 目錄結束大小 | 約 15.84 GiB | 含先前 cache，不能當此次新增量，也不是常駐 RAM 大小 |

100 篇與 728 篇的整卡顯存峰值幾乎一樣：23.32 → 23.35 GiB。這符合「模型常駐 GPU、每次只處理一小批」的模式：資料變多主要增加執行次數，沒有把整份資料一次塞進 VRAM。**目前沒有必要先把方向定成買更多顯存或做模型 offload。** 但也不能反過來保證 24GB 卡一定能跑，或 batch 放大後仍不會 OOM。

### B. CPU↔GPU 搬送是否拖慢正式執行？沒有主導證據

正式 execution 記錄的顯式 H2D＋D2H GPU intervals 合計 **1.93 秒**；正式執行則為 907.63 秒。兩者尺度相差很大，沒有證據顯示當時被 PCIe 搬送時間主導。

這裡只量到顯式 tensor copies，不含所有記憶體活動，也不是可直接扣掉的精確加速上限。尤其模型權重常駐 VRAM 後，**VRAM→GPU 計算單元的讀取不會算成 CPU↔GPU copy**。所以「PCIe 搬送少」不能推成「記憶體頻寬一定不是瓶頸」。

### C. VRAM 頻寬是否不夠？目前無法判定

單筆 decode 可能反覆讀取大量模型權重，batch＝1 也可能無法有效攤提這些讀取；這是合理假說。但本輪沒有 DRAM throughput、SM occupancy 或 roofline 數據，不能把它寫成已證明的 bandwidth-bound。`nvidia-smi` 的 utilization 也不是頻寬利用率或 SM occupancy。

### D. SSD／RAM 的 KV 路徑有沒有額外成本？有，但不等於 SSD 太慢

KV 候選的資料路徑是：檔案 → OS page cache／CPU 反序列化 → tensors → GPU → 補算問題與生成。這輪 `kv_cache_pin_gb=0`，不是由 Stretto 自己把 KV 長期 pin 在 RAM；OS 仍可能替檔案保留 page cache。

| KV 候選；每模型合計 200 items | 3B | 8B |
|---|---:|---:|
| 邏輯載入的 cache 檔案量（含重複載入） | 2.11 GB | 2.41 GB |
| `cache_file_load` CPU thread-sum | 10.11 秒 | 10.98 秒 |
| 顯式 H2D 次數 | 11,400 | 13,000 |
| H2D GPU intervals | 2.09 秒 | 2.39 秒 |

這表示每個 item 平均有約 **57／65 次被記錄的 H2D 呼叫**，值得檢查細碎 tensor 搬送與 CPU 整理成本。但 load 是多執行緒加總，可能與預讀／推論重疊，不能把表格所有秒數相加當 wall time。

在 cache 載入區間，程序 `read_bytes` 都是 0，符合 OS page cache 命中的情況。**不能用 10～11 秒推算 SSD 頻寬，也不能據此說換更快 SSD 會改善。** 讀檔 API、反序列化與 tensor 建構即使不碰實體 SSD，仍會耗時。

## 4. 為什麼 precompute KV 沒有贏？

![候選每 item 延遲](bottleneck_kv.png)

| 模型 | Vanilla request／item | KV request／item | KV／Vanilla |
|---|---:|---:|---:|
| 3B | 84.6 ms | 151.9 ms | 1.80 倍 |
| 8B | 117.0 ms | 175.5 ms | 1.50 倍 |

這不是說 KV 完全沒省工作。看同一候選階段的 forward 紀錄，200 items 的 prefill intervals 確實下降：

| 模型 | Vanilla prefill | Cached-query prefill | 下降幅度 |
|---|---:|---:|---:|
| 3B | 7.62 秒 | 7.24 秒 | 5.0% |
| 8B | 13.35 秒 | 8.17 秒 | 38.8% |

兩模型的 prefill input-token 計數都從 97,100 降到 10,620，減少約 89%。但重用 KV 仍要讀取已有 KV、做 attention、補算問題和 decode；**少補算 89% token，不等於整個 request 快 89%。** 3B 這輪僅省約 0.38 秒 prefill interval，卻增加載入、反序列化、搬送等流程；8B 約省 5.19 秒，但整體 request 仍較慢。

因此比較可靠的結論是：**在這次短報導、batch＝1、這個 cache 實作與量測方式下，KV 的額外流程超過了省下的端到端效益。** 不同區間重疊、首批 trace 有開銷，且每路徑只有兩個 request，因此不能指定其中一段為唯一原因，也不能外推所有長文本或更大 batch 都如此。

正式執行最終沒有走 KV，所以 KV 載入不是那 907.63 秒正式執行的主要原因；它主要影響候選試跑和之前的 cache 準備成本。

## 5. 模型推論內部：現在知道到哪裡？

正式執行的 forward GPU intervals：prefill **494.9 秒**、decode **325.1 秒**；prefill 佔這兩者合計的 60.4%。這些區間含 kernel launch 間隙等，不是純 CUDA kernel 計算時間，不能再與包住它們的 generation interval 相加。

每模型正式 execution 的 vanilla prefill input-token 計數約 222 萬，平均每個 item 約 472 token。同一報導對應不同球員時，vanilla 仍會重複處理該上下文；這說明為何文件重用值得研究，但本輪 KV 實作沒有因此自然獲勝。

代表性 trace 中確實有 kernel 之間沒有記錄 GPU 工作的空隙，KV 路徑尤其明顯。它支持檢查 Python／框架調度、同步、反序列化與 batch＝1 的固定開銷；**沒有 CPU 使用率量測，不能直接稱為整場 CPU-bound。** Trace 也僅是候選階段首批，不能當成正式執行或整輪的 idle 百分比。

資料從 100 篇的 655 個組合增加到 728 篇的 4,699 個組合，組合數增加 7.17 倍，正式 execution 增加 7.28 倍；每組的兩欄抽取約 0.190 → 0.193 秒。這支持「大量逐筆推論累積成總耗時」，但只有兩個單次觀測，不是普遍 scaling law。兩輪 cache 冷暖狀態也不同，不能直接用總查詢時間作公平 speedup。

## 6. 下一步先測什麼，而不是先亂改什麼

| 優先順序 | 要回答的問題 | 最小驗證方式 | 看到什麼才支持下一步 |
|---|---|---|---|
| 1 | batch＝1 的推論／呼叫間隙是不是主要可改善處？ | 固定同一批 pairs、token 限制與暖快取，先測 vanilla batch 1／2／4，再視峰值決定是否測 8；記錄品質與每 item wall time | 延遲下降、品質可接受且 VRAM 有餘裕，才考慮批次化調整 |
| 2 | KV 慢在哪個邊界？ | 同一批資料，比較檔案 KV、預載 CPU RAM KV、vanilla；分開記錄 load、等待、copies 與 generation | 檔案→RAM 明顯變快才支持改善 cache 供應；不能只看 thread-sum |
| 3 | 預先建 KV 的成本能否被跨查詢攤提？ | 固定 cache 狀態，比較冷建置與多題重用；把建置成本單列 | 重用後的整體時間有收益，才考慮建立時機與保留策略 |
| 4 | GPU 是否真的受 VRAM 頻寬或算力限制？ | 在代表性 prefill／decode 上補充可取得的硬體指標，或先檢查完整 CPU／CUDA timeline | 有頻寬／算力／同步證據，才決定 kernel、排程或搬送優化方向 |

第一階段只做量測，不直接換 backend、加 MoE 或模型 offload。更換 batch、保留 KV 等都仍需確認上游語義、品質與峰值，不能先宣稱加速。

## 7. 這份結果能支持哪些結論？

**已量到：**正式執行佔 70.7%；當前容量有餘裕；正式推論沒有走 KV；候選 KV 比 vanilla 慢；顯式搬送的記錄區間相對很小。

**值得驗證：**batch＝1 的固定開銷、CPU 端 cache 整理與細碎搬送、重複 prefill、cache 準備成本的攤提。

**不能下結論：**純 compute-bound、整場 CPU-bound、VRAM bandwidth-bound、SSD bandwidth-bound、換大 GPU／更多 RAM 一定加速、KV 在任何情況都沒用。

量測限制：每資料量只有一輪；未量未開 profiling 的對照，儀器開銷未知；代表 trace 不是全程；約一秒資源採樣可能漏峰值；沒有 Nsight Unified Memory faults；cgroup／RSS／VRAM 口徑不能相加。728 篇與 100 篇 cache 狀態不同。8B silver 的 F1＝0.9666 是模型間一致性，不是人工正確率。原 manifest 沒有記錄 image digest／source revision，不能事後補成已知版本。

原始結果已還原並驗證 249 檔；本報告另核對主 run 的 36 個分析輸入 hashes。沒有重跑推論、沒有更動目前遠端 60 題實驗。資料來源：[時間與資源摘要](analysis_summary.json)、[請求明細](requests.csv)、[區間明細](phase_spans.csv)、[候選延遲](candidate_latency.csv)、[完整技術附錄](technical_appendix.html)。
