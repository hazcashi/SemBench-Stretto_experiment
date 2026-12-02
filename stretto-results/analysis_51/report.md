# 已停止的 51 題實驗：結果、瓶頸與限制

**主要結論：51 題有完整結果，50 題同時達到 precision／recall ≥ 0.9。正式推論成本仍以 8B vanilla 為主；這批確實有使用 KV 和雙模型 cascade，但沒有顯示顯存容量不足。**

這是原本 60 題中的前 51 題；第 52 題未完成，第 53～60 題未跑。題庫不是隨機截取，因此不能把這份部分結果當成完整 60 題或整篇論文的結論。它也不是後來啟動的 batch＝1／2／4 實驗。

## 1. 哪些結果可以信任？

51 個 `completed.json` 都是完整評分的 checkpoint，benchmark／silver CSV 的 SHA256 全部驗證通過；沒有使用失敗或未評分輸出湊數。每題只取最後成功那次的資料，排除先前失敗嘗試與重跑副本。原始封存大小 804,912,456 bytes，SHA256 為 `8dcb8f3e4bf97ea557ddb4dc52eae45c18d5744afed5b4a715d622bad2bf5427`。

這 51 題來自五次執行，不能宣稱是同一份未修改環境連續跑完：

| 執行版本 | 完成題數 | 題號 |
|---|---:|---|
| 原始流程 | 5 | 1–5 |
| 原始流程重新啟動 | 5 | 6–10 |
| 加診斷紀錄 | 3 | 11–13 |
| Recovery v1：清理時重建索引 | 8 | 14–21 |
| Recovery v2：暫存 metadata scan | 30 | 22–51 |

v1 修正了 metadata 清理時卡住，但後來 embedding INSERT 仍出現 SIGSEGV；v2 改讓暫存 metadata 用原有 cosine SQL scan。這會改變實體查找路徑，與近似索引的邊界結果也可能不同。**版本之間題目也不同，不能直接比較平均時間來宣稱修正帶來加速。** 本次停止是使用者要求改跑 batch 對照，不是 51 題已代表全部完成。

## 2. 品質：整體高，但不是每題都達標

| 指標 | 結果 |
|---|---:|
| 同時達到 precision／recall ≥ 0.9 | **50／51（98.04%）** |
| Macro precision（每題等權） | 0.9990 |
| Macro recall（每題等權） | 0.9858 |
| Macro F1（每題等權） | 0.9922 |
| 唯一未達標題目 | 第 2 題：precision＝1.0000，recall＝0.8917，F1＝0.9428 |

![逐題品質](quality.png)

這裡的品質是對 **8B vanilla silver reference** 的列級結果集合一致性，不是人工正確率，也不是整個實驗的 micro-average。Planner 對 51 題都記錄 `guarantee_met=true`，實際仍有一題未達目標；統計估計不是逐題必中的承諾。本樣本有版本混合、截斷與題型相依，不能用 50／51 單獨證明理論統計保證已驗證。

## 3. 時間：花最多的是哪裡？

| 實測口徑 | 累計 |
|---|---:|
| 51 題 benchmark `wall_s` | **12.32 小時** |
| 額外 8B reference | 9.62 小時 |
| 兩者合計 | 21.94 小時 |
| 一次性的產題前置統計 | 2.41 小時 |

平均每題 benchmark **14.49 分鐘**，中位數 **13.00 分鐘**。上述只加總成功題目的計時，不含失敗嘗試、卡住等待、啟動檢查等，不能當成實際租機時數。Reference 是評測附加工作，也不能整段當成使用者查詢成本。

![逐題耗時](time.png)

| 題型 | 完成題數 | 平均查詢分鐘 | 中位數分鐘 |
|---|---:|---:|---:|
| 球隊 | 30 | 10.62 | 9.71 |
| 球員 | 21 | 20.02 | 18.60 |

球員查詢與球隊查詢的 join 展開量、條件與抽取數量不同；後面較慢不一定是跑久了記憶體洩漏。尚未完成的 9 題也全在後段，不能直接用目前平均外推總時間。

### 計時陷阱：內部 phase 不全是純 wall time

| 內部回報 phase（可能含 LLM 快取耗時補記） | 累計小時 |
|---|---:|
| 設定 | 1.77 |
| 候選抽樣 | 2.69 |
| Optimizer 求解 | 0.65 |
| 正式 execution | 7.49 |

程式 `LargeLanguageModel.invoke_with_runtime_and_cost()` 在回覆快取命中時，會把先前 runtime 加入 `SimulatedClock`；`measure()` 記錄的是真實經過時間加這個補記。封存 log 也實際出現 `Using cached response`。因此即使本地 3B／8B 仍然真實推論，設定／metadata 的快取回覆仍會影響 phase 時間。

這 51 題的上述 phase 總和，比外層實測 wall 累計多 **17.15 分鐘**。沒有完整逐次 credit 差額，不能把這些欄位直接相加畫成「百分之百 wall 分解」，也不能全說成量測雜訊。本報告的總時間以外層 `wall_s` 為主，內部 phase 僅作定位線索。

### 直接看模型請求，8B vanilla 是主要成本

完成題目的正式 execution backend request 實測合計 **7.46 小時**，約相當於查詢 wall 總和的 60.5%。這是模型服務 request 時間，包含前後處理與 profiling；不是純 CUDA kernel 時間，也不能再加回查詢 wall。

| 正式執行路徑 | 使用它的題數（可重疊） | request 累計小時 |
|---|---:|---:|
| 8B vanilla | 51 | 6.67 |
| 3B KV | 11 | 0.45 |
| 3B vanilla | 9 | 0.34 |
| 8B KV | 0 | 0.00 |

![正式模型請求成本](models.png)

**8B vanilla 佔正式模型 request 時間的 89.4%。** 這是目前最明確的主要工作段，優先檢查其抽取批次效率與重複 prefill，比先優化幾十秒的 optimizer 更有依據。它不代表已證明 GPU compute-bound；batch＝1 的框架調度、同步與顯存頻寬仍需額外證據。

最慢五題如下；reference 時間沒有混入查詢分鐘：

| 題號 | 題型 | 原題語意操作 | 查詢分鐘 | 正式 backend request 分鐘 |
|---|---|---|---:|---:|
| 44 | 球員 | 2 抽取＋1 篩選 | 33.90 | 23.73 |
| 42 | 球員 | 2 抽取＋1 篩選 | 28.08 | 17.76 |
| 47 | 球員 | 1 抽取＋2 篩選 | 26.92 | 15.21 |
| 41 | 球員 | 2 抽取＋1 篩選 | 25.51 | 17.31 |
| 43 | 球員 | 2 抽取＋1 篩選 | 23.64 | 19.08 |

## 4. KV 與 cascade：這批真的有用到

| 判斷方式 | 題數 |
|---|---:|
| 最終計畫含 KV operator | 11 |
| 正式 execution 的 backend 確實收到 KV 資料 | **11** |
| 正式 execution 同時使用 3B 與 8B | 17 |
| 同一類 operator、同一正規化條件的 3B／8B 都有非零輸入 | 15 |

最後一列是根據執行事件與條件文字識別的 cascade 證據；不只是看到 plan 裡有兩個模型就算。它不量測路由最佳性，也不等於已證明 cascade 的加速。

例如第 1 題「是否贏球」篩選：3B 實際接收 1309 列；8B 實際接收 43 列。這支持部分資料由便宜階段處理，再交給 8B 補查。不要把同一題不同欄位各用一個模型，也全部算成同一個 cascade。

本批與先前 points／assists 單題不同：**KV 這次確實有進入正式執行，不再只是候選試跑。** 但沒有同一題「關 KV／開 KV」的配對對照，也沒有單模型與 cascade 的公平消融，不能用使用率直接宣稱 KV／cascade 讓查詢快了多少。

## 5. 記憶體有沒有成為主要瓶頸？

只在完成題目的 benchmark `query_start` 到 `query_end` 事件窗口配對約一秒資源採樣，排除 reference、啟動與未完成嘗試：

| 觀測指標 | 峰值 |
|---|---:|
| 整卡 VRAM | **23.38 GiB／約 48 GiB** |
| 程序 RSS 加總 | 7.00 GiB |
| 程序 PSS 加總 | 5.76 GiB |
| 可見 cgroup 記憶體 | 48.44 GiB |

![記憶體採樣](memory.png)

沒有接近用滿顯存的證據。RSS 可能重複計共享頁，PSS 是另一種分攤口徑，cgroup 還含檔案快取，三者不可相加。也不能拿 cgroup 數字說模型本身需要那麼多 RAM。一秒採樣仍可能漏掉尖峰，這不保證較小顯卡或較大 batch 一定可用。

已完成題目的 backend 紀錄中，未見 HTTP ≥400 或 `n_errors>0`；過去的主要停頓／崩潰證據在 metadata 資料庫，而不是這些題目的 CUDA OOM。**容量有餘裕，不等於 VRAM 頻寬、CPU 整理或 KV 供應沒有瓶頸。** 本次沒有完整硬體頻寬／SM 指標，仍不能把問題定性為 bandwidth-bound、CPU-bound 或純算力不足。

## 6. 執行過程有哪些問題？

1. 歷史上發生過 API timeout、metadata 清理原生卡住、embedding INSERT segmentation fault。成功 checkpoint 與失敗嘗試分開；這些故障不能寫成一般查詢正常耗時，也不能因最後能續跑就隱藏。
2. v2 完成題目的 log 中，Python 抽取候選無法取得 observation 共 **20 次**。這是被跳過的候選，不是同樣數量的整題失敗；但候選集合受影響。
3. v2 的完成題目中，日期型別 `datetime64[ns]` 使部分 `TraditionalFilter` profiling 失敗，共 **31 次**、涉及 **21 題**。後續仍能執行，不代表它是可忽略的正確性／比較限制。第 52 題的訊息未算進這個統計。
4. 內部 phase 包含快取 runtime 補記；不能拿它們當全真實 wall 的分解。新批次比較也應同時報外層 wall 與實際 backend 紀錄。
5. v2 成功題目的清理紀錄共 60 次，中位數 0.183 秒、最大 0.366 秒；沒有再把清理卡死當成正常模型推論。

## 7. 研究上可以怎麼用這份部分結果？

最有根據的方向是：**先看 8B vanilla 的大量抽取工作，再看 batch 與文件重用；保留 metadata 相容性與候選失敗的限制。** 目前正在跑的 batch＝1／2／4 是正常完整流程，optimizer 也可能改變方案，應比較實際 plan、品質與 cache 狀態；不能只看三個總時間就宣稱 batch 的純因果加速。

這份資料可以當作瓶頸觀察與相容性診斷，尚不是統一版本、完整題庫、重複試驗的正式效能結論。51 題有清楚 provenance，但依然有截斷、版本混合、candidate failures、silver labels 與 profiling overhead 未獨立量測等限制。不能拿未配對的 reference wall 直接當公平 speedup baseline，也不能把 98.04% 達標率當成一般自然語言問題的成功率。

明細：[逐題 CSV](per_query.csv)、[正式 backend requests](execution_requests.csv)、[正式 operator 事件](execution_operators.csv)、[完整摘要與輸入 hashes](summary.json)。本報告只讀本機封存，未呼叫模型／API，也未改動遠端執行中的 batch 實驗。
