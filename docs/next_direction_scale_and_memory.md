# 下一階段研究方向（草案）：放大工作量 × 限制記憶體

> 給協作的 AI 助理／組員閱讀。這是**待與指導教授討論的方向草案**，不是已確認的實驗計畫。
> 開始前請先讀 `AGENTS.md`、`stretto-results/analysis/report.md`、`stretto-results/batch_sweep_1_64/report.md`，以 repository 原始碼與既有量測為準。

## 1. 為什麼要換方向

目前 baseline（RTX 6000 Ada 48GB、Llama-3.2-3B＋3.1-8B、BF16、Rotowire 728 篇單題）**沒有記憶體容量壓力**：

- 整卡 VRAM 採樣峰值：batch 1 約 23.4 GiB，batch 64 約 37.7 GiB（48 GiB 卡）。
- 主要耗時是正式推論（單題查詢約 70.7%），其中 8B **prefill** 是最大區塊；batch 加大後 decode 大幅下降、prefill 因 padding 上升（batch 64 張量 token 為 batch 1 的 1.80×）。

但我們的研究興趣是**記憶體管理／資源受限平台（邊緣裝置、AI PC）**。現有結果反而指出記憶體問題會出現在哪：**文件 KV cache**。

- 同一篇報導平均對應約 6.5 個球員—報導 item（4,699 ÷ 728），vanilla 會重複 prefill 同一上下文（每 item 約 472 token）。
- KV 候選確實讓 prefill input token 減少約 89%（97,100 → 10,620，候選 200 items），但載入、反序列化、搬送等流程讓整體 request 反而比 vanilla 慢，optimizer 最後選 vanilla。
- 單題時 KV 準備（約 203 秒）沒有回收；**尚未驗證跨查詢重用後是否划算**。
- KV cache 大小隨文件數／長度線性成長；目前 cache 目錄約 15.8 GiB（含舊 cache，不是本次新增量）。

## 2. 兩個方向

### 方向 3：放大工作量（讓記憶體壓力自然出現）
目的：在更接近實際使用的規模下，觀察 KV cache 的成本能否被攤提，以及什麼規模下 KV 放不進 GPU。

可能做法（需先確認上游支援與成本）：
- 多題查詢共用同一批文件（例如既有 `ROTOWIRE_QUERIES`／先前 60 題工作負載），比較「每題重建 KV」vs.「建一次、多題重用」。
- 逐步增加文件數或改用較長文件的資料集，記錄 KV 總大小與 VRAM／RAM／磁碟占用如何成長。

### 方向 4：限制記憶體（模擬資源受限裝置）
目的：在相同模型、資料、設定下，只改變可用記憶體，觀察瓶頸如何轉移。

可能做法：
- 在 backend 程序內限制 VRAM（例如 `torch.cuda.set_per_process_memory_fraction()`），依序測幾個上限（例如 24／16／12 GiB，實際檔位依峰值量測決定）。需先確認兩個模型是否在不同程序、各自要分配多少。
- 觀察：何時 OOM、何時需要把 KV 放 CPU RAM／SSD、何時模型無法共存。
- 筆電（RTX 4060 8GB／RAM 16GB）只作為後續可行性測試；8B BF16 放不下，須換模型組合或量化，結果不能直接與 baseline 比較。

### 兩者結合後的核心問題
> 在記憶體受限、資料量較大時，**重用 KV 省下的計算**是否大於**存放與搬移 KV（GPU／CPU RAM／SSD）的成本**？KV 應放在哪一層、何時建、何時淘汰？

## 3. 第一階段只做量測

依 `AGENTS.md` 原則：先量測、不宣稱加速、不先改 backend。建議至少記錄：

- 查詢外層 `wall_s`、正式 backend request wall（勿把內部 `component_times` 直接相加，見 51 題分析的 `SimulatedClock` 問題）
- KV 建置時間、KV 總大小、每篇 KV 大小、存放位置（GPU／RAM／檔案）
- KV 載入／反序列化／H2D 搬送時間，與 vanilla prefill 時間對照
- VRAM 峰值（注意 1 秒採樣可能漏峰值）、RSS／PSS、OOM 或錯誤
- optimizer 選擇的 plan（KV 或 vanilla）以及原因
- 品質：固定同一份 reference，避免 reference 隨設定改變

需要強制 KV／vanilla 對照時，須明確控制，不要只依賴 optimizer 自選；cache 冷／暖狀態也要固定並記錄。

## 4. 待確認事項（請先回報，不要自行假設）

1. 上游是否支援多題共用同一份 KV cache？cache key／namespace 如何決定？
2. 兩個模型與 KV backend 分別在哪些程序？VRAM 上限要設在哪裡才有效？
3. KV 從檔案載入的實際路徑與可調參數（如 `kv_cache_pin_gb`）？
4. 放大資料量時的磁碟需求估計，與租機成本。
5. 是否先與指導教授確認方向再動手。
