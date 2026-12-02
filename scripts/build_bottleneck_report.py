"""Rebuild the focused offline report from the archived single-query measurements.

Requires matplotlib and markdown-it-py. No GPU, model download, or API calls.
Run after: python scripts/restore_results.py
"""
import base64
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stretto-results/analysis"
SUMMARY = json.loads((OUT / "analysis_summary.json").read_text(encoding="utf-8"))
MAIN = next(r for r in SUMMARY["overview"] if r["reports"] == 728)
SMALL = next(r for r in SUMMARY["overview"] if r["reports"] == 100)
COMP = next(r for r in SUMMARY["query_components"] if r["reports"] == 728)
RUN = ROOT / "stretto-results/results" / MAIN["run_id"]


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


PHASES = rows("phase_spans.csv")
CANDIDATES = rows("candidate_latency.csv")
REQUESTS = rows("requests.csv")


def phase(role, route, name, field, phase_name="profiling"):
    return sum(float(r[field] or 0) for r in PHASES
               if r["reports"] == "728" and r["stage"] == "benchmark"
               and r["phase"] == phase_name and r["role"] == role
               and r["route"] == route and r["name"] == name)


def candidate(role, route):
    return next(float(r["mean_request_wall_per_item_s"]) for r in CANDIDATES
                if r["reports"] == "728" and r["role"] == role and r["route"] == route)


def verify_inputs():
    inputs = json.loads((OUT / "analysis_inputs.json").read_text(encoding="utf-8"))
    verified = 0
    for relative, expected in inputs.items():
        if not relative.startswith(MAIN["run_id"] + "/"):
            continue
        path = ROOT / "stretto-results/results" / relative
        assert path.is_file(), f"Restore raw results first: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"], path
        verified += 1
    assert abs(sum(v for k, v in COMP.items() if k != "reports") - MAIN["query_wall_s"]) < .01
    assert MAIN["result_rows"] == 4699
    return verified


def charts():
    font = Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white",
                         "savefig.facecolor": "white", "axes.unicode_minus": False})
    groups = [("正式資料執行", COMP["Execution"], "#126b67"),
              ("建立文件 KV", COMP["Cache preparation"], "#d88b32"),
              ("候選抽樣推論", COMP["Candidate sampling"], "#497fa4"),
              ("Optimizer 求解", COMP["Optimizer solve"], "#8197a4"),
              ("API／operator 設定", COMP["Configuration"], "#a7b3ba"),
              ("其他工作", COMP["Other tuning"] + COMP["Other query work"], "#c9d0d4")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, (name, value, color) in enumerate(groups):
        ax.barh(i, value, color=color, height=.58)
        ax.text(value + 12, i, f"{value:.1f} 秒 · {value/MAIN['query_wall_s']:.1%}", va="center", fontsize=10)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1160)
    ax.set_xlabel("秒；各列互不重複計時，合計 1,284.7 秒")
    ax.set_title("單題查詢的時間，70.7% 在正式執行", loc="left", pad=16, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "bottleneck_time.png", dpi=150)
    plt.close(fig)

    total = max(float(r["gpu_total_gib"]) for r in rows("resource_samples_728.csv"))
    peak = MAIN["gpu_sample_peak_gib"]
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.barh(0, total, color="#e7ecef", height=.5)
    ax.barh(0, peak, color="#126b67", height=.5)
    ax.text(peak / 2, 0, f"整卡採樣峰值 {peak:.2f} GiB", color="white", ha="center", va="center")
    ax.text((total+peak)/2, 0, f"約 {total-peak:.2f} GiB 未使用", ha="center", va="center")
    ax.set_xlim(0, total)
    ax.set_yticks([])
    ax.set_xlabel("GiB；約一秒採樣，會漏掉瞬間峰值；不是模型權重大小")
    ax.set_title("顯存容量沒有接近用滿", loc="left", pad=14, weight="bold")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bottleneck_memory.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ticks, labels = [], []
    for i, role in enumerate(("small", "large")):
        for j, (route, label, color) in enumerate((("vanilla", "Vanilla", "#126b67"),
                                                  ("kv", "壓縮 KV", "#d88b32"))):
            value = candidate(role, route) * 1000
            position = i * 3 + j
            ax.barh(position, value, height=.66, color=color)
            ax.text(value+3, position, f"{value:.1f} ms", va="center", fontsize=10)
            ticks.append(position)
            labels.append(f"{'3B' if i==0 else '8B'} · {label}")
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 220)
    ax.set_xlabel("候選 request wall ÷ items；每模型每路徑 200 items；非完整單題延遲")
    ax.set_title("候選抽樣：KV 路徑端到端反而較慢", loc="left", pad=15, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "bottleneck_kv.png", dpi=150)
    plt.close(fig)
    return total


def main():
    verified = verify_inputs()
    total = charts()
    prefill = SUMMARY["actual_execution_gpu_intervals_s"]["prefill"]
    decode = SUMMARY["actual_execution_gpu_intervals_s"]["decode"]
    copies = sum(SUMMARY["actual_execution_gpu_intervals_s"][k] for k in ("h2d", "d2h"))
    request_rows = [r for r in REQUESTS if r["reports"] == "728" and r["stage"] == "benchmark" and r["phase"] == "execution"]
    assert len(request_rows) == 2 and all(int(r["n_items"]) == 4699 and r["route"] == "vanilla" for r in request_rows)
    models = {r["role"]: float(r["elapsed_s"]) for r in request_rows}
    kv_rows = []
    for role, name in (("small", "3B"), ("large", "8B")):
        kv_rows.append(f"| {name} | {candidate(role,'vanilla')*1000:.1f} ms | {candidate(role,'kv')*1000:.1f} ms | {candidate(role,'kv')/candidate(role,'vanilla'):.2f} 倍 |")
    prefill_rows = []
    for role, name in (("small", "3B"), ("large", "8B")):
        vanilla = phase(role, "vanilla", "vanilla_prefill", "gpu_elapsed_s")
        cached = phase(role, "kv", "cached_query_prefill", "gpu_elapsed_s")
        prefill_rows.append(f"| {name} | {vanilla:.2f} 秒 | {cached:.2f} 秒 | {(vanilla-cached)/vanilla:.1%} |")
    md = f"""# 上次單題實驗：記憶體與整體瓶頸

先看結論：這次沒有顯示顯存／RAM 容量不足。最主要的耗時是把 4,699 組球員與報導，逐組交給模型抽取兩個欄位；KV 候選另外暴露了載入、反序列化與細碎搬送成本。至於 GPU 是否受 VRAM 頻寬限制，目前證據不足。

這份報告只分析 **2026-10-22 的一個固定查詢**，以 728 篇為主、100 篇為對照。不是目前正在執行的 60 題，也不把新一輪的資料庫崩潰混進本輪瓶頸。環境為 RTX 6000 Ada 48GB、3B＋8B、BF16、LLM batch＝1、請求並行度＝1。

## 1. 先弄清楚「一題」有多少工作

題目是：把球員、比賽與報導 join 起來，再為每個球員抽出 points 和 assists。728 篇報導並不等於只做 728 次判斷；join 後共有 **4,699 個球員—報導組合**。

| 正式執行實際做的事 | 工作量 | Backend request wall |
|---|---:|---:|
| 3B vanilla 抽 points | 4,699 items | {models['small']:.1f} 秒（{models['small']/60:.2f} 分鐘） |
| 8B vanilla 抽 assists | 4,699 items | {models['large']:.1f} 秒（{models['large']/60:.2f} 分鐘） |

這是 **9,398 個抽取 items**，不是 9,398 次 OpenAI API 呼叫。正式 execution 的 backend 紀錄是兩個大 request，服務內部用 batch＝1 逐筆推論。計畫裡也有 points 的 8B fallback，但本次正式執行沒有資料送到那一階段；不能稱為已驗證每筆資料的雙模型 cascade 加速。

兩模型依序服務這兩個抽取階段，不代表兩個模型同時把 GPU 算滿。8B 那個 request 約佔正式執行時間的 {models['large']/MAIN['execution_s']:.1%}，是值得先檢查的主要工作段。

## 2. 整體瓶頸：不要把 41.72 分鐘都算成查詢

| 時間口徑 | 耗時 | 怎麼解讀 |
|---|---:|---|
| 真正 benchmark 查詢 | **{MAIN['query_wall_s']/60:.2f} 分鐘** | 準備候選、建立 KV、抽樣最佳化、正式執行等 |
| 額外 8B silver reference | {MAIN['reference_wall_s']/60:.2f} 分鐘 | 為評分另跑的參考答案，不是使用者每次都要付的成本 |
| 其他整輪工作 | {(MAIN['run_wall_s']-MAIN['query_wall_s']-MAIN['reference_wall_s'])/60:.2f} 分鐘 | 啟動檢查等未逐項歸因的剩餘時間 |
| 整輪總計 | {MAIN['run_wall_s']/60:.2f} 分鐘 | 含評測附加工作，不能直接當單題服務延遲 |

![單題時間分解](bottleneck_time.png)

**第一大項：正式執行 {COMP['Execution']:.1f} 秒，佔查詢 70.7%。** 候選設定和 optimizer 不是目前最大的時間來源。只加速 optimizer 的 28.2 秒，無法解決 15.13 分鐘的正式推論。

**第二大項：文件 KV 準備 {COMP['Cache preparation']:.1f} 秒，佔 15.8%。** 這輪在選出最終方案之前，已為兩模型各建立 728 篇 cache。它們有供候選試跑使用，但正式執行最終選了 vanilla。這表示本輪先付了 cache 準備成本，卻沒有在正式執行回收；未證明跨查詢重用後仍然不划算。

**第三大項：候選抽樣 {COMP['Candidate sampling']:.1f} 秒，佔 {COMP['Candidate sampling']/MAIN['query_wall_s']:.1%}。** 這是 optimizer 試跑候選的時間；不要再把包含它的 tuning 整段加一次。圖中已拆成互不重複的時間。

## 3. 記憶體瓶頸：容量、搬送、頻寬是三件事

### A. 容量是否不夠？目前沒有這個證據

![整卡顯存峰值與容量](bottleneck_memory.png)

| 量測口徑 | 728 篇觀測值 | 可以說什麼／不能說什麼 |
|---|---:|---|
| 整卡 VRAM 採樣峰值 | **23.35 GiB／{total:.2f} GiB** | 約使用 {MAIN['gpu_sample_peak_gib']/total:.1%}；batch＝1 沒有接近用滿，但一秒採樣會漏尖峰 |
| 所有程序 RSS 加總峰值 | 17.12 GiB | 包含載入與 smoke 階段；共享頁可能重複算，不是模型權重本身 |
| benchmark 階段 RSS 加總峰值 | 6.56 GiB | 與全生命週期峰值不同；不能把兩個數字相加 |
| cgroup 記憶體峰值 | 42.00 GiB | 包括檔案 page cache 等其他計帳；不能說程式需要 42 GiB 私有 RAM |
| cache 目錄結束大小 | 約 15.84 GiB | 含先前 cache，不能當此次新增量，也不是常駐 RAM 大小 |

100 篇與 728 篇的整卡顯存峰值幾乎一樣：23.32 → 23.35 GiB。這符合「模型常駐 GPU、每次只處理一小批」的模式：資料變多主要增加執行次數，沒有把整份資料一次塞進 VRAM。**目前沒有必要先把方向定成買更多顯存或做模型 offload。** 但也不能反過來保證 24GB 卡一定能跑，或 batch 放大後仍不會 OOM。

### B. CPU↔GPU 搬送是否拖慢正式執行？沒有主導證據

正式 execution 記錄的顯式 H2D＋D2H GPU intervals 合計 **{copies:.2f} 秒**；正式執行則為 907.63 秒。兩者尺度相差很大，沒有證據顯示當時被 PCIe 搬送時間主導。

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
{chr(10).join(kv_rows)}

這不是說 KV 完全沒省工作。看同一候選階段的 forward 紀錄，200 items 的 prefill intervals 確實下降：

| 模型 | Vanilla prefill | Cached-query prefill | 下降幅度 |
|---|---:|---:|---:|
{chr(10).join(prefill_rows)}

兩模型的 prefill input-token 計數都從 97,100 降到 10,620，減少約 89%。但重用 KV 仍要讀取已有 KV、做 attention、補算問題和 decode；**少補算 89% token，不等於整個 request 快 89%。** 3B 這輪僅省約 0.38 秒 prefill interval，卻增加載入、反序列化、搬送等流程；8B 約省 5.19 秒，但整體 request 仍較慢。

因此比較可靠的結論是：**在這次短報導、batch＝1、這個 cache 實作與量測方式下，KV 的額外流程超過了省下的端到端效益。** 不同區間重疊、首批 trace 有開銷，且每路徑只有兩個 request，因此不能指定其中一段為唯一原因，也不能外推所有長文本或更大 batch 都如此。

正式執行最終沒有走 KV，所以 KV 載入不是那 907.63 秒正式執行的主要原因；它主要影響候選試跑和之前的 cache 準備成本。

## 5. 模型推論內部：現在知道到哪裡？

正式執行的 forward GPU intervals：prefill **{prefill:.1f} 秒**、decode **{decode:.1f} 秒**；prefill 佔這兩者合計的 {prefill/(prefill+decode):.1%}。這些區間含 kernel launch 間隙等，不是純 CUDA kernel 計算時間，不能再與包住它們的 generation interval 相加。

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

原始結果已還原並驗證 249 檔；本報告另核對主 run 的 {verified} 個分析輸入 hashes。沒有重跑推論、沒有更動目前遠端 60 題實驗。資料來源：[時間與資源摘要](analysis_summary.json)、[請求明細](requests.csv)、[區間明細](phase_spans.csv)、[候選延遲](candidate_latency.csv)、[完整技術附錄](technical_appendix.html)。
"""
    # Keep the earlier exhaustive report accessible, but make the focused view primary.
    for suffix in ("md", "html"):
        old = OUT / f"report.{suffix}"
        archive = OUT / f"technical_appendix.{suffix}"
        if old.exists() and not archive.exists():
            shutil.copy2(old, archive)
    (OUT / "report.md").write_text(md, encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(md)
    for filename in ("bottleneck_time.png", "bottleneck_memory.png", "bottleneck_kv.png"):
        encoded = base64.b64encode((OUT / filename).read_bytes()).decode()
        body = body.replace(f'src="{filename}"', f'src="data:image/png;base64,{encoded}"')
    css = """
    :root{color-scheme:light;font-family:'Microsoft JhengHei','Noto Sans TC',sans-serif;color:#20313b;background:#f3f5f6}
    body{margin:0}main{max-width:1000px;margin:0 auto;padding:48px 32px 80px;background:white}
    h1{font-size:32px;line-height:1.4;margin:0 0 24px;color:#153c40}h2{font-size:24px;margin:56px 0 20px;padding-top:20px;border-top:2px solid #dce8e8;color:#153c40}
    h3{font-size:19px;margin:32px 0 14px}p{line-height:1.95;margin:14px 0;font-size:16px}strong{color:#154f50}
    main>p:first-of-type{background:#eaf5f1;border-left:5px solid #126b67;padding:20px 24px;font-size:19px;line-height:1.85}
    table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.75;margin:22px 0}
    th{background:#edf3f4;text-align:left;white-space:nowrap}th,td{padding:12px 14px;border-bottom:1px solid #dfe6e8;vertical-align:top}
    td:first-child{min-width:110px}img{width:100%;height:auto;display:block;margin:24px 0;border:1px solid #eef1f2;border-radius:8px}
    a{color:#166d84;text-underline-offset:3px}code{background:#eef2f4;padding:2px 5px;border-radius:3px;font-size:.9em}
    @media(max-width:700px){main{padding:28px 18px}h1{font-size:26px}h2{font-size:21px}p{font-size:15px}table{font-size:13px;display:block;overflow-x:auto}}
    @media print{main{max-width:none;padding:0}h2{break-after:avoid}img,table{break-inside:avoid}a{color:inherit}}
    """
    page = '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>上次單題實驗：記憶體與整體瓶頸</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>'
    (OUT / "report.html").write_text(page, encoding="utf-8")
    sources = [OUT / "analysis_summary.json", OUT / "phase_spans.csv", OUT / "requests.csv", OUT / "candidate_latency.csv", RUN / "manifest.json"]
    evidence = {"scope": "2026-10-22 fixed query, 728 reports; no new inference", "raw_inputs_verified": verified,
                "execution_request_items": [int(r["n_items"]) for r in request_rows],
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (OUT / "bottleneck_report_provenance.json").write_text(json.dumps(evidence, indent=2)+"\n")
    print(f"Focused report written: {OUT / 'report.html'}")
    print(f"Raw inputs verified: {verified}; original report retained as technical_appendix.html/md")


if __name__ == "__main__":
    main()
