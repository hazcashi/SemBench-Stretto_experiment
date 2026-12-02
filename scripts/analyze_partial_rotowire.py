"""Offline analysis of the 51 verified queries in the interrupted 60-query run.

Reads downloaded evidence only. Requires matplotlib and markdown-it-py; never
connects to Vast, loads models, or changes the running batch experiment.
"""
import bisect
import collections
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from markdown_it import MarkdownIt
import base64

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "stretto-results/downloads"
COMPACT = BASE / "rotowire60-stopped-20261029-compact/results"
RAW = BASE / "rotowire60-stopped-20261029-evidence"
STATE = COMPACT / "full-rotowire60/dfd4e05053fa-profile/state"
OUT = ROOT / "stretto-results/analysis_51"
GIB = 1024 ** 3
VERSIONS = {
    "20261028T052541Z-126b9bea": "原始流程",
    "20261028T095810Z-249f114b": "原始流程重新啟動",
    "20261028T123555Z-9c72ea7d": "加診斷紀錄",
    "20261028T140751Z-93035577": "Recovery v1：清理時重建索引",
    "20261028T163139Z-89390827": "Recovery v2：暫存 metadata scan",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonlines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_csv(path, values, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def normalize(expression):
    return re.sub(r"\{[^{}]*\.([^{}.]+)\}", r"{\1}", expression or "")


def analyze():
    archive = BASE / "rotowire60-stopped-20261029.tar.gz"
    with archive.open("rb") as handle:
        archive_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    assert archive_sha == "8dcb8f3e4bf97ea557ddb4dc52eae45c18d5744afed5b4a715d622bad2bf5427"
    checkpoints = sorted(STATE.glob("query-*/completed.json"))
    assert len(checkpoints) == 51, "Use the stopped 51-query snapshot"
    queries, inputs = [], {}
    for path in checkpoints:
        row = load(path)
        assert row["metrics_status"] == "scored"
        for name, expected in row["output_sha256"].items():
            file = path.parent / name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == expected, file
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        row = dict(row)
        row["number"] = row["query_index"] + 1
        row["version"] = VERSIONS[row["source_run_id"]]
        row["domain"] = "球隊" if row["query"].startswith("{teams.") else "球員"
        semantic = row["query"].split(" -- ")[2:]
        row["semantic_operators"] = len(semantic)
        row["maps"] = sum("extract" in step.lower() for step in semantic)
        row["filters"] = len(semantic) - row["maps"]
        plan = [op for pipeline in row["tuned_pipelines"] for op in json.loads(pipeline)]
        row["planned_kv"] = any("cr0.8" in op["operator"] for op in plan)
        row.update(execution_request_wall_s=0., used_kv=False, used_small=False, used_large=False,
                   actual_cascade=False, gpu_peak_gib=0., rss_peak_gib=0., pss_peak_gib=0.,
                   cgroup_peak_gib=0., gpu_util_sum=0., memory_samples=0)
        queries.append(row)
    by_key = {(q["source_run_id"], q["query_index"]): q for q in queries}
    by_text = {(q["source_run_id"], q["query"]): q for q in queries}
    requests, operators, windows, errors = [], [], collections.defaultdict(list), []
    for run in VERSIONS:
        root = RAW / "results" / run
        for filename in ("events.jsonl", "resources.jsonl"):
            path = root / filename
            with path.open("rb") as handle:
                inputs[str(path.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
        for path in root.glob("*_requests.jsonl"):
            inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            role = path.name.split("_")[0]
            for record in jsonlines(path):
                key = run, record.get("query_index")
                if key not in by_key:
                    continue  # Ignore failed attempts, setup, and the unfinished Q52.
                stats = record.get("inference_stats") or {}
                if record.get("status", 200) >= 400 or stats.get("n_errors", 0):
                    errors.append({"query": key[1]+1, "run": run, "status": record.get("status")})
                if record.get("stage") != "benchmark" or record.get("phase") != "execution":
                    continue
                assert record["path"] in ("/text_qa", "/text_qa_join")
                assert stats.get("n_items", 0) > 0
                row = by_key[key]
                route = "vanilla" if stats.get("vanilla") else "KV"
                row["execution_request_wall_s"] += record["elapsed_s"]
                row["used_kv"] |= route == "KV"
                row["used_small"] |= role == "small"
                row["used_large"] |= role == "large"
                requests.append({"query": row["number"], "source_run_id": run,
                                 "role": role, "route": route, "seconds": record["elapsed_s"],
                                 "items": stats.get("n_items"), "endpoint": record["path"],
                                 "prefill_s": record.get("prefill_s"), "decode_s": record.get("decode_s"),
                                 "peak_allocated_bytes": record.get("peak_allocated_bytes"),
                                 "peak_reserved_bytes": record.get("peak_reserved_bytes")})
        active = None
        for event in jsonlines(root / "events.jsonl"):
            data = event["data"]
            if event["type"] == "query_start":
                active = {"query": data.get("query"), "role": data.get("role"), "start": event["t"]}
            elif event["type"] == "operator_run" and active and active["role"] == "sweep" and data.get("phase") == "execution":
                row = by_text.get((run, active["query"]))
                if row:
                    operators.append({"query": row["number"], "source_run_id": run, **data,
                                      "normalized_expression": normalize(data.get("step_expression"))})
            elif event["type"] == "query_end" and active:
                row = by_text.get((run, active["query"]))
                if row and active["role"] == "sweep":
                    windows[run].append((active["start"], event["t"], row["query_index"]))
                active = None
        windows[run].sort()
        starts = [w[0] for w in windows[run]]
        for sample in jsonlines(root / "resources.jsonl"):
            pos = bisect.bisect_right(starts, sample["at"]) - 1
            if pos < 0 or sample["at"] > windows[run][pos][1]:
                continue
            row = by_key[(run, windows[run][pos][2])]
            row["memory_samples"] += 1
            row["rss_peak_gib"] = max(row["rss_peak_gib"], sample["process_tree_rss_bytes"] / GIB)
            row["pss_peak_gib"] = max(row["pss_peak_gib"], sum(p.get("pss_bytes") or 0 for p in sample["processes"]) / GIB)
            row["cgroup_peak_gib"] = max(row["cgroup_peak_gib"], (sample.get("cgroup_memory", {}).get("used_bytes") or 0) / GIB)
            fields = next(csv.reader(io.StringIO(sample.get("gpu_csv", ""))), [])
            if len(fields) == 5:
                row["gpu_peak_gib"] = max(row["gpu_peak_gib"], float(fields[2].strip().split()[0]) / 1024)
                row["gpu_util_sum"] += float(fields[4].strip().split()[0])
    for row in queries:
        row["both_models"] = row["used_small"] and row["used_large"]
        row["gpu_util_mean_pct"] = row["gpu_util_sum"] / row["memory_samples"] if row["memory_samples"] else None
        groups = collections.defaultdict(set)
        for op in operators:
            if op["query"] != row["number"] or not op.get("n_input_rows"):
                continue
            model = op.get("model_name", "")
            role = "small" if "3.2-3B" in model else "large" if "3.1-8B" in model else None
            if role:
                groups[(op["operation_class"], op["normalized_expression"])].add(role)
        row["actual_cascade"] = any(len(roles) == 2 for roles in groups.values())
        row["reported_phase_sum_s"] = sum(row[k] or 0 for k in ("configuring_s", "candidate_sampling_s", "optimizer_solve_s", "execution_s"))
        row["reported_phase_minus_wall_s"] = row["reported_phase_sum_s"] - row["wall_s"]
    # Count recoverable candidate problems only where the v2 log covers a completed query.
    candidate_errors, date_errors, cleanups = collections.Counter(), collections.Counter(), []
    current = None
    console = RAW / "diagnosis/recovery-v2-console.log"
    for line in console.open(encoding="utf-8"):
        match = re.match(r"\[(\d+)/60\] benchmark", line)
        if match:
            current = int(match[1])
        if current is None or current > 51:
            continue
        if "failed to get observation" in line:
            candidate_errors[current] += 1
        if "failed to profile. Skipping." in line and "datetime64" in line:
            date_errors[current] += 1
        match = re.search(r"cleanup complete seconds=([\d.]+)", line)
        if match:
            cleanups.append(float(match[1]))
    summary = {
        "scope": "51/60 completed queries only; incomplete Q52 and Q53-60 excluded",
        "archive_sha256": archive_sha,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "query_count": len(queries), "source_run_counts": dict(collections.Counter(q["source_run_id"] for q in queries)),
        "wall_s": sum(q["wall_s"] for q in queries),
        "reference_wall_s": sum(q["reference_wall_s"] for q in queries),
        "preparation_s": load(STATE / "progress.json")["preparation"]["filter_stats_wall_s"],
        "macro_precision": statistics.mean(q["precision"] for q in queries),
        "macro_recall": statistics.mean(q["recall"] for q in queries),
        "macro_f1": statistics.mean(q["f1_score"] for q in queries),
        "missed_targets": [q["number"] for q in queries if q["precision"] < .9 or q["recall"] < .9],
        "planned_kv_queries": sum(q["planned_kv"] for q in queries),
        "executed_kv_queries": sum(q["used_kv"] for q in queries),
        "both_models_queries": sum(q["both_models"] for q in queries),
        "actual_cascade_queries": sum(q["actual_cascade"] for q in queries),
        "execution_request_seconds": sum(r["seconds"] for r in requests),
        "execution_request_seconds_by_route": {}, "execution_request_queries_by_route": {},
        "backend_errors_in_completed_queries": errors,
        "gpu_peak_gib": max(q["gpu_peak_gib"] for q in queries),
        "rss_peak_gib": max(q["rss_peak_gib"] for q in queries),
        "pss_peak_gib": max(q["pss_peak_gib"] for q in queries),
        "cgroup_peak_gib": max(q["cgroup_peak_gib"] for q in queries),
        "timing_warning": "Internal phase times may include SimulatedClock credits for cached LLM replies; wall_s is the measured query wall clock.",
        "phase_excess_s": sum(q["reported_phase_minus_wall_s"] for q in queries),
        "v2_candidate_observation_failures": dict(candidate_errors),
        "v2_datetime_profile_failures": dict(date_errors),
        "v2_cleanup_seconds": {"count": len(cleanups), "max": max(cleanups, default=0), "median": statistics.median(cleanups) if cleanups else None},
        "input_sha256": inputs,
    }
    for role in ("small", "large"):
        for route in ("KV", "vanilla"):
            selected = [r for r in requests if r["role"] == role and r["route"] == route]
            key = role + "_" + route
            summary["execution_request_seconds_by_route"][key] = sum(r["seconds"] for r in selected)
            summary["execution_request_queries_by_route"][key] = len({r["query"] for r in selected})
    return queries, requests, operators, summary


def charts(queries, summary):
    font = Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "axes.unicode_minus": False})
    xs = [q["number"] for q in queries]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    wall = [q["wall_s"]/60 for q in queries]
    ref = [q["reference_wall_s"]/60 for q in queries]
    ax.bar(xs, wall, color="#126b67", label="查詢 wall")
    ax.bar(xs, ref, bottom=wall, color="#bbc9d0", label="額外 8B reference")
    ax.axvline(30.5, color="#9c6c2d", ls="--", lw=1)
    ax.set(xlabel="題號；1–30 球隊，31–51 球員；不含失敗嘗試與前置統計", ylabel="分鐘",
           title="逐題實測耗時：查詢與評分工作分開看", xticks=[1,5,10,15,20,25,30,35,40,45,51])
    ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(OUT / "time.png", dpi=145);plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.scatter(xs, [q["precision"] for q in queries], label="Precision", color="#126b67", s=30)
    ax.scatter(xs, [q["recall"] for q in queries], label="Recall", color="#c08032", s=25, marker="x")
    ax.axhline(.9, color="#a45045", ls="--", label="目標 0.9")
    ax.annotate("第 2 題 recall＝0.8917", (2,.891743119), (7,.925), arrowprops={"arrowstyle":"->"})
    ax.set(xlabel="題號；相對 8B silver，非人工正確率", ylabel="列級集合品質", ylim=(.875,1.015),
           title="50／51 題同時達到 0.9；僅第 2 題 recall 未達標")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout();fig.savefig(OUT / "quality.png", dpi=145);plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.7))
    keys = ["large_vanilla", "small_KV", "small_vanilla", "large_KV"]
    names = ["8B vanilla", "3B KV", "3B vanilla", "8B KV"]
    values = [summary["execution_request_seconds_by_route"][k]/3600 for k in keys]
    ax.barh(names, values, color=["#126b67","#c08032","#5286a4","#b8c5cb"])
    ax.invert_yaxis()
    for i, value in enumerate(values):
        ax.text(value+.1, i, f"{value:.2f} 小時", va="center")
    ax.set(xlabel="正式執行 backend request wall；不含候選採樣與 reference", xlim=(0,max(values)*1.3),
           title="正式推論成本主要集中在 8B vanilla")
    fig.tight_layout();fig.savefig(OUT / "models.png", dpi=145);plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True)
    axes[0].plot(xs, [q["gpu_peak_gib"] for q in queries], color="#126b67", marker=".")
    axes[0].axhline(47.99, color="#ad7463", ls="--", label="約 48 GiB 容量")
    axes[0].set(ylabel="整卡 VRAM（GiB）", ylim=(0,52), title="完成題目之查詢窗口的記憶體採樣；不是瞬間峰值")
    axes[0].legend(frameon=False)
    axes[1].plot(xs, [q["rss_peak_gib"] for q in queries], label="程序 RSS 加總", color="#497fa4", marker=".")
    axes[1].plot(xs, [q["pss_peak_gib"] for q in queries], label="程序 PSS 加總", color="#9c6c2d", marker=".")
    axes[1].set(xlabel="題號；不含啟動／reference／未完成嘗試；RSS／PSS 不可相加", ylabel="主機記憶體（GiB）")
    axes[1].legend(frameon=False)
    fig.tight_layout();fig.savefig(OUT / "memory.png", dpi=145);plt.close(fig)


def report(queries, requests, operators, s):
    mean = statistics.mean(q["wall_s"] for q in queries)/60
    median = statistics.median(q["wall_s"] for q in queries)/60
    slow = sorted(queries, key=lambda q:q["wall_s"], reverse=True)[:5]
    slow_rows = "\n".join(f"| {q['number']} | {q['domain']} | {q['maps']} 抽取＋{q['filters']} 篩選 | {q['wall_s']/60:.2f} | {q['execution_request_wall_s']/60:.2f} |" for q in slow)
    version_rows = "\n".join(f"| {VERSIONS[run]} | {s['source_run_counts'][run]} | {min(q['number'] for q in queries if q['source_run_id']==run)}–{max(q['number'] for q in queries if q['source_run_id']==run)} |" for run in VERSIONS)
    model_rows = "\n".join(f"| {'3B' if role=='small' else '8B'} {route} | {s['execution_request_queries_by_route'][role+'_'+route]} | {s['execution_request_seconds_by_route'][role+'_'+route]/3600:.2f} |" for role,route in (("large","vanilla"),("small","KV"),("small","vanilla"),("large","KV")))
    phase_rows = "\n".join(f"| {label} | {sum(q[key] for q in queries)/3600:.2f} |" for key,label in (("configuring_s","設定"),("candidate_sampling_s","候選抽樣"),("optimizer_solve_s","Optimizer 求解"),("execution_s","正式 execution")))
    domains=[]
    for domain in ("球隊","球員"):
        rows=[q for q in queries if q['domain']==domain]
        domains.append(f"| {domain} | {len(rows)} | {statistics.mean(q['wall_s'] for q in rows)/60:.2f} | {statistics.median(q['wall_s'] for q in rows)/60:.2f} |")
    large_share=s['execution_request_seconds_by_route']['large_vanilla']/s['execution_request_seconds']
    # A concrete cascade example, matching the same logical expression in real executions.
    ex=[op for op in operators if op['query']==1 and op['operation_class']=='TextQaFilter']
    ex_text="；".join(f"{'3B' if '3.2-3B' in op.get('model_name','') else '8B'} 實際接收 {op['n_input_rows']} 列" for op in ex)
    md=f"""# 已停止的 51 題實驗：結果、瓶頸與限制

**主要結論：51 題有完整結果，50 題同時達到 precision／recall ≥ 0.9。正式推論成本仍以 8B vanilla 為主；這批確實有使用 KV 和雙模型 cascade，但沒有顯示顯存容量不足。**

這是原本 60 題中的前 51 題；第 52 題未完成，第 53～60 題未跑。題庫不是隨機截取，因此不能把這份部分結果當成完整 60 題或整篇論文的結論。它也不是後來啟動的 batch＝1／2／4 實驗。

## 1. 哪些結果可以信任？

51 個 `completed.json` 都是完整評分的 checkpoint，benchmark／silver CSV 的 SHA256 全部驗證通過；沒有使用失敗或未評分輸出湊數。每題只取最後成功那次的資料，排除先前失敗嘗試與重跑副本。原始封存大小 804,912,456 bytes，SHA256 為 `8dcb8f3e4bf97ea557ddb4dc52eae45c18d5744afed5b4a715d622bad2bf5427`。

這 51 題來自五次執行，不能宣稱是同一份未修改環境連續跑完：

| 執行版本 | 完成題數 | 題號 |
|---|---:|---|
{version_rows}

v1 修正了 metadata 清理時卡住，但後來 embedding INSERT 仍出現 SIGSEGV；v2 改讓暫存 metadata 用原有 cosine SQL scan。這會改變實體查找路徑，與近似索引的邊界結果也可能不同。**版本之間題目也不同，不能直接比較平均時間來宣稱修正帶來加速。** 本次停止是使用者要求改跑 batch 對照，不是 51 題已代表全部完成。

## 2. 品質：整體高，但不是每題都達標

| 指標 | 結果 |
|---|---:|
| 同時達到 precision／recall ≥ 0.9 | **50／51（98.04%）** |
| Macro precision（每題等權） | {s['macro_precision']:.4f} |
| Macro recall（每題等權） | {s['macro_recall']:.4f} |
| Macro F1（每題等權） | {s['macro_f1']:.4f} |
| 唯一未達標題目 | 第 2 題：precision＝1.0000，recall＝0.8917，F1＝0.9428 |

![逐題品質](quality.png)

這裡的品質是對 **8B vanilla silver reference** 的列級結果集合一致性，不是人工正確率，也不是整個實驗的 micro-average。Planner 對 51 題都記錄 `guarantee_met=true`，實際仍有一題未達目標；統計估計不是逐題必中的承諾。本樣本有版本混合、截斷與題型相依，不能用 50／51 單獨證明理論統計保證已驗證。

## 3. 時間：花最多的是哪裡？

| 實測口徑 | 累計 |
|---|---:|
| 51 題 benchmark `wall_s` | **{s['wall_s']/3600:.2f} 小時** |
| 額外 8B reference | {s['reference_wall_s']/3600:.2f} 小時 |
| 兩者合計 | {(s['wall_s']+s['reference_wall_s'])/3600:.2f} 小時 |
| 一次性的產題前置統計 | {s['preparation_s']/3600:.2f} 小時 |

平均每題 benchmark **{mean:.2f} 分鐘**，中位數 **{median:.2f} 分鐘**。上述只加總成功題目的計時，不含失敗嘗試、卡住等待、啟動檢查等，不能當成實際租機時數。Reference 是評測附加工作，也不能整段當成使用者查詢成本。

![逐題耗時](time.png)

| 題型 | 完成題數 | 平均查詢分鐘 | 中位數分鐘 |
|---|---:|---:|---:|
{chr(10).join(domains)}

球員查詢與球隊查詢的 join 展開量、條件與抽取數量不同；後面較慢不一定是跑久了記憶體洩漏。尚未完成的 9 題也全在後段，不能直接用目前平均外推總時間。

### 計時陷阱：內部 phase 不全是純 wall time

| 內部回報 phase（可能含 LLM 快取耗時補記） | 累計小時 |
|---|---:|
{phase_rows}

程式 `LargeLanguageModel.invoke_with_runtime_and_cost()` 在回覆快取命中時，會把先前 runtime 加入 `SimulatedClock`；`measure()` 記錄的是真實經過時間加這個補記。封存 log 也實際出現 `Using cached response`。因此即使本地 3B／8B 仍然真實推論，設定／metadata 的快取回覆仍會影響 phase 時間。

這 51 題的上述 phase 總和，比外層實測 wall 累計多 **{s['phase_excess_s']/60:.2f} 分鐘**。沒有完整逐次 credit 差額，不能把這些欄位直接相加畫成「百分之百 wall 分解」，也不能全說成量測雜訊。本報告的總時間以外層 `wall_s` 為主，內部 phase 僅作定位線索。

### 直接看模型請求，8B vanilla 是主要成本

完成題目的正式 execution backend request 實測合計 **{s['execution_request_seconds']/3600:.2f} 小時**，約相當於查詢 wall 總和的 {s['execution_request_seconds']/s['wall_s']:.1%}。這是模型服務 request 時間，包含前後處理與 profiling；不是純 CUDA kernel 時間，也不能再加回查詢 wall。

| 正式執行路徑 | 使用它的題數（可重疊） | request 累計小時 |
|---|---:|---:|
{model_rows}

![正式模型請求成本](models.png)

**8B vanilla 佔正式模型 request 時間的 {large_share:.1%}。** 這是目前最明確的主要工作段，優先檢查其抽取批次效率與重複 prefill，比先優化幾十秒的 optimizer 更有依據。它不代表已證明 GPU compute-bound；batch＝1 的框架調度、同步與顯存頻寬仍需額外證據。

最慢五題如下；reference 時間沒有混入查詢分鐘：

| 題號 | 題型 | 原題語意操作 | 查詢分鐘 | 正式 backend request 分鐘 |
|---|---|---|---:|---:|
{slow_rows}

## 4. KV 與 cascade：這批真的有用到

| 判斷方式 | 題數 |
|---|---:|
| 最終計畫含 KV operator | {s['planned_kv_queries']} |
| 正式 execution 的 backend 確實收到 KV 資料 | **{s['executed_kv_queries']}** |
| 正式 execution 同時使用 3B 與 8B | {s['both_models_queries']} |
| 同一類 operator、同一正規化條件的 3B／8B 都有非零輸入 | {s['actual_cascade_queries']} |

最後一列是根據執行事件與條件文字識別的 cascade 證據；不只是看到 plan 裡有兩個模型就算。它不量測路由最佳性，也不等於已證明 cascade 的加速。

例如第 1 題「是否贏球」篩選：{ex_text}。這支持部分資料由便宜階段處理，再交給 8B 補查。不要把同一題不同欄位各用一個模型，也全部算成同一個 cascade。

本批與先前 points／assists 單題不同：**KV 這次確實有進入正式執行，不再只是候選試跑。** 但沒有同一題「關 KV／開 KV」的配對對照，也沒有單模型與 cascade 的公平消融，不能用使用率直接宣稱 KV／cascade 讓查詢快了多少。

## 5. 記憶體有沒有成為主要瓶頸？

只在完成題目的 benchmark `query_start` 到 `query_end` 事件窗口配對約一秒資源採樣，排除 reference、啟動與未完成嘗試：

| 觀測指標 | 峰值 |
|---|---:|
| 整卡 VRAM | **{s['gpu_peak_gib']:.2f} GiB／約 48 GiB** |
| 程序 RSS 加總 | {s['rss_peak_gib']:.2f} GiB |
| 程序 PSS 加總 | {s['pss_peak_gib']:.2f} GiB |
| 可見 cgroup 記憶體 | {s['cgroup_peak_gib']:.2f} GiB |

![記憶體採樣](memory.png)

沒有接近用滿顯存的證據。RSS 可能重複計共享頁，PSS 是另一種分攤口徑，cgroup 還含檔案快取，三者不可相加。也不能拿 cgroup 數字說模型本身需要那麼多 RAM。一秒採樣仍可能漏掉尖峰，這不保證較小顯卡或較大 batch 一定可用。

已完成題目的 backend 紀錄中，未見 HTTP ≥400 或 `n_errors>0`；過去的主要停頓／崩潰證據在 metadata 資料庫，而不是這些題目的 CUDA OOM。**容量有餘裕，不等於 VRAM 頻寬、CPU 整理或 KV 供應沒有瓶頸。** 本次沒有完整硬體頻寬／SM 指標，仍不能把問題定性為 bandwidth-bound、CPU-bound 或純算力不足。

## 6. 執行過程有哪些問題？

1. 歷史上發生過 API timeout、metadata 清理原生卡住、embedding INSERT segmentation fault。成功 checkpoint 與失敗嘗試分開；這些故障不能寫成一般查詢正常耗時，也不能因最後能續跑就隱藏。
2. v2 完成題目的 log 中，Python 抽取候選無法取得 observation 共 **{sum(s['v2_candidate_observation_failures'].values())} 次**。這是被跳過的候選，不是同樣數量的整題失敗；但候選集合受影響。
3. v2 的完成題目中，日期型別 `datetime64[ns]` 使部分 `TraditionalFilter` profiling 失敗，共 **{sum(s['v2_datetime_profile_failures'].values())} 次**、涉及 **{len(s['v2_datetime_profile_failures'])} 題**。後續仍能執行，不代表它是可忽略的正確性／比較限制。第 52 題的訊息未算進這個統計。
4. 內部 phase 包含快取 runtime 補記；不能拿它們當全真實 wall 的分解。新批次比較也應同時報外層 wall 與實際 backend 紀錄。
5. v2 成功題目的清理紀錄共 {s['v2_cleanup_seconds']['count']} 次，中位數 {s['v2_cleanup_seconds']['median']:.3f} 秒、最大 {s['v2_cleanup_seconds']['max']:.3f} 秒；沒有再把清理卡死當成正常模型推論。

## 7. 研究上可以怎麼用這份部分結果？

最有根據的方向是：**先看 8B vanilla 的大量抽取工作，再看 batch 與文件重用；保留 metadata 相容性與候選失敗的限制。** 目前正在跑的 batch＝1／2／4 是正常完整流程，optimizer 也可能改變方案，應比較實際 plan、品質與 cache 狀態；不能只看三個總時間就宣稱 batch 的純因果加速。

這份資料可以當作瓶頸觀察與相容性診斷，尚不是統一版本、完整題庫、重複試驗的正式效能結論。51 題有清楚 provenance，但依然有截斷、版本混合、candidate failures、silver labels 與 profiling overhead 未獨立量測等限制。不能拿未配對的 reference wall 直接當公平 speedup baseline，也不能把 98.04% 達標率當成一般自然語言問題的成功率。

明細：[逐題 CSV](per_query.csv)、[正式 backend requests](execution_requests.csv)、[正式 operator 事件](execution_operators.csv)、[完整摘要與輸入 hashes](summary.json)。本報告只讀本機封存，未呼叫模型／API，也未改動遠端執行中的 batch 實驗。
"""
    (OUT / "report.md").write_text(md, encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(md)
    for name in ("time.png","quality.png","models.png","memory.png"):
        data=base64.b64encode((OUT/name).read_bytes()).decode()
        body=body.replace(f'src="{name}"',f'src="data:image/png;base64,{data}"')
    css="""body{margin:0;background:#f1f4f5;color:#22343b;font:16px/1.9 'Microsoft JhengHei',sans-serif}main{max-width:1050px;margin:auto;padding:42px 34px 70px;background:white}h1,h2{color:#184c4b;line-height:1.5}h1{font-size:30px}h2{margin-top:44px;padding-top:20px;border-top:2px solid #e1ebeb;font-size:23px}h3{font-size:18px;margin-top:30px}main>p:first-of-type{padding:18px 22px;background:#edf6f2;border-left:5px solid #126b67}table{border-collapse:collapse;width:100%;font-size:14px;margin:22px 0}td,th{text-align:left;padding:10px 13px;border-bottom:1px solid #dce5e8}th{background:#edf3f4}img{width:100%;height:auto;margin:20px 0}a{color:#166e83}strong{color:#174e4c}code{background:#edf1f3;padding:2px 4px}li{margin:12px 0}@media(max-width:700px){main{padding:24px 16px}h1{font-size:25px}table{display:block;overflow-x:auto;font-size:13px}}@media print{main{max-width:none;padding:0}img,table{break-inside:avoid}}"""
    (OUT/"report.html").write_text('<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>51 題部分實驗分析</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>',encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    queries, requests, operators, summary = analyze()
    summary["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_csv(OUT / "per_query.csv", queries, ["number","domain","version","source_run_id","maps","filters","wall_s","reference_wall_s","precision","recall","f1_score","rows","execution_request_wall_s","used_kv","both_models","actual_cascade","planned_kv","gpu_peak_gib","rss_peak_gib","pss_peak_gib","cgroup_peak_gib","gpu_util_mean_pct","memory_samples","configuring_s","candidate_sampling_s","optimizer_solve_s","execution_s","reported_phase_minus_wall_s","query"])
    write_csv(OUT / "execution_requests.csv", requests, list(requests[0]))
    write_csv(OUT / "execution_operators.csv", operators, ["query","source_run_id","operator","operation_class","seconds","n_input_rows","runtime","model_name","vanilla","effective_compression_ratio","step_expression","normalized_expression"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")
    charts(queries, summary)
    report(queries, requests, operators, summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
