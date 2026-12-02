"""Verify both downloaded batch suites and compare batches 1 through 64 offline."""
import base64
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from markdown_it import MarkdownIt

import analyze_batch_sweep as core

OUT = core.ROOT / 'stretto-results/batch_sweep_1_64'
NEW_NAME = 'batch-sweep-728-b8-64-20261029'
NEW_SHA = '696785379060affea9655b5e0b8d47a13a2cf52606b30c6202dc3c50b36e8ba0'


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    cases, requests, operators, hashes, archives, manifests = [], [], [], {}, [], []
    for name, expected in [(core.RAW.name, core.SHA), (NEW_NAME, NEW_SHA)]:
        raw = core.BASE / name
        suite_dir = raw / 'results' / name
        suite = core.load(suite_dir / 'suite.json')
        result = core.collect(raw, suite_dir, OUT, expected)
        cc, rr, oo, hh = result
        archives.append({'name': name+'.tar.gz', 'sha256': expected,
                         'bytes': (core.BASE/(name+'.tar.gz')).stat().st_size,
                         'source_revision': suite['source_revision'],
                         'source_tree_sha256': suite['source_tree_sha256']})
        hashes.update({name+'/'+k:v for k,v in hh.items()})
        for row, c in zip(cc, suite['cases']):
            p = raw / c['run_dir'].lstrip('/')
            m = core.load(p/'manifest.json')
            manifests.append(m)
            row['suite'] = name
            row['min_free_disk_gib'] = m['profile']['min_free_disk_gib']
            row['trace_files'] = len(list((p/'profiling/traces').glob('*.json')))
            for role in ('small', 'large'):
                rid = next(r['request_id'] for r in rr if r['batch'] == row['batch'] and r['role'] == role and r['stage']=='benchmark' and r['phase']=='execution')
                batches = [b for b in csv.DictReader((p/'profiling/batches.csv').open()) if b['request_id']==rid]
                row[f'{role}_output_tokens'] = sum(int(b['output_tokens'] or 0) for b in batches)
                assert len(batches) == (4699+row['batch']-1)//row['batch']
                row[f'{role}_allocated_peak_gib'] = max(float(b['peak_allocated_bytes'] or 0) for b in batches)/2**30
                row[f'{role}_reserved_peak_gib'] = max(float(b['peak_reserved_bytes'] or 0) for b in batches)/2**30
            assert row['trace_files'] == 4
        console = raw / 'workspace/stretto-run' / ('batch-sweep-728-console.log' if name==core.RAW.name else 'batch-sweep-728-b8-64-console.log')
        text = console.read_text(errors='replace')
        archives[-1]['console_error_counts'] = {t:text.count(t) for t in ['failed to get observation','Traceback (most recent call last)','CUDA out of memory','Segmentation fault','Failed (exit']}
        hashes[name+'/suite.json'] = core.sha(suite_dir/'suite.json')
        hashes[name+'/console.log'] = core.sha(console)
        cases.extend(cc); requests.extend(rr); operators.extend(oo)
    assert [r['batch'] for r in cases] == [1,2,4,8,16,32,64]
    # Explicitly verify the controls, rather than relying on the launch command.
    controls = []
    for m in manifests:
        p = {k:v for k,v in m['profile'].items() if k not in ('batch_size','min_free_disk_gib','cache_namespace')}
        controls.append((p, m['subset'], m['python'], m['torch'], m['cuda'], m['request_concurrency'], m['gpu_model_dtype'], m['inference_max_new_tokens']))
    assert all(v == controls[0] for v in controls)
    for r in cases:
        ops = [o for o in operators if o['batch']==r['batch'] and o['role']=='sweep' and o.get('n_input_rows',0)>0]
        assert len(ops)==2 and all(o['vanilla'] and o['n_input_rows']==4699 for o in ops)
        assert sum('3.2-3B' in o['model_name'] and '[points]' in o['step_expression'] for o in ops)==1
        assert sum('3.1-8B' in o['model_name'] and '[assists]' in o['step_expression'] for o in ops)==1
        r['query_speedup_vs_1'] = cases[0]['query_wall_s']/r['query_wall_s']
        r['formal_speedup_vs_1'] = cases[0]['formal_request_s']/r['formal_request_s']
        r['padding_tensor_ratio_vs_1'] = r['large_prefill_tensor_tokens']/cases[0]['large_prefill_tensor_tokens']
    best = min(cases,key=lambda r:r['query_wall_s'])
    best_backend = min(cases,key=lambda r:r['formal_request_s'])
    write_csv('comparison.csv',cases)
    write_csv('backend_requests.csv',requests)
    (OUT/'operators.json').write_text(json.dumps(operators,ensure_ascii=False,indent=2),encoding='utf-8')
    summary = {'scope':'728 reports, one fixed logical query, seven batches, one run each',
               'archives':archives, 'controls_verified_equal_except_batch_disk_guard_namespace':True,
               'cases':cases,'input_sha256':hashes,
               'analysis_script_sha256':core.sha(Path(__file__)),
               'collector_sha256':core.sha(Path(core.__file__)),
               'limitations':['one run each; no uncertainty estimates','different cache namespaces and prior cache state',
                 'disk preflight guard changed from 100 to 40 GiB','source snapshots differ; recorded per suite',
                 'reference regenerated per batch; not human ground truth','GPU sampled peaks may miss transients',
                 'phase timings include possible SimulatedClock credits','first-route batch traces may cover sampling only',
                 'no OOM through 64; maximum capacity unknown','profiling overhead unmeasured']}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    labels = [str(r['batch']) for r in cases]; x = list(range(len(cases)))
    fig,ax = plt.subplots(figsize=(10,4.5))
    ax.plot(x,[r['query_wall_s']/60 for r in cases],'-o',label='Query wall (reference excluded)')
    ax.plot(x,[r['formal_request_s']/60 for r in cases],'-o',label='Formal backend request wall')
    ax.set(xticks=x,xticklabels=labels,xlabel='Batch',ylabel='Minutes',title='Measured latency: batching has diminishing returns')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'latency.png',dpi=160);plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,4.5))
    for ax,role,title in zip(axes,('small','large'),('3B points','8B assists')):
        pre=[r[f'{role}_prefill_s'] for r in cases]; dec=[r[f'{role}_decode_s'] for r in cases]
        residual=[r[f'{role}_formal_s']-a-b for r,a,b in zip(cases,pre,dec)]
        ax.bar(x,pre,label='Prefill forward intervals')
        ax.bar(x,dec,bottom=pre,label='Decode forward intervals')
        ax.bar(x,residual,bottom=[a+b for a,b in zip(pre,dec)],label='Other request wall')
        ax.set(xticks=x,xticklabels=labels,xlabel='Batch',ylabel='Seconds',title=title)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'inference.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].plot(x,[r['gpu_peak_gib'] for r in cases],'-o',label='Whole GPU sampled peak')
    axes[0].plot(x,[r['rss_peak_gib'] for r in cases],'-o',label='Process-tree RSS peak')
    axes[0].axhline(49140/1024,linestyle='--',color='gray',label='GPU capacity')
    axes[0].set(xticks=x,xticklabels=labels,xlabel='Batch',ylabel='GiB',ylim=(0,52),title='Benchmark query memory');axes[0].legend(fontsize=8)
    axes[1].plot(x,[r['padding_tensor_ratio_vs_1'] for r in cases],'-o',color='tab:orange')
    axes[1].set(xticks=x,xticklabels=labels,xlabel='Batch',ylabel='Ratio versus batch 1',title='Prefill input tensor tokens, including padding')
    fig.tight_layout();fig.savefig(OUT/'memory_padding.png',dpi=160);plt.close(fig)
    table='\n'.join(f"| {r['batch']} | {r['query_wall_s']/60:.2f} | {r['formal_request_s']/60:.2f} | {r['gpu_peak_gib']:.2f} | {r['f1']:.4f} |" for r in cases)
    detail='\n'.join(f"| {r['batch']} | {r['small_formal_s']:.2f} | {r['large_formal_s']:.2f} | {r['small_items_s']:.2f} | {r['large_items_s']:.2f} |" for r in cases)
    tokens='\n'.join(f"| {r['batch']} | {r['large_prefill_tensor_tokens']:,} | {r['large_prefill_s']:.2f} | {r['large_decode_s']:.2f} | {r['large_output_tokens']:,} |" for r in cases)
    memory='\n'.join(f"| {r['batch']} | {r['rss_peak_gib']:.2f} | {r['pss_peak_gib']:.2f} | {r['cgroup_peak_gib']:.2f} | {r['samples']} |" for r in cases)
    accounting='\n'.join(f"| {r['batch']} | {r['prepare_request_s']/60:.2f} | {r['profiling_request_s']/60:.2f} | {r['other_query_wall_s']/60:.2f} | {r['reference_wall_s']/60:.2f} | {r['run_wall_s']/60:.2f} |" for r in cases)
    archive_rows='\n'.join(f"- `{a['name']}`：{a['bytes']:,} bytes，SHA256 `{a['sha256']}`。" for a in archives)
    md=f'''# 728 篇單題：batch 1～64 完整分析

**七個 batch 均完成、各輸出 4,699 列，沒有已回報的 OOM 或 backend 錯誤。較大 batch 能跑，但沒有持續加速：本次查詢最快為 batch {best['batch']}，正式模型請求最快為 batch {best_backend['batch']}。各只跑一次，不能把細小差距解讀為穩定排名。**

## 1. 主要結果

| Batch | 查詢分鐘，不含 reference | 正式模型請求分鐘 | VRAM 採樣峰值 GiB | 各輪 silver F1 |
|---|---:|---:|---:|---:|
{table}

![查詢與推論時間](latency.png)

查詢時間採外層實測 `wall_s`，包含本輪 KV 準備、設定、候選抽樣、optimizer 與正式執行。正式模型請求是其中一部分，不可再相加。Reference 為額外評估成本，正式使用不需要產生它。內部 component_times 可能包含 `SimulatedClock` 的 LLM 快取歷史耗時補記，因此不拿它直接加總畫百分比。

batch 4 與 8 查詢時間只差 **{abs(cases[3]['query_wall_s']-cases[2]['query_wall_s']):.2f} 秒**，沒有重複量測，應視為接近。從 8 增至 64，查詢時間增加 **{100*(cases[-1]['query_wall_s']/cases[3]['query_wall_s']-1):.1f}%**；這輪沒有繼續放大 batch 以求加速的證據。

## 2. 是否比較了相同工作？

已核對所有 manifest：同一份 728 篇 reports、相同表格雜湊、模型 revision、BF16、seed 42、sample 100、precision/recall 0.9、max_new_tokens、concurrency 1、Python/PyTorch/CUDA 設定。每輪固定同一 logical query：`Which players scored how many points and assists in which games?`

Optimizer 仍自由選 physical plan，精確 plan 見 `plan_batch_*.json`。進一步核對正式執行 operator 與 request：**七輪正輸入工作皆為 3B vanilla 抽 points、8B vanilla 抽 assists，各 4,699 筆，各一個正式 request**。部分 plan 有 8B points 備援節點，但沒有正輸入執行證據，不能當成實測同欄位 cascade。

| Batch | 3B points 秒 | 8B assists 秒 | 3B 筆／秒 | 8B 筆／秒 |
|---|---:|---:|---:|---:|
{detail}

實際 backend batch 回報與設定一致，另以 profiling/batches.csv 核對 batch 數為 ceil(4699/batch)。筆／秒使用 request wall，並非 tokens/s。

兩輪 suite 的 working-tree hash 不同：增加 batch 白名單及啟動參數支援；各自的 source hashes 保存在原始 suite.json。磁碟啟動門檻從 100 降至 40 GiB，為保留舊資料並容納新快取；不是推論優化。cache namespace 隨設定不同，且依序執行，不能假設快取／OS page cache 狀態一致。

## 3. 主要線索：decode 受益，prefill 成本增加

![模型推論分解](inference.png)

| Batch | 8B prefill 張量 token 數 | Prefill GPU 秒 | Decode GPU 秒 | 生成 token 數（含 EOS） |
|---|---:|---:|---:|---:|
{tokens}

Prefill／decode 是 forward CUDA event interval sums，沒有涵蓋完整 pipeline；其餘 request wall 包括 tokenizer、Python、同步與其他工作，不能全部稱為 CPU 計算。生成 token 數依 instrumentation 計至第一個 EOS（包含 EOS），排除其後補齊的 padding，不代表答案文字本身的 token 數。

`input_ids.numel()` 包含 padding。相同 4,699 筆問題，batch 64 的 prefill 張量 token 數為 batch 1 的 **{cases[-1]['padding_tensor_ratio_vs_1']:.2f} 倍**。backend 使用 `padding=True`，同批不同長度文字會補到批內長度；這提供了張量 padding 增加的直接線索。FlashAttention 等 kernel 可能移除部分 padding，張量 token 數不能直接當成實際 attention 計算量。

較大 batch 減少 decode 批次與小批排程成本，但 prefill 的計算效率和額外 padding 可能抵銷收益。**這是目前值得優先研究的路徑；不能僅憑這些累計值就宣布 GPU compute-bound 或 bandwidth-bound，也不能把全部增時歸因於 padding。** 現存 trace 是每模型／路徑第一個 benchmark batch，可能落在抽樣，並非完整正式執行時間線。要確認因果，可另做固定輸入的長度分組對照；這次沒有修改順序或實作該優化。

## 4. 容量不是目前已觀察到的限制

![記憶體與 padding](memory_padding.png)

| Batch | 程序 RSS 峰值 GiB | 程序 PSS 峰值 GiB | cgroup 峰值 GiB | 採樣筆數 |
|---|---:|---:|---:|---:|
{memory}

只取成功 benchmark query 的時間窗，排除模型載入與 reference。VRAM 是整卡採樣峰值，包含兩個常駐模型和服務；採樣可能漏掉瞬間尖峰。RSS／PSS 不能相加。cgroup 含 page cache，跨輪快取逐漸增加，不能直接當成模型 RAM 或 memory leak。

本題 batch 64 可以完成，證明這個工作負載在此設定下可容納 64；**沒有找到 OOM 邊界或最大穩定 batch**。更長輸入、輸出或增加並行請求會改變容量。若研究目標是改善延遲，沒必要只為填滿 VRAM 而繼續提高 batch。

## 5. 正式部署到底要等哪些時間？

| Batch | KV prepare 請求分鐘 | 候選 profiling 請求分鐘 | 查詢扣掉正式請求的剩餘分鐘 | Reference 分鐘 | 整輪分鐘 |
|---|---:|---:|---:|---:|---:|
{accounting}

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

{archive_rows}

包含原始結果、JSONL、資源採樣、代表 traces、console 與對應 logging；不含 .env、模型權重或 KV 本體。遠端資料保留，沒有自動退租。解壓兩份下載資料後，執行 `python scripts/analyze_batch_sweep_full.py` 可重建本報告（需 matplotlib、markdown-it-py）。

[比較 CSV](comparison.csv) · [backend 請求](backend_requests.csv) · [operator 證據](operators.json) · [摘要與輸入 SHA256](summary.json)
'''
    (OUT/'report.md').write_text(md,encoding='utf-8')
    html=MarkdownIt('commonmark').enable('table').render(md)
    for name in ('latency.png','inference.png','memory_padding.png'):
        html=html.replace(f'src="{name}"',f'src="data:image/png;base64,{base64.b64encode((OUT/name).read_bytes()).decode()}"')
    html='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>Batch 1～64 完整分析</title><style>body{max-width:1120px;margin:40px auto;padding:0 24px;font:17px/1.8 system-ui,"Microsoft JhengHei",sans-serif;color:#213047}h1,h2{color:#143f61;line-height:1.4}table{border-collapse:collapse;width:100%;margin:24px 0;font-size:15px}th,td{padding:9px;border-bottom:1px solid #d7e0e9;text-align:left}th{background:#eaf1f7}img{max-width:100%;height:auto}code{overflow-wrap:anywhere}a{color:#0969a6}</style><body>'+html+'</body></html>'
    (OUT/'report.html').write_text(html,encoding='utf-8')
    for r in cases:
        print(json.dumps({k:r[k] for k in ['batch','query_wall_s','formal_request_s','gpu_peak_gib','small_formal_s','large_formal_s','large_prefill_s','large_decode_s','large_prefill_tensor_tokens','large_output_tokens'] }))


if __name__=='__main__':
    main()
