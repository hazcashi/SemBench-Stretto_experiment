"""Build an offline batch-sweep report from the verified downloaded archive."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'stretto-results/downloads'
RAW = BASE / 'batch-sweep-728-20261029'
SUITE = RAW / 'results/batch-sweep-728-20261029'
OUT = ROOT / 'stretto-results/batch_sweep_728'
SHA = '7ebdd86b7fb2f9b7a90e9b81a1438d050ff98d39508953e1ac9630aa69ad728c'


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def lines(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def collect(raw=RAW, suite_dir=SUITE, out=OUT, expected_sha=SHA):
    RAW, SUITE, OUT, SHA = raw, suite_dir, out, expected_sha
    OUT.mkdir(exist_ok=True)
    archive = BASE / f'{RAW.name}.tar.gz'
    assert sha(archive) == SHA
    suite = load(SUITE / 'suite.json')
    assert suite['status'] == 'completed'
    cases, requests, operators, evidence = [], [], [], {}
    for c in suite['cases']:
        b = c['batch_size']
        p = RAW / c['run_dir'].lstrip('/')
        manifest = load(p / 'manifest.json')
        qs = load(p / 'queries.json')
        assert c['exit_code'] == 0 and manifest['status'] == 'completed'
        assert len(qs) == 1 and qs[0]['metrics_status'] == 'scored'
        q = qs[0]
        assert q['rows'] == 4699
        events = list(lines(p / 'events.jsonl'))
        windows, active = {}, None
        for e in events:
            d = e['data']
            if e['type'] == 'query_start':
                active = (d['role'], e['t'])
            elif e['type'] == 'query_end':
                assert active is not None
                windows[active[0]] = (active[1], e['t'])
                active = None
            elif e['type'] == 'operator_run' and active and d.get('phase') == 'execution':
                operators.append({'batch': b, 'role': active[0], **d})
        assert set(windows) == {'sweep', 'label'}
        row = {'batch': b, 'run_id': p.name, 'query_wall_s': q['wall_s'],
               'reference_wall_s': windows['label'][1]-windows['label'][0],
               'run_wall_s': manifest['total_wall_s'], 'rows': q['rows'],
               'precision': q['precision'], 'recall': q['recall'], 'f1': q['f1_score'],
               'gpu_peak_gib': 0., 'rss_peak_gib': 0., 'pss_peak_gib': 0.,
               'cgroup_peak_gib': 0., 'samples': 0, 'formal_kv_requests': 0,
               'prepare_request_s': 0., 'profiling_request_s': 0.,
               'small_formal_s': 0., 'large_formal_s': 0.,
               'small_prefill_s': 0., 'large_prefill_s': 0.,
               'small_decode_s': 0., 'large_decode_s': 0.,
               'cache_existed_before_run': manifest['cache_existed_before_run']}
        for role in ('small', 'large'):
            formal = []
            for r in lines(p / f'{role}_requests.jsonl'):
                s = r.get('inference_stats') or {}
                assert r.get('status', 200) < 400 and not s.get('n_errors', 0)
                route = s.get('path')
                if route in ('vanilla', 'kv', 'kv_join', 'join'):
                    assert s['batch_size'] == b
                requests.append({'batch': b, 'role': role, 'stage': r.get('stage'),
                    'phase': r.get('phase'), 'route': route, 'items': s.get('n_items'),
                    'n_batches': s.get('n_batches'), 'batch_size': s.get('batch_size'),
                    'seconds': r['elapsed_s'], 'prefill_s': r.get('prefill_s'),
                    'decode_s': r.get('decode_s'), 'peak_allocated_bytes': r.get('peak_allocated_bytes'),
                    'peak_reserved_bytes': r.get('peak_reserved_bytes'),
                    'request_id': r.get('request_id')})
                if r.get('stage') != 'benchmark':
                    continue
                if route == 'prepare':
                    row['prepare_request_s'] += r['elapsed_s']
                if r.get('phase') == 'profiling':
                    row['profiling_request_s'] += r['elapsed_s']
                if r.get('phase') == 'execution':
                    formal.append(r)
                    row['formal_kv_requests'] += int(not s['vanilla'])
                    row[f'{role}_formal_s'] += r['elapsed_s']
                    row[f'{role}_prefill_s'] += r['prefill_s']
                    row[f'{role}_decode_s'] += r['decode_s']
            assert len(formal) == 1 and formal[0]['inference_stats']['n_items'] == 4699
            row[f'{role}_items_s'] = 4699 / row[f'{role}_formal_s']
        start, end = windows['sweep']
        for s in lines(p / 'resources.jsonl'):
            if not start <= s['at'] <= end:
                continue
            row['samples'] += 1
            row['rss_peak_gib'] = max(row['rss_peak_gib'], s['process_tree_rss_bytes']/2**30)
            row['pss_peak_gib'] = max(row['pss_peak_gib'], sum(x.get('pss_bytes') or 0 for x in s['processes'])/2**30)
            row['cgroup_peak_gib'] = max(row['cgroup_peak_gib'], (s.get('cgroup_memory', {}).get('used_bytes') or 0)/2**30)
            gpu = next(csv.reader(io.StringIO(s.get('gpu_csv', ''))), [])
            if len(gpu) == 5:
                row['gpu_peak_gib'] = max(row['gpu_peak_gib'], float(gpu[2])/1024)
        assert row['samples'] > 0
        phase_summary = list(csv.DictReader((p / 'profiling/summary.csv').open(encoding='utf-8')))
        for role in ('small', 'large'):
            selected = [v for v in phase_summary if v['role'] == role and v['stage'] == 'benchmark' and v['phase'] == 'execution']
            row[f'{role}_prefill_tensor_tokens'] = sum(int(v['input_tokens']) for v in selected if v['name'] == 'vanilla_prefill')
            row[f'{role}_explicit_transfer_gpu_s'] = sum(float(v['gpu_elapsed_sum_s'] or 0) for v in selected if v['name'] in ('cpu_to_cuda', 'cuda_to_cpu'))
        row['formal_request_s'] = row['small_formal_s'] + row['large_formal_s']
        row['other_query_wall_s'] = row['query_wall_s'] - row['formal_request_s']
        row['reported_execution_s'] = q['cost']['component_times']['execution']
        row['reported_end_to_end_s'] = q['cost']['component_times']['end_to_end']
        row['cache_bytes_after_run'] = manifest['cache_bytes_after_run']
        # Preserve exact plans: order and placeholder names can differ even when
        # the positive-input formal workload is the same.
        (OUT / f'plan_batch_{b}.json').write_text(json.dumps({
            'selected': [json.loads(x) for x in q['tuned_pipelines']],
            'actual_formal_operators': [x for x in operators if x['batch'] == b and x['role'] == 'sweep']
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        for f in p.rglob('*'):
            if f.is_file():
                evidence[str(f.relative_to(RAW))] = sha(f)
        cases.append(row)
    return cases, requests, operators, evidence


def main():
    cases, requests, operators, evidence = collect()
    archive = BASE / 'batch-sweep-728-20261029.tar.gz'
    suite = load(SUITE / 'suite.json')
    base = cases[0]
    for r in cases:
        r['query_speedup_vs_1'] = base['query_wall_s']/r['query_wall_s']
        r['formal_speedup_vs_1'] = base['formal_request_s']/r['formal_request_s']
    for b in (1, 2, 4):
        ops = [o for o in operators if o['batch'] == b and o['role'] == 'sweep' and o.get('n_input_rows', 0) > 0]
        assert len(ops) == 2 and all(o['vanilla'] for o in ops)
    write_csv('comparison.csv', cases)
    write_csv('backend_requests.csv', requests)
    (OUT / 'operators.json').write_text(json.dumps(operators, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'archive_sha256': SHA, 'archive_bytes': archive.stat().st_size,
               'source_revision': suite['source_revision'], 'source_tree_sha256': suite['source_tree_sha256'],
               'cases': cases, 'input_sha256': evidence,
               'limitations': ['one run per batch', 'reference regenerated per batch',
                   'not a fixed-plan experiment; actual positive-input execution matches',
                   'GPU sampling excludes startup/reference', 'phase timers may include SimulatedClock credit',
                   'trace captures first benchmark batch per route, potentially optimizer sampling',
                   'cache_existed_before_run does not prove all KV materializations existed',
                   'profiling overhead not independently measured', 'no maximum batch demonstrated']}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    x = range(3)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = [0.]*3
    for key, label in [('small_formal_s', '3B points: live backend'), ('large_formal_s', '8B assists: live backend'), ('other_query_wall_s', 'Other query wall (incl. preparation/optimization)')]:
        vals = [r[key]/60 for r in cases]
        ax.bar(x, vals, bottom=bottom, label=label)
        bottom = [a+b for a,b in zip(bottom, vals)]
    ax.set(xticks=list(x), xticklabels=['batch 1','batch 2','batch 4'], ylabel='Minutes', title='Measured query wall time; reference excluded')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/'time.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    for ax, role in zip(axes, ('small','large')):
        pre = [r[f'{role}_prefill_s'] for r in cases]
        dec = [r[f'{role}_decode_s'] for r in cases]
        other = [r[f'{role}_formal_s']-a-b for r,a,b in zip(cases,pre,dec)]
        ax.bar(x,pre,label='Prefill forward intervals')
        ax.bar(x,dec,bottom=pre,label='Decode forward intervals')
        ax.bar(x,other,bottom=[a+b for a,b in zip(pre,dec)],label='Other request wall')
        ax.set(xticks=list(x),xticklabels=['1','2','4'],xlabel='Batch',ylabel='Seconds',title='3B points' if role=='small' else '8B assists')
    axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'inference.png',dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot([1,2,4],[r['gpu_peak_gib'] for r in cases],'-o',label='Whole-GPU sampled peak')
    ax.plot([1,2,4],[r['rss_peak_gib'] for r in cases],'-o',label='Process-tree RSS peak')
    ax.axhline(49140/1024,linestyle='--',color='gray',label='GPU capacity')
    ax.set(xticks=[1,2,4],xlabel='Batch',ylabel='GiB',ylim=(0,52),title='Completed benchmark query windows only')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/'memory.png',dpi=150); plt.close(fig)
    table = '\n'.join(f"| {r['batch']} | {r['query_wall_s']/60:.2f} | {r['formal_request_s']/60:.2f} | {r['reference_wall_s']/60:.2f} | {r['run_wall_s']/60:.2f} | {r['gpu_peak_gib']:.2f} | {r['f1']:.4f} |" for r in cases)
    detail = '\n'.join(f"| {r['batch']} | {r['small_formal_s']:.2f} | {r['large_formal_s']:.2f} | {r['small_items_s']:.2f} | {r['large_items_s']:.2f} | {r['prepare_request_s']:.2f} |" for r in cases)
    mem = '\n'.join(f"| {r['batch']} | {r['rss_peak_gib']:.2f} | {r['pss_peak_gib']:.2f} | {r['cgroup_peak_gib']:.2f} | {r['samples']} |" for r in cases)
    tokens = '\n'.join(f"| {r['batch']} | {r['large_prefill_tensor_tokens']:,} | {r['large_prefill_s']:.2f} | {r['large_decode_s']:.2f} | {r['large_explicit_transfer_gpu_s']:.3f} |" for r in cases)
    md = f'''# 728 篇、同一題：batch 1／2／4 結果

**三輪皆完成。batch 4 查詢時間最低，但還沒有找到容量或吞吐極限。正式執行三輪都是 3B vanilla 抽 points、8B vanilla 抽 assists，各 4,699 筆，沒有正式使用預算 KV。**

## 1. 一眼看懂結果

| Batch | 查詢分鐘 | 正式模型請求分鐘 | Reference 分鐘 | 整輪分鐘 | VRAM GiB | F1 |
|---|---:|---:|---:|---:|---:|---:|
{table}

查詢時間使用外層 `wall_s`，包含該輪文件 KV 準備、規劃、抽樣、求解與執行；不含另外產生 reference。整輪還包含服務啟動、smoke 與 reference。正式模型請求是實測 backend request wall，不是純 CUDA kernel 時間，也不可再加到查詢時間上。

batch 4 相對 batch 1：查詢 **{cases[2]['query_speedup_vs_1']:.2f}×**，耗時降低 **{100*(1-cases[2]['query_wall_s']/base['query_wall_s']):.1f}%**；正式模型請求 **{cases[2]['formal_speedup_vs_1']:.2f}×**。每個 batch 只跑一次，沒有誤差範圍，不能視為穩定的保證改善。

![實測時間](time.png)

## 2. 實際做了哪些工作？

相同 728 篇 reports 與 4,699 筆 players_to_games，兩個結構化 join 形成球員／比賽／報導資料，再抽 points 與 assists。三輪都有 4,699 列輸出。

選定 plan 中都有 8B points 補查節點，但正式 operator／request 證據顯示它沒有接到正輸入列；不能因為 plan 有寫兩模型 points 就宣稱測到同欄位 cascade。三輪實際正輸入工作皆為 3B points、8B assists，各一個 vanilla request。batch 2／4 的 plan 節點順序與暫存表名與 batch 1 有差別；精確 plan 保存在 `plan_batch_*.json`。

| Batch | 3B points 秒 | 8B assists 秒 | 3B 筆／秒 | 8B 筆／秒 | KV prepare 請求秒 |
|---|---:|---:|---:|---:|---:|
{detail}

筆／秒分母為該模型正式 request wall；這不是 tokens/s。實際 batch 記錄為 1／2／4，n_batches 分別為 4,699／2,350／1,175，包含最後不足一批的尾批。

**準備 KV 和抽樣測試 KV，三輪都有做；最後正式執行都選 vanilla。** 因此這輪無法回答開／關 precomputed KV 的加速效果。`cache_existed_before_run=true` 只表示 cache 路徑已存在；每輪仍有實際 prepare 請求，不代表全部 KV 都是已準備好的暖快取。

## 3. 目前看得到的瓶頸

![推論時間](inference.png)

較大的 batch 對 3B 改善較明顯；8B 改善較有限。batch 4 的 8B prefill forward 累計約 **{cases[2]['large_prefill_s']:.1f} 秒**，decode 約 **{cases[2]['large_decode_s']:.1f} 秒**，所以 8B prefill 值得優先深入。這些是 instrumentation 的 GPU forward interval sums；非完整 prefill/decode pipeline，也不能據此判定算力或 DRAM 頻寬瓶頸。

特別是 batch 增大時，decode 累計下降，但 8B prefill 累計增加；可能與 padding、kernel 效率及量測開銷等有關，現有彙總不足以斷定原因。下一輪應核對有效／padding token 量並檢查 backend trace。現有 trace 只擷取每模型／路徑第一個 benchmark batch，可能位於 optimizer 抽樣，不能當成完整正式執行 trace。

| Batch | 8B prefill 輸入張量 token 數 | Prefill 秒 | Decode 秒 | 顯式 H2D＋D2H GPU 秒 |
|---|---:|---:|---:|---:|
{tokens}

這裡 token 數來自 `input_ids.numel()`，包含 padding；不是有效文字 token 數。原始 backend 使用 `padding=True`，相同 4,699 筆輸入在 batch 4 的張量 token 數比 batch 1 多約 **{100*(cases[2]['large_prefill_tensor_tokens']/base['large_prefill_tensor_tokens']-1):.1f}%**，已提供 padding 工作量增加的證據，但不能把全部 prefill 增時都歸因於它。顯式搬移計時很小，只涵蓋已攔截的 tensor transfer，不包括 GPU 內部權重／activation 讀寫，因此不能排除 DRAM 頻寬瓶頸。

查詢時間扣除正式 backend 請求的剩餘部分，仍包含 KV 準備、optimizer 與其他工作；圖中將它保留為一塊實測剩餘時間，沒有硬拆成純 CPU 或純 API。內部 component_times 會受 `SimulatedClock` 快取歷史 runtime 補記影響，不能直接加總成真實 wall 百分比。

## 4. 記憶體與壓力極限

![記憶體](memory.png)

| Batch | RSS 峰值 GiB | PSS 峰值 GiB | cgroup 峰值 GiB | 採樣筆數 |
|---|---:|---:|---:|---:|
{mem}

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

原始封存：`stretto-results/downloads/batch-sweep-728-20261029.tar.gz`，{archive.stat().st_size:,} bytes；本機與遠端 SHA256 相同：`{SHA}`。封存包含 suite、三輪原始結果／資源紀錄／GPU traces、對應 logging 與 console log，不含 .env、模型權重或 KV 資料本體。遠端結果保留，沒有退租或刪除。

[比較 CSV](comparison.csv) · [全部 backend requests](backend_requests.csv) · [operator 證據](operators.json) · [摘要與逐檔 SHA256](summary.json)
'''
    (OUT/'report.md').write_text(md,encoding='utf-8')
    html = MarkdownIt('commonmark').enable('table').render(md)
    for name in ('time.png','inference.png','memory.png'):
        html = html.replace(f'src="{name}"', f'src="data:image/png;base64,{base64.b64encode((OUT/name).read_bytes()).decode()}"')
    html = '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>728 篇 batch 對照結果</title><style>body{max-width:1080px;margin:40px auto;padding:0 24px;font:17px/1.8 system-ui,"Microsoft JhengHei",sans-serif;color:#213047}h1,h2{color:#143f61;line-height:1.4}table{border-collapse:collapse;width:100%;margin:24px 0;font-size:15px}th,td{padding:10px;border-bottom:1px solid #d7e0e9;text-align:left}th{background:#eaf1f7}img{max-width:100%;height:auto}code{overflow-wrap:anywhere}a{color:#0969a6}strong{color:#173f61}</style><body>'+html+'</body></html>'
    (OUT/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(cases,indent=2))


if __name__ == '__main__':
    main()
