"""Plot prefill GPU time against padded tensor tokens from the batch 1-64 sweeps."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'stretto-results/downloads'
SUITES = ('batch-sweep-728-20261029', 'batch-sweep-728-b8-64-20261029')
OUT = ROOT / 'stretto-results/batch_sweep_1_64'
MODELS = (('large', '8B', '#2a78d6'), ('small', '3B', '#eb6834'))
SURFACE, INK, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0'


def load(role):
    """Return (batch, tensor tokens, GPU seconds) for each formal benchmark prefill."""
    rows = []
    for suite in SUITES:
        for path in (BASE / suite / 'results' / suite).glob(f'batch-*/*/profiling/{role}_phases.jsonl'):
            batch = int(path.parts[-4].split('-')[1])
            with path.open(encoding='utf-8') as f:
                for line in f:
                    if '"vanilla_prefill"' not in line:
                        continue
                    span = json.loads(line)
                    if span.get('kind') == 'span' and span['stage'] == 'benchmark' and span['phase'] == 'execution':
                        rows.append((batch, span['input_tokens'], span['gpu_elapsed_s']))
    return np.array(rows, dtype=float)


def fit(tokens, seconds):
    slope, intercept = np.polyfit(tokens, seconds, 1)
    residual = seconds - (slope * tokens + intercept)
    return slope, intercept, 1 - (residual ** 2).sum() / ((seconds - seconds.mean()) ** 2).sum()


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    for name, spine in ax.spines.items():
        spine.set_visible(name in ('left', 'bottom'))
        spine.set_color(GRID)


def main():
    data = {role: load(role) for role, _, _ in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), facecolor=SURFACE)
    linear, log = axes
    for role, label, color in MODELS:
        rows = data[role]
        tokens, seconds = rows[:, 1], rows[:, 2]
        slope, intercept, r2 = fit(tokens, seconds)
        print(f'{label}: n={len(rows)} slope={slope * 1e6:.1f} us/token '
              f'intercept={intercept * 1e3:.1f} ms R2={r2:.4f}')
        line = np.array([tokens.min(), tokens.max()])
        name = f'{label}: {slope * 1e6:.0f} µs/token, R² = {r2:.4f}'
        for ax in axes:
            ax.scatter(tokens, seconds, s=14, color=color, alpha=.35, linewidths=0, rasterized=True)
        linear.plot(line, slope * line + intercept, color=color, linewidth=2, label=name)
        grid = np.geomspace(tokens.min(), tokens.max(), 100)
        log.plot(grid, np.maximum(slope * grid + intercept, 1e-3), color=color, linewidth=2)
    for ax in axes:
        style(ax)
        ax.set_xlabel('Tokens in one prefill tensor, including padding', color=INK, fontsize=11)
    linear.set_ylabel('Prefill GPU time (seconds)', color=INK, fontsize=11)
    linear.set_title('Linear axes: time grows with padded tokens', color=INK, fontsize=12, loc='left')
    linear.legend(frameon=False, labelcolor=INK, fontsize=10, loc='upper left')
    linear.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    linear.set_xlim(left=0)
    linear.set_ylim(bottom=0)
    log.set_xscale('log')
    log.set_yscale('log')
    log.set_title('Log axes: small batches sit above the line', color=INK, fontsize=12, loc='left')
    log.annotate('Fixed cost per forward:\n~35-45 ms floor', xy=(800, .036), xytext=(1500, .017),
                 color=MUTED, fontsize=10, arrowprops={'arrowstyle': '-', 'color': MUTED, 'linewidth': .8})
    fig.suptitle('Prefill time tracks padded tokens, so padding costs real compute', x=.012, ha='left',
                 color=INK, fontsize=15, fontweight='bold')
    fig.text(.012, .012, 'Each dot is one formal prefill forward, batch sizes 1-64 pooled; 3B points and '
             '8B assists, 4,699 rows per batch size. Lines: least-squares fit on linear axes. One run per batch size.',
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .98))
    path = OUT / 'prefill_vs_padded_tokens.png'
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print(path)


if __name__ == '__main__':
    main()
