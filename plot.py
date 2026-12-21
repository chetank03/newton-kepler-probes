"""Summarise results: one figure and one table per dataset. usage: plot.py  (reads out/, writes figs/)"""
import glob, json, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{here}/figs', exist_ok=True)
INK, MUTED = '#191919', '#666666'
SERIES = [('trained', 'Trained', '#257de0', '-'), ('untrained', 'Untrained', '#f47230', '--')]
PANELS = [('Force', ['Fx', 'Fy']), ('Ellipse shape (a, b)', ['a', 'b']), ('Central mass', ['GM'])]
TITLES = {'gm1': 'Fixed central mass', 'gmvar': 'Central mass varies per orbit'}

for ds in ('gm1', 'gmvar'):
    runs = [json.load(open(f)) for f in glob.glob(f'{here}/out/{ds}/*.json')]
    if not runs: continue
    blocks = sorted({r['block'] for r in runs})
    panels = [p for p in PANELS if all(k in runs[0]['trained']['best'] for k in p[1])]
    def stat(model, keys):          # mean and std over seeds of the best-site held-out R2, per context length
        v = [[np.mean([r[model]['best'][k][0] for k in keys]) for r in runs if r['block'] == b] for b in blocks]
        return np.array([np.mean(x) for x in v]), np.array([np.std(x) for x in v])
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True, squeeze=False)
    print(f'\n## {TITLES[ds]} ({max(sum(r["block"] == b for r in runs) for b in blocks)} seeds)\n')
    print('| Context | ' + ' | '.join(f'{p[0]}: trained | {p[0]}: untrained' for p in panels) + ' | Test MSE |')
    print('|---' * (2 + 2 * len(panels)) + '|')
    rows = {b: [] for b in blocks}
    for ax, (title, keys) in zip(axes[0], panels):
        for model, label, color, ls in SERIES:
            m, s = stat(model, keys)
            ax.errorbar(blocks, m, yerr=s, color=color, ls=ls, lw=2, marker='o', ms=6, mec='white', mew=1.5, capsize=3, label=label)
            for b, mi, si in zip(blocks, m, s): rows[b].append(f'{mi:.3f} ± {si:.3f}')
        ax.set_xscale('log'); ax.set_xticks(blocks); ax.set_xticklabels(blocks); ax.minorticks_off()
        ax.set_title(title, color=INK, fontsize=11, loc='left'); ax.set_xlabel('Context length (past positions)', color=MUTED)
        ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
    axes[0][0].set_ylabel('Held-out probe R²', color=MUTED); axes[0][0].set_ylim(top=1.03)
    axes[0][0].legend(frameon=False, loc='lower left', fontsize=9)
    fig.suptitle(f'{TITLES[ds]}: linear probe score before and after training', color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(f'{here}/figs/{ds}.png', dpi=200); plt.close(fig)
    for b in blocks:
        mse = np.mean([r['test_mse_clean'] for r in runs if r['block'] == b])
        print(f'| {b} | ' + ' | '.join(rows[b]) + f' | {mse:.5f} |')
    # same probe site for both networks, so the comparison does not depend on picking the best site per model
    print(f'\nFixed probe site, held-out R2 (trained / untrained):\n')
    print('| Context | ' + ' | '.join(f'{p[0]} at {s}' for s in ('mlp_hidden1', 'ln_f') for p in panels[:2]) + ' |')
    print('|---' * (1 + 2 * 2) + '|')
    for b in blocks:
        cell = lambda s, keys: ' / '.join(f"{np.mean([np.mean([r[m]['sites'][s][k][0] for k in keys]) for r in runs if r['block'] == b]):.3f}" for m in ('trained', 'untrained'))
        print(f'| {b} | ' + ' | '.join(cell(s, p[1]) for s in ('mlp_hidden1', 'ln_f') for p in panels[:2]) + ' |')
