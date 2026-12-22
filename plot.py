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


def style(ax, title, xlabel, xs, log=True):
    if log: ax.set_xscale('log')
    ax.set_xticks(xs); ax.set_xticklabels(xs); ax.minorticks_off()
    ax.set_title(title, color=INK, fontsize=10, loc='left'); ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')


def study(name, runs, xkey, xs, xlabel, cols, suptitle):
    """Small multiples: one panel per (panel title, run filter, probe targets); trained and untrained against xs."""
    fig, axes = plt.subplots(1, len(cols), figsize=(3.25 * len(cols), 3.4), sharey=True)
    print(f'\n## {suptitle} (held-out R2, trained / untrained)\n')
    print(f'| {xlabel} | ' + ' | '.join(c[0] for c in cols) + ' |\n|---' + '|---' * len(cols) + '|')
    rows = {x: [] for x in xs}
    for ax, (title, keep, keys) in zip(axes, cols):
        cell = {x: [] for x in xs}
        for model, label, color, ls in SERIES:
            v = [[np.mean([r[model]['best'][k][0] for k in keys]) for r in runs if r[xkey] == x and keep(r)] for x in xs]
            m, s = np.array([np.mean(q) for q in v]), np.array([np.std(q) for q in v])
            ax.errorbar(xs, m, yerr=s, color=color, ls=ls, lw=2, marker='o', ms=6, mec='white', mew=1.5, capsize=3, label=label)
            for x, mi, si in zip(xs, m, s): cell[x].append(f'{mi:.3f} ± {si:.3f}')
        for x in xs: rows[x].append(' / '.join(cell[x]))
        style(ax, title, xlabel, xs)
    axes[0].set_ylabel('Held-out probe R²', color=MUTED); axes[0].set_ylim(top=1.03); axes[-1].legend(frameon=False, loc='lower left', fontsize=9)
    fig.suptitle(suptitle + ': probe score before and after training', color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(f'{here}/figs/{name}.png', dpi=200); plt.close(fig)
    for x in xs: print(f'| {x} | ' + ' | '.join(rows[x]) + ' |')


load = lambda sub: [json.load(open(f)) for f in glob.glob(f'{here}/out/{sub}/*.json')]
base = [dict(r, width=r.get('width', 32), depth=r.get('depth', 2)) for r in load('gm1') if r['block'] in (2, 100)]
FE = [('Force', ['Fx', 'Fy']), ('Ellipse shape (a, b)', ['a', 'b'])]
by_ctx = [(f'{t}, context {b}', (lambda r, b=b: r['block'] == b), k) for b in (2, 100) for t, k in FE]
if load('width'):       # width 32 comes from out/gm1
    study('width', load('width') + base, 'width', [16, 32, 64, 128], 'Model width', by_ctx, 'Width study')
if load('depth'):       # depth 2 comes from out/gm1
    study('depth', load('depth') + base, 'depth', [1, 2, 4], 'Number of layers', by_ctx, 'Depth study')
if load('law20') and load('law15'):
    FI = [('force', ['Fx', 'Fy']), ('energy and angular momentum', ['energy', 'Lz'])]
    laws = [(f'1/r^{p}: {t}', (lambda r, p=p: r['power'] == p), k) for p in (2.0, 1.5) for t, k in FI]
    study('law', load('law20') + load('law15'), 'block', [2, 10, 100], 'Context length', laws, 'Force-law study')

runs = load('curve')    # probe scores during training
if runs:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    print('\n## Probe score during training (held-out R2, fixed mass)\n\n| Context | Step | Force | Ellipse |\n|---|---|---|---|')
    for ax, b in zip(axes, (2, 100)):
        rr = [r for r in runs if r['block'] == b]
        steps = [0] + [c['step'] for c in rr[0]['curve']]
        for (title, keys), color, ls in zip(FE, ('#257de0', '#f47230'), ('-', '--')):
            v = np.array([[np.mean([r['untrained']['best'][k][0] for k in keys])] + [np.mean([c[k] for k in keys]) for c in r['curve']] for r in rr])
            ax.plot(steps, v.mean(0), color=color, ls=ls, lw=2, label=title)
            ax.fill_between(steps, v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=color, alpha=0.15, lw=0)
            if title == 'Force': force = v.mean(0)
            else:
                for i in [j for j in (0, 1, 2, 5, 10, 20) if j < len(steps)]: print(f'| {b} | {steps[i]} | {force[i]:.3f} | {v.mean(0)[i]:.3f} |')
        style(ax, f'Context {b}', 'Training step (0 = untrained)', [0, 5000, 10000, 15000, 20000], log=False)
    axes[0].set_ylabel('Held-out probe R²', color=MUTED); axes[0].set_ylim(top=1.03); axes[0].legend(frameon=False, loc='lower right', fontsize=9)
    fig.suptitle(f'Probe score during training ({len(rr)} seeds, band = standard deviation)', color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(f'{here}/figs/curve.png', dpi=200); plt.close(fig)
