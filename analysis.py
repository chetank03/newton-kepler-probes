"""Extra analyses from the saved checkpoints (no retraining). usage: analysis.py REPO
1. The authors' probe protocol next to ours: 1000 training sequences, float32, fitted and scored on the same data,
   over all positions and over the last position only.
2. Failure cases: held-out force-probe error against distance from the sun, and semi-major-axis error against eccentricity.
Fixed central mass only (the paper's setup). Writes out/analysis.json, figs/failure.png and prints tables."""
import sys, os, glob, json, re
import numpy as np, torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1])
import kepler_cv_blocksize as K
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tr, te = np.load(f'{here}/data/gm1/train.npz'), np.load(f'{here}/data/gm1/test.npz')
R_BINS, E_BINS = [0, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0], [0, 0.2, 0.4, 0.6, 0.8]


def seqs(d, block, s):
    traj = d['traj']
    if block < 100:
        x, _ = K.chop_trajectories_into_sequences(traj, block, seed=s)
        return torch.tensor(x).float(), np.repeat(np.arange(len(traj)), len(x) // len(traj))
    return torch.tensor(traj[:, :-1]).float(), np.arange(len(traj))


def acts(model, x):
    """activations at every position for every probe site: name -> (N, T, d) float32"""
    store, hooks = {}, []
    def grab(name): return lambda m, i, o: store.__setitem__(name, o.detach().cpu().numpy())
    hooks.append(model.input_embedding.register_forward_hook(grab('embed')))
    for l, b in enumerate(model.transformer.h):
        hooks += [b.attn.register_forward_hook(grab(f'attn{l}')), b.mlp.silu.register_forward_hook(grab(f'mlp_hidden{l}')),
                  b.mlp.register_forward_hook(grab(f'mlp_out{l}')), b.register_forward_hook(grab(f'resid{l}'))]
    hooks.append(model.transformer.ln_f.register_forward_hook(grab('ln_f')))
    model.eval()
    with torch.no_grad(): model(x.to(dev))
    for h in hooks: h.remove()
    return store


def targets(x, idx, d):
    """(N, T, 4): Fx, Fy at every position, and the orbit's a, b"""
    p = x.numpy(); r3 = (p ** 2).sum(-1) ** 1.5
    ab = np.stack([d['a'][idx], d['b'][idx]], -1)[:, None].repeat(p.shape[1], 1)
    return np.concatenate([-p / r3[..., None], ab], -1)


def authors_protocol(model, x, idx):
    """best-site in-sample R2 (float32, fit = score), [force, ellipse] for all positions and for the last position"""
    A, Y = acts(model, x), targets(x, idx, tr)
    def fit(f, y): return r2_score(y, LinearRegression().fit(f, y).predict(f), multioutput='raw_values')
    r_all = np.max([fit(a.reshape(-1, a.shape[-1]), Y.reshape(-1, 4)) for a in A.values()], 0)
    r_last = np.max([fit(a[:, -1], Y[:, -1]) for a in A.values()], 0)
    return {'all': [float(r_all[:2].mean()), float(r_all[2:].mean())], 'last': [float(r_last[:2].mean()), float(r_last[2:].mean())]}


def failure(model, xa, ia, xb, ib):
    """held-out errors of our probe (float64, standardised, last position; site picked on the training fit)"""
    A, B = acts(model, xa), acts(model, xb)
    Ya, Yb = targets(xa, ia, tr)[:, -1], targets(xb, ib, te)[:, -1]
    best = None
    for s in A:
        fa, fb = A[s][:, -1].astype(np.float64), B[s][:, -1].astype(np.float64)
        mu, sd = fa.mean(0), fa.std(0) + 1e-12
        m = LinearRegression().fit((fa - mu) / sd, Ya)
        score = r2_score(Ya, m.predict((fa - mu) / sd), multioutput='raw_values')
        pred = m.predict((fb - mu) / sd)
        for cols, key in [((0, 1), 'F'), ((2,), 'a')]:
            sc = score[list(cols)].mean()
            if best is None or key not in best or sc > best[key][0]:
                best = {**(best or {}), key: (sc, pred[:, list(cols)])}
    r, e = np.linalg.norm(xb[:, -1].numpy(), axis=1), te['e'][ib]
    def rel(err, ref, v, bins):     # RMS error relative to the RMS size of the target, per bin
        return [float(np.sqrt((err[(v >= lo) & (v < hi)] ** 2).sum() / (ref[(v >= lo) & (v < hi)] ** 2).sum()))
                if ((v >= lo) & (v < hi)).sum() > 20 else None for lo, hi in zip(bins[:-1], bins[1:])]
    return {'F_by_r': rel(best['F'][1] - Yb[:, :2], Yb[:, :2], r, R_BINS),
            'a_by_e': rel(best['a'][1] - Yb[:, 2:3], Yb[:, 2:3] - Ya[:, 2].mean(), e, E_BINS)}


res = []
for f in sorted(glob.glob(f'{here}/out/gm1/*.pt')):
    block, seed = map(int, re.findall(r'b(\d+)_s(\d+)', f)[0])
    torch.manual_seed(seed); np.random.seed(seed)
    (xtr, itr), (xte, ite) = seqs(tr, block, seed), seqs(te, block, seed + 1)
    pa, pf, pb = torch.randperm(len(xtr))[:1000], torch.randperm(len(xtr))[:5000], torch.randperm(len(xte))[:5000]
    models = {'untrained': K.setup_model(block_size=block, n_layer=2, n_embd=32, device=dev)}
    models['trained'] = K.setup_model(block_size=block, n_layer=2, n_embd=32, device=dev)
    models['trained'].load_state_dict(torch.load(f, map_location=dev))
    row = {'block': block, 'seed': seed}
    for name, m in models.items():
        row[name] = {'authors': authors_protocol(m, xtr[pa], itr[pa]), 'failure': failure(m, xtr[pf], itr[pf], xte[pb], ite[pb])}
    res.append(row); print('analysed', block, seed, flush=True)
json.dump(res, open(f'{here}/out/analysis.json', 'w'))

blocks = sorted({r['block'] for r in res})
def ms(vals): return f'{np.mean(vals):.3f} ± {np.std(vals):.3f}'
for mode in ('all', 'last'):
    print(f'\n## Authors\' protocol (in-sample, float32, {mode} position{"s" if mode == "all" else ""})\n')
    print('| Context | Force: trained | Force: untrained | Ellipse: trained | Ellipse: untrained |\n|---|---|---|---|---|')
    for b in blocks:
        rr = [r for r in res if r['block'] == b]
        print(f'| {b} | ' + ' | '.join(ms([r[m]['authors'][mode][i] for r in rr]) for i in (0, 1) for m in ('trained', 'untrained')) + ' |')
def binned(key, b, m):
    v = np.array([[x if x is not None else np.nan for x in r[m]['failure'][key]] for r in res if r['block'] == b], float)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); return np.nanmean(v, 0)
print('\n## Semi-major-axis probe: relative error by eccentricity (held-out)\n')
print('| Context | Model | ' + ' | '.join(f'e {lo}-{hi}' for lo, hi in zip(E_BINS[:-1], E_BINS[1:])) + ' |\n|---|---|' + '---|' * (len(E_BINS) - 1))
for b in blocks:
    for m in ('trained', 'untrained'): print(f'| {b} | {m} | ' + ' | '.join(f'{x:.2f}' for x in binned('a_by_e', b, m)) + ' |')

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
show = [b for b in (2, 10, 100) if b in blocks]
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 3.6), sharey=True, squeeze=False)
mid = [f'{lo}-{hi}' for lo, hi in zip(R_BINS[:-1], R_BINS[1:])]
for ax, b in zip(axes[0], show):
    for m, label, color, ls in [('trained', 'Trained', '#257de0', '-'), ('untrained', 'Untrained', '#f47230', '--')]:
        ax.plot(range(len(mid)), binned('F_by_r', b, m), color=color, ls=ls, lw=2, marker='o', ms=6, mec='white', mew=1.5, label=label)
    ax.set_xticks(range(len(mid))); ax.set_xticklabels(mid)
    ax.set_title(f'Context {b}', color='#191919', fontsize=11, loc='left'); ax.set_xlabel('Distance from the sun', color='#666666')
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors='#666666', labelsize=8)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
axes[0][0].set_ylabel('Force probe error / force size', color='#666666'); axes[0][0].set_ylim(bottom=0); axes[0][0].legend(frameon=False, fontsize=9)
fig.suptitle('Where the force probe fails: held-out relative error by distance from the sun', color='#191919', fontsize=12, x=0.01, ha='left')
fig.tight_layout(); fig.savefig(f'{here}/figs/failure.png', dpi=200)
