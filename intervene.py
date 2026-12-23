"""Causal test of the force representation, from the saved fixed-mass checkpoints (no retraining).
usage: intervene.py REPO [--plot]   (--plot: tables and figure from the saved out/intervene.json, no rerun)

A probe shows the force can be read from the activations, not that the model uses it. Here we edit the activations
at the last position and look at the next-position prediction. Physics with step dt = 0.2 says
    next ~ 2 x_t - x_(t-1) + F dt^2,
so if the model uses its internal force, raising that force by dF should move the prediction by about dF dt^2.

Every edit is the smallest change, measured in the covariance of the activations, that sets the readings of chosen
linear probes to chosen values: dh = S A^T (A S A^T)^-1 r, with S the activation covariance, A the stacked probe weights
in raw units and r the wanted change of the readings. This moves activations along directions in which they actually
vary, and keeps the readings of the current and previous position fixed, so the force can be changed without
changing where the model thinks the planet is.
  Steering: change the force reading by eps * F, positions held. Gain = <dpred, dF> / (dt^2 |dF|^2), pooled over
            held-out sequences with 0.3 <= r < 2 (gain 1: the prediction moves exactly as physics says).
            Radial: dF = eps F, along the position. Tangential: dF = eps F rotated by 90 degrees; physics says the
            prediction moves sideways, which is not how a change of the perceived distance to the sun would move it.
  Ablation: set the force reading to its mean, positions held, against random edits of the same size per sequence
            (positions held). Also the ellipse (a, b) reading, and the position reading (how much the input matters).
  Controls: random edits of the same size that also keep the positions; the untrained network; the model's own
            natural gain, i.e. how much of F dt^2 its unedited prediction contains.
Same sequences, probes data and untrained network as run.py (its random-number order is replayed).
Writes out/intervene.json, figs/intervene.png and prints the tables."""
import sys, os, json, time
import numpy as np, torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1])
import kepler_cv_blocksize as K

dev = torch.device('cpu')
tr, te = np.load(f'{here}/data/gm1/train.npz'), np.load(f'{here}/data/gm1/test.npz')
DT2 = 0.2 ** 2
EPS = [-0.5, -0.25, -0.1, 0.1, 0.25, 0.5]
BLOCKS, SEEDS, SITES = (2, 10, 100), (1, 2, 3, 4, 5), ('resid0', 'mlp_hidden0')
N_RAND = {2: 100, 10: 100, 100: 50}
R_BAND = (0.3, 2.0)        # distances where the trained force probe is accurate (report, Figure 6)
NP = 5000


def seqs(d, block, s):
    """as run.py: inputs (N, block, 2), targets, orbit index of every sequence"""
    traj = d['traj']
    if block < 100:
        x, y = K.chop_trajectories_into_sequences(traj, block, seed=s)
        idx = np.repeat(np.arange(len(traj)), len(x) // len(traj))
    else:
        x, y, idx = traj[:, :-1], traj[:, 1:], np.arange(len(traj))
    return torch.tensor(x).float(), torch.tensor(y).float(), idx


def module(model, site):
    return model.transformer.h[0] if site == 'resid0' else model.transformer.h[0].mlp.silu


def run(model, x, site, edit=None):
    """last-position prediction and last-position activation at the site; edit maps (N, d) float64 -> (N, d)"""
    store = {}
    def hook(m, i, o):
        store['h'] = o[:, -1].detach().double().numpy()
        if edit is not None:
            o = o.clone(); o[:, -1] = torch.from_numpy(edit(store['h'])).float()
            return o
    hk = module(model, site).register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        pred = model(x)[0][:, -1].double().numpy()
    hk.remove()
    return pred, store['h']


def fit(f, y):
    """linear probe as in run.py (float64, standardised features), returned in raw units: y ~ f @ W.T + c"""
    mu, sd = f.mean(0), f.std(0) + 1e-12
    m = LinearRegression().fit((f - mu) / sd, y)
    W = m.coef_ / sd
    return W, m.intercept_ - W @ mu


def editor(A, S):
    """dh for wanted reading changes R (N, m): rows of R @ (A S A^T)^-1 A S"""
    G = A @ S @ A.T
    M = np.linalg.solve(G, A @ S)
    return lambda R: R @ M


def gain(dpred, dF, r):
    band = (r >= R_BAND[0]) & (r < R_BAND[1])
    return float((dpred[band] * dF[band]).sum() / (DT2 * (dF[band] ** 2).sum()))


def analyse(model, site, d):
    """all tests for one network at one site; d holds the probe-fit and held-out sequences and targets"""
    _, htr = run(model, d['xtr'], site)
    base, hte = run(model, d['xte'], site)
    ytrue = d['yte']; mse0 = float(((base - ytrue) ** 2).mean())
    mu = htr.mean(0); sdv = htr.std(0) + 1e-12
    S = np.cov(htr.T); S += 1e-9 * np.trace(S) / len(S) * np.eye(len(S))
    P = {k: fit(htr, d['ttr'][k]) for k in ('F', 'x', 'xp', 'ab')}
    r2 = {k: float(r2_score(d['tte'][k], hte @ P[k][0].T + P[k][1])) for k in P}
    WF, Wx, Wp, Wab = P['F'][0], P['x'][0], P['xp'][0], P['ab'][0]
    F, r = d['tte']['F'], d['r']
    out = {'mse': mse0, 'probe_r2': r2}

    # sanity: a zero edit leaves the prediction unchanged
    E = editor(np.vstack([WF, Wx, Wp]), S)
    out['zero_edit_max_change'] = float(np.abs(run(model, d['xte'], site, lambda h: h + E(np.zeros((len(h), 6))))[0] - base).max())

    # natural gain: how much of F dt^2 is in the unedited prediction (and in the true next position)
    lin = 2 * d['pte'] - d['qte']
    out['natural_gain'] = gain(base - lin, F, r)
    out['true_gain'] = gain(ytrue - lin, F, r)

    # steering: force reading + eps F, both positions held; random edits of the same standardised size, positions held
    Ap = np.vstack([Wx, Wp]); Gp = Ap @ S @ Ap.T
    keep_pos = lambda U: U - (U @ Ap.T) @ np.linalg.solve(Gp, Ap @ S)      # removes any change of the position readings
    rng = np.random.default_rng(0)
    size = lambda dh: np.linalg.norm(dh / sdv, axis=1)                      # edit size in standardised units
    def match(U, dh): return U * (size(dh) / (size(U) + 1e-30))[:, None]    # rescale each row of U to the size of dh
    # radial: dF = eps F (force made stronger or weaker; points along the position, so a change of the perceived
    # distance could mimic it). tangential: dF = eps |F| rotated by 90 degrees (physics: the prediction moves sideways;
    # a confusion about the position cannot do that, and the model never saw a sideways force).
    tang = np.stack([-F[:, 1], F[:, 0]], 1)
    out['steer'] = []
    for eps in EPS:
        rec = {'eps': eps}
        for kind, dF in (('radial', eps * F), ('tangential', eps * tang)):
            dh = E(np.hstack([dF, np.zeros((len(F), 4))]))
            dp = run(model, d['xte'], site, lambda h: h + dh)[0] - base
            U = match(keep_pos(rng.standard_normal(dh.shape) * sdv), dh)
            dpr = run(model, d['xte'], site, lambda h: h + U)[0] - base
            rec[kind] = {'gain': gain(dp, dF, r), 'gain_random': gain(dpr, dF, r),
                         'move': float(np.linalg.norm(dp, axis=1).mean()), 'move_random': float(np.linalg.norm(dpr, axis=1).mean()),
                         'move_physics': float(np.linalg.norm(DT2 * dF, axis=1).mean()), 'edit_size': float(size(dh).mean())}
        out['steer'].append(rec)

    # ablation: a reading set to its training mean, positions held. Control: random edits of the same size per
    # sequence, positions held. Position ablation (unconstrained) shows how much the prediction relies on the input.
    def ablate_edit(W, hold=True):
        A = np.vstack([W, Wx, Wp]) if hold else W
        Ed = editor(A, S)
        return lambda h: Ed(np.hstack([(mu - h) @ W.T, np.zeros((len(h), len(A) - len(W)))]))
    def mse_ratio(edit): return float(((run(model, d['xte'], site, edit)[0] - ytrue) ** 2).mean()) / mse0
    dF_abl = ablate_edit(WF)(hte)
    out['ablate'] = {'F': mse_ratio(lambda h: h + ablate_edit(WF)(h)), 'ab': mse_ratio(lambda h: h + ablate_edit(Wab)(h)),
                     'pos': mse_ratio(lambda h: h + ablate_edit(Wx, hold=False)(h)), 'edit_size': float(size(dF_abl).mean())}
    out['ablate']['random'] = []
    for _ in range(N_RAND[d['block']]):
        U = match(keep_pos(rng.standard_normal(hte.shape) * sdv), dF_abl)
        out['ablate']['random'].append(mse_ratio(lambda h: h + U))

    # one worked example (held-out sequence with r closest to 1), eps = +0.25
    i = int(np.argmin(np.abs(r - 1.0)))
    dF = 0.25 * F
    moved, _ = run(model, d['xte'][i:i + 1], site, lambda h: h + E(np.hstack([dF[i:i + 1], np.zeros((1, 4))])))
    out['example'] = {'r': float(r[i]), 'F': F[i].tolist(), 'dF': dF[i].tolist(), 'dpred': (moved[0] - base[i]).tolist(),
                      'physics_dpred': (DT2 * dF[i]).tolist()}
    return out


def compute():
    rows, t0 = [], time.time()
    for block in BLOCKS:
        for seed in SEEDS:
            np.random.seed(seed); torch.manual_seed(seed)        # run.py's order: data, probe sets, then the untrained model
            xtr, ytr, itr = seqs(tr, block, seed); xte, yte, ite = seqs(te, block, seed + 1)
            ptr, pte = torch.randperm(len(xtr))[:NP], torch.randperm(len(xte))[:NP]
            nets = {'untrained': K.setup_model(block_size=block, n_layer=2, n_embd=32, device=dev)}
            nets['trained'] = K.setup_model(block_size=block, n_layer=2, n_embd=32, device=dev)
            nets['trained'].load_state_dict(torch.load(f'{here}/out/gm1/b{block}_s{seed}.pt', map_location=dev))

            def tg(x, idx, dset):
                p, q = x[:, -1].double().numpy(), x[:, -2].double().numpy()
                r = np.sqrt((p ** 2).sum(1))
                return {'F': -p / r[:, None] ** 3, 'x': p, 'xp': q, 'ab': np.stack([dset['a'][idx], dset['b'][idx]], 1)}, p, q, r
            ttr, _, _, _ = tg(xtr[ptr], itr[ptr], tr)
            tte, pte_, qte_, r = tg(xte[pte], ite[pte], te)
            d = {'block': block, 'xtr': xtr[ptr], 'xte': xte[pte], 'yte': yte[pte][:, -1].double().numpy(),
                 'ttr': ttr, 'tte': tte, 'pte': pte_, 'qte': qte_, 'r': r}

            stored = json.load(open(f'{here}/out/gm1/b{block}_s{seed}.json'))
            with torch.no_grad():
                mse_check = float(K.compute_loss_with_mask(nets['trained'](xte[:4000])[0], yte[:4000]))
            for net, model in nets.items():
                for site in SITES:
                    row = {'block': block, 'seed': seed, 'net': net, 'site': site, **analyse(model, site, d)}
                    fx_stored = stored[net]['sites'][site]['Fx'][0]
                    row['check'] = {'test_mse': [mse_check, stored['test_mse_clean']], 'Fx_r2_stored': fx_stored}
                    rows.append(row)
            print(f'done context {block} seed {seed}  ({time.time() - t0:.0f} s)', flush=True)
    json.dump(rows, open(f'{here}/out/intervene.json', 'w'))
    return rows


rows = json.load(open(f'{here}/out/intervene.json')) if '--plot' in sys.argv else compute()


# ---------- tables ----------
def sel(block, net, site): return [x for x in rows if x['block'] == block and x['net'] == net and x['site'] == site]
def ms(v, f='.2f'): return f'{np.mean(v):{f}} ± {np.std(v):{f}}'
def sm(y, kind, key): return np.mean([s[kind][key] for s in y['steer']])     # mean over eps


def tables(rows_sel, BL, sites, out=print):
    for site in sites:
        out(f'\n### Steering the force reading at {site} (positions held fixed)\n')
        out('Gain: how far the prediction moves along dF, in units of dF * dt^2 (1 = as physics says), mean over '
            f'eps in {EPS}, distances {R_BAND[0]} to {R_BAND[1]}. Move ratio: mean shift of the prediction for the force '
            'edit over a random edit of the same size. Natural gain: share of F * dt^2 in the unedited prediction.\n')
        out('| Context | Network | Gain: radial | Gain: tangential | Gain: random | Move ratio: radial | Move ratio: tangential | Natural gain | Force probe R2 |\n|---|---|---|---|---|---|---|---|---|')
        for b in BL:
            for net in ('trained', 'untrained'):
                x = rows_sel(b, net, site)
                mr = lambda k: [sm(y, k, 'move') / sm(y, k, 'move_random') for y in x]
                nat = ms([y['natural_gain'] for y in x]) if net == 'trained' else 'n/a'
                out(f'| {b} | {net} | {ms([sm(y, "radial", "gain") for y in x])} | {ms([sm(y, "tangential", "gain") for y in x])} | '
                    f'{ms([(sm(y, "radial", "gain_random") + sm(y, "tangential", "gain_random")) / 2 for y in x])} | '
                    f'{ms(mr("radial"))} | {ms(mr("tangential"))} | {nat} | {ms([y["probe_r2"]["F"] for y in x])} |')
        out(f'\n### Removing a reading at {site} (test MSE after / before)\n')
        out('Force and ellipse: the reading set to its mean, positions held. Random: an edit of the same size per sequence, '
            'positions held (median over random directions). Position: the position reading set to its mean.\n')
        out('| Context | Network | Force | Random, same size | Force / random | Ellipse | Position |\n|---|---|---|---|---|---|---|')
        for b in BL:
            for net in ('trained', 'untrained'):
                x = rows_sel(b, net, site)
                rnd = [np.median(y['ablate']['random']) for y in x]
                out(f'| {b} | {net} | {ms([y["ablate"]["F"] for y in x])} | {ms(rnd)} | '
                    f'{ms([y["ablate"]["F"] / m for y, m in zip(x, rnd)])} | {ms([y["ablate"]["ab"] for y in x])} | '
                    f'{ms([y["ablate"]["pos"] for y in x], ".1f")} |')


worst = max(abs(x['check']['test_mse'][0] - x['check']['test_mse'][1]) for x in rows)
def r2_gap(site):       # our force-probe R2 against the stored one (mean of Fx and Fy, same site), all networks
    def stored(x): st = json.load(open(f"{here}/out/gm1/b{x['block']}_s{x['seed']}.json"))[x['net']]['sites'][site]; return (st['Fx'][0] + st['Fy'][0]) / 2
    return max(abs(x['probe_r2']['F'] - stored(x)) for x in rows if x['site'] == site)
print(f'\nchecks: largest test-MSE difference to stored {worst:.1e}; '
      f'largest zero-edit change {max(x["zero_edit_max_change"] for x in rows):.1e}; '
      f'largest force-probe R2 difference to stored: resid0 {r2_gap("resid0"):.3f}, '
      f'mlp_hidden0 {r2_gap("mlp_hidden0"):.3f} (near-collinear features: not stable between machines)')
tables(sel, BLOCKS, SITES)
ex = sel(2, 'trained', 'resid0')[0]['example']
print(f'\nWorked example (context 2, seed 1, resid0, eps 0.25, r = {ex["r"]:.2f}): F = {np.round(ex["F"], 3)}, '
      f'dF = {np.round(ex["dF"], 3)}, prediction moved {np.round(ex["dpred"], 4)}, physics says {np.round(ex["physics_dpred"], 4)}')
print(f'true next position: gain {np.mean([x["true_gain"] for x in rows]):.2f} (a check on the physics formula at dt = 0.2)')


# ---------- figure (report Figure 8) ----------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SITE, INK, MUTED = 'resid0', '#191919', '#666666'
xs = np.arange(len(BLOCKS))
def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, loc='left')
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
    ax.set_xticks(xs); ax.set_xticklabels([str(b) for b in BLOCKS]); ax.set_xlabel('Context length (past positions)', color=MUTED)
def eb(ax, x, v, c, ls, label, marker='o'):
    ax.errorbar(x, v.mean(1), v.std(1), color=c, ls=ls, lw=2, marker=marker, ms=6, mec='white', mew=1.5, capsize=3, label=label)
def both(y, key): return (sm(y, 'radial', key) + sm(y, 'tangential', key)) / 2

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
ax = axes[0]
eb(ax, xs - 0.12, np.array([[sm(y, 'radial', 'gain') for y in sel(b, 'trained', SITE)] for b in BLOCKS]), '#257de0', '-', 'Trained: radial')
eb(ax, xs, np.array([[sm(y, 'tangential', 'gain') for y in sel(b, 'trained', SITE)] for b in BLOCKS]), '#0f9d76', '-', 'Trained: tangential')
eb(ax, xs + 0.12, np.array([[both(y, 'gain') for y in sel(b, 'untrained', SITE)] for b in BLOCKS]), '#f47230', '--', 'Untrained')
eb(ax, xs + 0.24, np.array([[both(y, 'gain_random') for y in sel(b, 'trained', SITE)] for b in BLOCKS]), '#8c8c8c', ':', 'Trained: random edit', 's')
nat = np.array([[y['natural_gain'] for y in sel(b, 'trained', SITE)] for b in BLOCKS]).mean(1)
ax.plot(xs - 0.12, nat, color='#257de0', ls='', marker='_', ms=16, mew=2, label='Trained: own share of $F\\Delta t^2$')
ax.axhline(1, color=MUTED, lw=1, ls='--'); ax.axhline(0, color='#cccccc', lw=0.8)
ax.set_ylabel('Gain (1 = as physics says)', color=MUTED); style(ax, 'Steering the force reading'); ax.legend(frameon=False, fontsize=7.5, loc='upper left')

ax = axes[1]
for j, (net, c, ls) in enumerate((('trained', '#257de0', '-'), ('untrained', '#f47230', '--'))):
    v = np.array([[y['ablate']['F'] / np.median(y['ablate']['random']) for y in sel(b, net, SITE)] for b in BLOCKS])
    eb(ax, xs + (j - 0.5) * 0.12, v, c, ls, net.capitalize())
ax.axhline(1, color=MUTED, lw=1, ls='--')
ax.set_ylabel('Error increase vs random edit', color=MUTED); style(ax, 'Removing the force reading'); ax.legend(frameon=False, fontsize=8)

fig.suptitle('Causal test: editing the activations after the first block, positions held fixed (5 seeds)', color=INK, fontsize=12, x=0.01, ha='left')
fig.tight_layout(); fig.savefig(f'{here}/figs/intervene.png', dpi=200)
print('wrote out/intervene.json and figs/intervene.png')
