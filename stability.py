"""Do the probe scores depend on the machine, or on the exact least-squares fit?
usage: stability.py REPO [OUT.json]         re-probe, write OUT.json (default out/stability.json), print the table
       stability.py --diff A.json B.json    table of A, and the largest score differences between A and B

Re-probes the saved fixed-mass checkpoints (no retraining) at every site, with the plain least-squares probe
of run.py and with ridge penalties (features standardised, 5,000 sequences, so a penalty of 0.01 only touches
directions whose variance is below about 1e-5 of one feature's). Also probes the raw inputs directly, with
no network, using every position in the window.
Machine check: run it on GPU and again with CUDA_VISIBLE_DEVICES=-1, then --diff the two files. The activations
then differ only by rounding, so any change in a score is numerical.
Saved: out/stability.json (GPU) and out/stability_cpu.json."""
import sys, os, json
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
BLOCKS, SEEDS, NETS = (2, 5, 10, 20, 50, 100), (1, 2, 3, 4, 5), ('trained', 'untrained')
ALPHAS = (1e-4, 1e-2, 1.0)
FITS = ['ols'] + [f'ridge{a:g}' for a in ALPHAS]
TARGETS = {'force': ['Fx', 'Fy'], 'ellipse': ['a', 'b']}


def compute(repo):
    import torch
    from sklearn.linear_model import Ridge
    head = open(f'{here}/run.py').read().split("\nres = {'block'")[0]      # run.py up to training: data, sites, probe
    res = {}
    for block in BLOCKS:
        for seed in SEEDS:
            ns = {}
            sys.argv = ['run.py', repo, f'{here}/data/gm1', '', str(block), str(seed)]
            exec(head, ns)                                                   # same random-number order as run.py
            ols = ns['LinearRegression']
            model = ns['K'].setup_model(block_size=block, n_layer=2, n_embd=32, device=ns['dev'])
            r = {'device': ns['dev'].type}
            for net in ('untrained', 'trained'):
                if net == 'trained':
                    model.load_state_dict(torch.load(f'{here}/out/gm1/b{block}_s{seed}.pt', map_location=ns['dev']))
                for name, fit in zip(FITS, [ols] + [lambda a=a: Ridge(alpha=a) for a in ALPHAS]):
                    ns['LinearRegression'] = fit                             # probe() looks the name up at call time
                    r[f'{net}_{name}'] = ns['probe_model'](model)[0]['sites']
            flat = lambda x: x.reshape(len(x), -1).cpu().numpy()             # no network: every input position in the window
            for name, fit in zip(FITS, [ols] + [lambda a=a: Ridge(alpha=a) for a in ALPHAS]):
                ns['LinearRegression'] = fit
                r[f'raw_{name}'] = ns['probe'](flat(ns['xtr'][ns['ptr']]), flat(ns['xte'][ns['pte']]), ns['ttr'], ns['tte'])
            stored = json.load(open(f'{here}/out/gm1/b{block}_s{seed}.json'))
            gap = max(abs(r[f'{n}_ols'][s][k][0] - v[0]) for n in NETS for s, t in stored[n]['sites'].items() for k, v in t.items())
            print(block, seed, r['device'], f'largest difference to the stored sweep: {gap:.4f}', flush=True)
            res[f'b{block}_s{seed}'] = r
    return res


def best(d, block, seed, net, fit, target):       # best-site held-out R2, as in plot.py
    sites = d[f'b{block}_s{seed}'][f'{net}_{fit}']
    return np.mean([max(sites[s][k][0] for s in sites) for k in TARGETS[target]])


def table(d):
    print('\n### Probe penalty (best-site held-out R2, trained / untrained, mean over 5 seeds)\n')
    print('| Target | Context | ' + ' | '.join('No penalty' if f == 'ols' else f'Ridge {f[5:]}' for f in FITS) + ' |\n|---|---|' + '---|' * len(FITS))
    for t in TARGETS:
        for b in BLOCKS:
            print(f'| {t} | {b} | ' + ' | '.join(' / '.join(f'{np.mean([best(d, b, s, n, f, t) for s in SEEDS]):.3f}' for n in NETS) for f in FITS) + ' |')
    if 'raw_ols' in d['b2_s1']:
        print('\n### Raw-input baseline: linear probe on every input position in the window, no network (held-out R2, mean over 5 seeds)\n')
        print('| Target | Context | ' + ' | '.join('No penalty' if f == 'ols' else f'Ridge {f[5:]}' for f in FITS) + ' |\n|---|---|' + '---|' * len(FITS))
        for t in TARGETS:
            for b in BLOCKS:
                print(f'| {t} | {b} | ' + ' | '.join(f"{np.mean([d[f'b{b}_s{s}'][f'raw_{f}'][k][0] for s in SEEDS for k in TARGETS[t]]):.3f}" for f in FITS) + ' |')


if sys.argv[1] == '--diff':
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    table(a)
    print(f"\n### Machine dependence ({a['b2_s1']['device']} vs {b['b2_s1']['device']}): largest change of a held-out R2\n")
    print('| Probe | Any site, any target | Scores changed by more than 0.01 | Best site, force | Best site, ellipse |\n|---|---|---|---|---|')
    for f in FITS:
        d = [(abs(v[0] - b[run][f'{n}_{f}'][s][k][0]), run, n, s, k) for run in a for n in NETS for s, t in a[run][f'{n}_{f}'].items() for k, v in t.items()]
        top = max(d)
        bd = {t: max(abs(best(a, bl, sd, n, f, t) - best(b, bl, sd, n, f, t)) for bl in BLOCKS for sd in SEEDS for n in NETS) for t in TARGETS}
        print(f"| {f} | {top[0]:.3f} ({', '.join(top[1:])}) | {sum(x[0] > 0.01 for x in d)} of {len(d)} | {bd['force']:.3f} | {bd['ellipse']:.3f} |")
else:
    out = sys.argv[2] if len(sys.argv) > 2 else f'{here}/out/stability.json'      # read now: compute() rewrites sys.argv
    res = compute(sys.argv[1])
    json.dump(res, open(out, 'w'))
    table(res)
