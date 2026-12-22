"""Run every experiment, skipping results that already exist. usage: sweep.py REPO [--jobs N] [--steps N]
gm1   = authors' setup, central mass fixed at 1
gmvar = each orbit has its own central mass in [0.5, 2], so two positions no longer determine the force
width = fixed mass, model width 16, 64, 128 at context 2 and 100 (width 32 is in gm1)
depth = fixed mass, 1 and 4 layers at context 2 and 100 (2 layers is in gm1)
law20, law15 = force GM / r^p with p = 2 and p = 1.5, contexts 2, 10, 100
curve = fixed mass, contexts 2 and 100, probes every 1000 training steps"""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument('repo'); ap.add_argument('--jobs', type=int, default=1)
ap.add_argument('--steps', type=int, default=20001); a = ap.parse_args()
py, here = sys.executable, os.path.dirname(os.path.abspath(__file__))
SETS = {'gm1': ([], [2, 5, 10, 20, 50, 100]), 'gmvar': (['0.5', '2.0'], [2, 3, 5, 10, 20, 50, 100])}
jobs = []
for name, (gm, blocks) in SETS.items():
    d, o = f'{here}/data/{name}', f'{here}/out/{name}'
    os.makedirs(d, exist_ok=True); os.makedirs(o, exist_ok=True)
    for split, n, off in [('train', 10000, 0), ('test', 2000, 1)]:
        if not os.path.exists(f'{d}/{split}.npz'):
            subprocess.run([py, f'{here}/gen.py', a.repo, f'{d}/{split}.npz', str(n), str(off)] + gm, check=True)
    jobs += [[py, f'{here}/run.py', a.repo, d, f'{o}/b{b}_s{s}.json', str(b), str(s), str(a.steps)]
             for b in blocks for s in range(1, 6) if not os.path.exists(f'{o}/b{b}_s{s}.json')]
# width study on the fixed-mass data: does the untrained score grow with the number of random features?
o = f'{here}/out/width'; os.makedirs(o, exist_ok=True)
jobs += [[py, f'{here}/run.py', a.repo, f'{here}/data/gm1', f'{o}/w{w}_b{b}_s{s}.json', str(b), str(s), str(a.steps), str(w)]
         for w in (16, 64, 128) for b in (2, 100) for s in range(1, 6) if not os.path.exists(f'{o}/w{w}_b{b}_s{s}.json')]
# depth study on the fixed-mass data (depth 2 is in gm1)
o = f'{here}/out/depth'; os.makedirs(o, exist_ok=True)
jobs += [[py, f'{here}/run.py', a.repo, f'{here}/data/gm1', f'{o}/d{d}_b{b}_s{s}.json', str(b), str(s), str(a.steps), '32', str(d)]
         for d in (1, 4) for b in (2, 100) for s in range(1, 6) if not os.path.exists(f'{o}/d{d}_b{b}_s{s}.json')]
# force-law study: same starting conditions, force GM / r^p with p = 2 (inverse-square) and p = 1.5 (orbits do not close)
for name, p in [('law20', '2.0'), ('law15', '1.5')]:
    d, o = f'{here}/data/{name}', f'{here}/out/{name}'
    os.makedirs(d, exist_ok=True); os.makedirs(o, exist_ok=True)
    for split, n, off in [('train', 10000, 0), ('test', 2000, 1)]:
        if not os.path.exists(f'{d}/{split}.npz'):
            subprocess.run([py, f'{here}/gen.py', a.repo, f'{d}/{split}.npz', str(n), str(off), '1.0', '1.0', p], check=True)
    jobs += [[py, f'{here}/run.py', a.repo, d, f'{o}/b{b}_s{s}.json', str(b), str(s), str(a.steps)]
             for b in (2, 10, 100) for s in range(1, 6) if not os.path.exists(f'{o}/b{b}_s{s}.json')]
# training curves: probe every 1000 steps (fixed mass, 3 seeds)
o = f'{here}/out/curve'; os.makedirs(o, exist_ok=True)
jobs += [[py, f'{here}/run.py', a.repo, f'{here}/data/gm1', f'{o}/b{b}_s{s}.json', str(b), str(s), str(a.steps), '32', '2', '1000']
         for b in (2, 100) for s in (1, 2, 3) if not os.path.exists(f'{o}/b{b}_s{s}.json')]
print(len(jobs), 'runs to do', flush=True)
def go(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout.strip().splitlines() or ['?'])[-1] if r.returncode == 0 else f'FAILED {cmd[-4:]}\n{r.stderr[-800:]}', flush=True)
with ThreadPoolExecutor(a.jobs) as ex: list(ex.map(go, jobs))
