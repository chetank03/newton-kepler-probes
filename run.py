"""Train the authors' regression transformer at one context length, then probe it.
usage: run.py REPO DATA_DIR OUT.json BLOCK SEED [N_STEPS] [WIDTH] [DEPTH] [CURVE_EVERY]

Training follows the authors' kepler_cv_blocksize.py: 2 layers, n_embd 32, 1 head, AdamW lr 1e-3 (x0.1 at half),
input noise 0.1, batch 128*100/block, loss on the last position when block < 100.
Probes differ from the authors' on purpose: fitted on training orbits and scored on held-out orbits,
at the last position, and repeated on the same network before training and on raw inputs."""
import sys, json, time
import numpy as np, torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

repo, data, out, block, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
n_steps = int(sys.argv[6]) if len(sys.argv) > 6 else 20001
width = int(sys.argv[7]) if len(sys.argv) > 7 else 32
depth = int(sys.argv[8]) if len(sys.argv) > 8 else 2
curve_every = int(sys.argv[9]) if len(sys.argv) > 9 else 0     # if > 0, probe during training every this many steps
sys.path.insert(0, repo)
import kepler_cv_blocksize as K

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if dev.type == 'cpu':
    torch.set_num_threads(1)          # lets several runs share a CPU
np.random.seed(seed); torch.manual_seed(seed)
tr, te = np.load(f'{data}/train.npz'), np.load(f'{data}/test.npz')
POWER = float(tr['p']) if 'p' in tr.files else 2.0       # force law GM / r^POWER
PARAMS = [k for k in ['a', 'b', 'LRL_x', 'LRL_y', 'e', 'energy', 'Lz'] if k in tr.files] + (['GM'] if tr['GM'].std() > 0 else [])


def seqs(d, s):
    """inputs (N, block, 2), targets, and the orbit index of every sequence"""
    traj = d['traj']
    if block < 100:
        x, y = K.chop_trajectories_into_sequences(traj, block, seed=s)
        idx = np.repeat(np.arange(len(traj)), len(x) // len(traj))
    else:
        x, y, idx = traj[:, :-1], traj[:, 1:], np.arange(len(traj))
    return torch.tensor(x).float().to(dev), torch.tensor(y).float().to(dev), idx


def acts(model, x):
    """last-position activations at every probe site, plus the model's prediction"""
    store, hooks = {}, []
    def grab(name): return lambda m, i, o: store.__setitem__(name, o[:, -1].detach().cpu().numpy())
    hooks.append(model.input_embedding.register_forward_hook(grab('embed')))
    for l, b in enumerate(model.transformer.h):
        hooks += [b.attn.register_forward_hook(grab(f'attn{l}')), b.mlp.silu.register_forward_hook(grab(f'mlp_hidden{l}')),
                  b.mlp.register_forward_hook(grab(f'mlp_out{l}')), b.register_forward_hook(grab(f'resid{l}'))]
    hooks.append(model.transformer.ln_f.register_forward_hook(grab('ln_f')))
    model.eval()
    with torch.no_grad():
        pred = model(x)[0][:, -1].cpu().numpy()
    for h in hooks: h.remove()
    return store, pred


def targets(x, idx, d):
    p = x[:, -1].cpu().numpy(); gm = d['GM'][idx]; r = np.sqrt((p ** 2).sum(1))
    t = {'Fx': -gm * p[:, 0] / r ** (POWER + 1), 'Fy': -gm * p[:, 1] / r ** (POWER + 1), 'F_mag': gm / r ** POWER}   # force at the current position
    t.update({k: d[k][idx] for k in PARAMS}); return t


def probe(ftr, fte, ttr, tte):
    """per target: [held-out R2, in-sample R2] of a linear probe.
    Features go to float64 and are standardised first: untrained activations have a condition number
    near 1e8, and a float32 least-squares fit on them gives different scores on different machines."""
    ftr, fte = ftr.astype(np.float64), fte.astype(np.float64)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-12
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    res = {}
    for k in ttr:
        m = LinearRegression().fit(ftr, ttr[k])
        res[k] = [float(r2_score(tte[k], m.predict(fte))), float(r2_score(ttr[k], m.predict(ftr)))]
    return res


xtr, ytr, itr = seqs(tr, seed); xte, yte, ite = seqs(te, seed + 1)
NP = 5000
ptr, pte = torch.randperm(len(xtr))[:NP], torch.randperm(len(xte))[:NP]
ttr, tte = targets(xtr[ptr], itr[ptr], tr), targets(xte[pte], ite[pte], te)


def probe_model(model):
    atr, ptr_pred = acts(model, xtr[ptr]); ate, pte_pred = acts(model, xte[pte])
    sites = {s: probe(atr[s], ate[s], ttr, tte) for s in atr}
    best = {k: max((sites[s][k][0], s) for s in sites) for k in ttr}     # best site by held-out R2
    return {'sites': sites, 'best': best}, (ptr_pred, pte_pred)


res = {'block': block, 'seed': seed, 'n_steps': n_steps, 'width': width, 'depth': depth, 'power': POWER, 'device': dev.type, 'curve': []}
model = K.setup_model(block_size=block, n_layer=depth, n_embd=width, device=dev)
res['untrained'], _ = probe_model(model)

bs = 128 * 100 // block
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
t0 = time.time(); model.train()
for i in range(n_steps):
    if i == n_steps // 2:
        for grp in opt.param_groups: grp['lr'] *= 0.1
    b = torch.randint(0, len(xtr), (bs,), device=dev)
    loss = K.compute_loss_with_mask(model(xtr[b] + 0.1 * torch.randn_like(xtr[b]))[0], ytr[b])
    loss.backward(); opt.step(); opt.zero_grad()
    if i % 2000 == 0: print(block, i, round(loss.item(), 6), round(time.time() - t0), flush=True)
    if curve_every and (i + 1) % curve_every == 0:      # best-site held-out R2 of every target at this step
        res['curve'].append({'step': i + 1, **{k: v[0] for k, v in probe_model(model)[0]['best'].items()}})
        model.train()
res['train_minutes'] = (time.time() - t0) / 60
model.eval()
with torch.no_grad():
    res['test_mse_clean'] = float(K.compute_loss_with_mask(model(xte[:4000])[0], yte[:4000]))
res['trained'], (ptr_pred, pte_pred) = probe_model(model)

# controls with no learned representation: the last (up to 2) raw positions, alone and with the next position
def raw(x): return x[:, -min(2, block):].reshape(len(x), -1).cpu().numpy()
last = lambda y: y[:, -1].cpu().numpy()
res['raw_inputs'] = probe(raw(xtr[ptr]), raw(xte[pte]), ttr, tte)
res['raw_inputs_plus_prediction'] = probe(np.hstack([raw(xtr[ptr]), ptr_pred]), np.hstack([raw(xte[pte]), pte_pred]), ttr, tte)
res['raw_inputs_plus_true_next'] = probe(np.hstack([raw(xtr[ptr]), last(ytr[ptr])]), np.hstack([raw(xte[pte]), last(yte[pte])]), ttr, tte)
torch.save(model.state_dict(), out.replace('.json', '.pt'))     # lets probes be redone without retraining
json.dump(res, open(out, 'w'))
print('done', block, seed, res['test_mse_clean'], round(res['train_minutes'], 1))
