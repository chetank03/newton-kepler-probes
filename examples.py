"""Example model outputs: one-step-ahead predictions along three held-out orbits. usage: examples.py REPO
Context 2 predicts each point from the previous two; context 100 predicts each point from all earlier points.
Inputs are clean (no noise). Writes figs/examples.png."""
import sys, os
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1])
import kepler_cv_blocksize as K
te = np.load(f'{here}/data/gm1/test.npz')
picks = [int(np.argmin(np.abs(te['e'] - e))) for e in (0.1, 0.45, 0.78)]      # low, medium, high eccentricity

def predict(block, traj):
    """one-step-ahead predictions for points block..99 of one orbit"""
    m = K.setup_model(block_size=block, n_layer=2, n_embd=32, device=torch.device('cpu'))
    m.load_state_dict(torch.load(f'{here}/out/gm1/b{block}_s1.pt', map_location='cpu')); m.eval()
    x = torch.tensor(traj).float()
    with torch.no_grad():
        if block == 100: return m(x[None, :-1])[0][0].numpy()                  # position t predicts point t+1
        w = torch.stack([x[t - block:t] for t in range(block, len(x))])
        return m(w)[0][:, -1].numpy()

fig, axes = plt.subplots(2, 3, figsize=(10.5, 7))
for r, block in enumerate((2, 100)):
    for c, i in enumerate(picks):
        ax, traj = axes[r][c], te['traj'][i]
        pred = predict(block, traj); true = traj[-len(pred):]
        rmse = float(np.sqrt(((pred - true) ** 2).sum(1).mean()))
        ax.plot(*traj.T, color='#b3b3b3', lw=2, label='True orbit', zorder=1)
        ax.scatter(*pred.T, s=14, color='#257de0', edgecolor='white', lw=0.5, label='One-step prediction', zorder=2)
        ax.scatter([0], [0], marker='*', s=90, color='#191919', zorder=3)
        ax.set_aspect('equal'); ax.tick_params(colors='#666666', labelsize=8)
        ax.set_title(f'e = {te["e"][i]:.2f},  RMSE {rmse:.3f}', fontsize=10, color='#191919', loc='left')
        if c == 0: ax.set_ylabel(f'Context {block}', fontsize=11, color='#191919')
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=9, loc='lower center', ncol=2)
fig.suptitle('One-step-ahead predictions on held-out orbits (star = sun)', color='#191919', fontsize=12, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{here}/figs/examples.png', dpi=200)
print('saved figs/examples.png')
