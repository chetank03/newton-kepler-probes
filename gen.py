"""Generate Kepler orbits. usage: gen.py REPO OUT.npz N SEED_OFFSET [GM_LO GM_HI]

Draws e, a, angle in the same order and with the same seed as the authors' generate_kepler_cv.py,
so with GM = 1 the orbits are identical to theirs. With a GM range, each orbit gets its own central mass
(drawn from a separate random stream, so e, a, angle stay the same as in the GM = 1 dataset)."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import generate_kepler_cv as g

n, off = int(sys.argv[3]), int(sys.argv[4])
lo, hi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (1.0, 1.0)
np.random.seed(g.seed + off)
gm_rng = np.random.RandomState(1000 + off)
traj, P = [], {k: [] for k in ['e', 'a', 'b', 'LRL_x', 'LRL_y', 'GM']}
for _ in range(n):
    e, a, ang = np.random.uniform(0.0, 0.8), np.random.uniform(0.5, 2.0), np.random.uniform(0, 2 * np.pi)
    GM = gm_rng.uniform(lo, hi)
    pos, vel = g.generate_kepler_trajectory(e, a, ang, GM=GM, dt=g.dt, num_points=g.num_points_per_trajectory)
    # self-check: energy of the starting state must give back the semi-major axis (vis-viva)
    assert abs(-GM / (2 * (0.5 * (vel[0] ** 2).sum() - GM / np.linalg.norm(pos[0]))) - a) < 1e-6
    traj.append(pos)
    for k, v in zip(P, [e, a, a * np.sqrt(1 - e ** 2), GM * e * np.cos(ang), GM * e * np.sin(ang), GM]):
        P[k].append(v)      # LRL vector = GM * e, pointing at perihelion
np.savez(sys.argv[2], traj=np.array(traj, dtype=np.float32), **{k: np.array(v, dtype=np.float32) for k, v in P.items()})
print('saved', sys.argv[2], len(traj))
