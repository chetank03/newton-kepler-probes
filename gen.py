"""Generate Kepler orbits. usage: gen.py REPO OUT.npz N SEED_OFFSET [GM_LO GM_HI] [POWER]

Draws e, a, angle in the same order and with the same seed as the authors' generate_kepler_cv.py,
so with GM = 1 the orbits are identical to theirs. With a GM range, each orbit gets its own central mass
(drawn from a separate random stream, so e, a, angle stay the same as in the GM = 1 dataset).
With POWER p the force is GM / r^p instead of inverse-square, and the orbit is saved with its energy and angular
momentum instead of ellipse parameters (for p other than 2 the orbits do not close, so there is no ellipse)."""
import sys
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, sys.argv[1])
import generate_kepler_cv as g

n, off = int(sys.argv[3]), int(sys.argv[4])
lo, hi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (1.0, 1.0)
p = float(sys.argv[7]) if len(sys.argv) > 7 else None


def orbit(e, a, ang, GM, p):
    """Central force GM / r^p, started at the inner turning point with sqrt(1 + e) times the circular speed there.
    For p = 2 this is exactly the authors' Kepler start. Same solver settings and time grid as theirs."""
    rp, n = a * (1 - e), g.num_points_per_trajectory
    v = np.sqrt((1 + e) * GM * rp ** (1 - p))
    f = lambda t, y: [y[2], y[3], -GM * y[0] / np.hypot(y[0], y[1]) ** (p + 1), -GM * y[1] / np.hypot(y[0], y[1]) ** (p + 1)]
    sol = solve_ivp(f, (0, n * g.dt), [rp * np.cos(ang), rp * np.sin(ang), -v * np.sin(ang), v * np.cos(ang)],
                    t_eval=np.linspace(0, n * g.dt, n), rtol=1e-8, atol=1e-8)
    return sol.y[:2].T, sol.y[2:].T


np.random.seed(g.seed + off)
gm_rng = np.random.RandomState(1000 + off)
traj, P = [], {k: [] for k in (['e', 'a', 'b', 'LRL_x', 'LRL_y', 'GM'] if p is None else ['e', 'energy', 'Lz', 'GM'])}
for _ in range(n):
    e, a, ang = np.random.uniform(0.0, 0.8), np.random.uniform(0.5, 2.0), np.random.uniform(0, 2 * np.pi)
    GM = gm_rng.uniform(lo, hi)
    if p is None:
        pos, vel = g.generate_kepler_trajectory(e, a, ang, GM=GM, dt=g.dt, num_points=g.num_points_per_trajectory)
        # self-check: energy of the starting state must give back the semi-major axis (vis-viva)
        assert abs(-GM / (2 * (0.5 * (vel[0] ** 2).sum() - GM / np.linalg.norm(pos[0]))) - a) < 1e-6
        vals = [e, a, a * np.sqrt(1 - e ** 2), GM * e * np.cos(ang), GM * e * np.sin(ang), GM]   # LRL = GM * e, towards perihelion
    else:
        pos, vel = orbit(e, a, ang, GM, p)
        en = 0.5 * (vel ** 2).sum(1) - GM / ((p - 1) * np.linalg.norm(pos, axis=1) ** (p - 1))
        assert en[0] < 0 and abs(en[-1] - en[0]) < 1e-4 * abs(en[0])     # self-check: bound orbit, energy conserved
        vals = [e, en[0], pos[0, 0] * vel[0, 1] - pos[0, 1] * vel[0, 0], GM]
    traj.append(pos)
    for k, v in zip(P, vals): P[k].append(v)
extra = {} if p is None else {'p': np.float32(p)}
np.savez(sys.argv[2], traj=np.array(traj, dtype=np.float32), **{k: np.array(v, dtype=np.float32) for k, v in P.items()}, **extra)
print('saved', sys.argv[2], len(traj))
