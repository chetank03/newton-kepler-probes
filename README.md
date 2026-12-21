# Newton or Kepler? Probe controls for world models in transformers

Liu et al. ("From Kepler to Newton: Inductive Biases Guide Learned World Models in Transformers", ICML 2026)
train a small transformer to predict planetary orbits and report that its internal representation depends on the
context length: with 2 past positions a linear probe can read out the gravitational force ("Newtonian" model), and
with 100 past positions it can read out the ellipse parameters ("Keplerian" model).

**Question.** How much of that probe evidence is already present in the same network before any training?

**Short answer.**
- The baseline reproduces (force R2 0.983 at context 2, ellipse R2 0.997 at context 100, using the authors' probe protocol).
- Ellipse parameters are just as decodable from an untrained network as from a trained one, at every context length.
- Force at context 2 is learned: relative error of the force probe drops from 24-53% (untrained) to 5-13% (trained).
  At context 10 and 100 the trained and untrained networks are about equally poor.
- When each orbit has its own central mass, training creates a representation of that mass at long context
  (R2 0.88 trained against 0.31 untrained at context 100).
- The untrained network's scores grow with model width (force at context 2: 0.80 at width 16, 0.89 at width 128)
  while the trained force score stays near 0.96, which supports a random-feature explanation.

## Setup

    git clone https://github.com/KindXiaoming/newton-kepler repo     # authors' model and data generator
    pip install -r requirements.txt

The authors' code is imported from `repo/` and is not redistributed here. Commit used: `d1e37bd`.

## Reproduce

    python sweep.py repo --jobs 3      # generates data, runs all 95 trainings (resumable)
    python plot.py                     # figs/gm1.png, figs/gmvar.png, figs/width.png, result tables
    python analysis.py repo            # authors' probe protocol, failure cases (figs/failure.png)
    python examples.py repo            # example predictions (figs/examples.png)

A single run: `python run.py repo data/gm1 out/gm1/b2_s1.json 2 1` (context 2, seed 1).

Saved results are in `out/` (one JSON per run, with every probe site) and all printed tables are in `results.md`,
so the figures and tables can be regenerated with `plot.py` without training. `analysis.py` and `examples.py`
need the checkpoints, which `sweep.py` writes next to the JSON files.

## Files

| File | Purpose |
|---|---|
| `gen.py` | Orbit data. Same random draws as the authors' generator; optional per-orbit central mass |
| `run.py` | Trains the authors' model at one context length, then runs all probes and controls |
| `sweep.py` | All context lengths x 5 seeds for both datasets, plus the width study |
| `plot.py` | Mean and standard deviation over seeds, figures and tables |
| `analysis.py` | Authors' probe protocol next to ours, and failure cases |
| `examples.py` | One-step-ahead predictions on held-out orbits |
| `results.md` | All result tables |

## Experimental setup

**Data.** Two-body orbits around a fixed sun, generated with the authors' code: eccentricity in [0, 0.8],
semi-major axis in [0.5, 2], random orientation, 100 points per orbit with time step 0.2. 10000 training orbits
and 2000 held-out orbits (different random seed).
- `gm1`: central mass GM = 1 for every orbit (the paper's setup).
- `gmvar`: GM drawn per orbit from [0.5, 2]; eccentricity, semi-major axis and orientation are identical to `gm1`.

**Model and training.** As in the authors' `kepler_cv_blocksize.py`: 2-layer, 1-head transformer of width 32 with
continuous 2D inputs and outputs (regression), AdamW, learning rate 1e-3 reduced to 1e-4 halfway, no weight decay,
Gaussian input noise 0.1, 20001 steps, batch size 128 * 100 / context. Loss on the last position for context < 100.

**Sweep.** Context lengths 2, 5, 10, 20, 50, 100 (plus 3 for `gmvar`), seeds 1 to 5. The seed changes the model
initialisation and the sampling of sequences; the orbit data is fixed. 65 runs in total.

**Width study.** Fixed-mass data, widths 16, 64 and 128 at contexts 2 and 100, 5 seeds (30 more runs; width 32 is
the main sweep). Depth, steps and data are unchanged.

**Probes.** Linear regression from the activations at the last position to the target: force at the current
position (Fx, Fy), ellipse semi-axes (a, b), Laplace-Runge-Lenz vector, eccentricity, and central mass.
Fitted on 5000 sequences from training orbits and scored (R2) on 5000 sequences from held-out orbits.
Probe sites: input embedding, and per block the attention output, MLP hidden layer, MLP output and residual
stream, plus the final layer norm. Unless stated otherwise the best site is reported, chosen separately for the
trained and the untrained network; `results.md` also has a fixed-site comparison.

**Controls.** (1) The same network at initialisation. (2) Probes on the raw last two positions, alone and together
with the next position. (3) The authors' protocol: 1000 training sequences, fitted and scored on the same data.

**Numerical note.** Activations of the untrained network are close to collinear (condition number near 1e8).
A float32 least-squares fit on them gave different R2 on different machines, so all our probes cast features to
float64 and standardise them first.

**Compute.** One NVIDIA RTX 5070 Ti (16 GB). About 2.1 minutes per run with 3 runs in parallel, roughly
80 minutes for the full sweep (width-128 runs take about 3.8 minutes); the analyses take about 2 minutes.

## Results

Held-out probe R2, fixed central mass, mean ± standard deviation over 5 seeds:

| Context | Force: trained | Force: untrained | Ellipse: trained | Ellipse: untrained |
|---|---|---|---|---|
| 2 | 0.959 ± 0.032 | 0.852 ± 0.025 | 0.921 ± 0.021 | 0.950 ± 0.008 |
| 5 | 0.884 ± 0.060 | 0.755 ± 0.028 | 0.954 ± 0.013 | 0.955 ± 0.006 |
| 10 | 0.799 ± 0.022 | 0.720 ± 0.020 | 0.963 ± 0.011 | 0.959 ± 0.005 |
| 20 | 0.702 ± 0.051 | 0.634 ± 0.035 | 0.979 ± 0.008 | 0.968 ± 0.008 |
| 50 | 0.675 ± 0.049 | 0.610 ± 0.093 | 0.989 ± 0.007 | 0.989 ± 0.003 |
| 100 | 0.788 ± 0.061 | 0.678 ± 0.019 | 0.998 ± 0.000 | 0.995 ± 0.001 |

![Fixed central mass](figs/gm1.png)
![Width study](figs/width.png)
![Varied central mass](figs/gmvar.png)
![Failure cases](figs/failure.png)
![Example predictions](figs/examples.png)

## Limitations

- One depth (2 layers), widths 16 to 128, one force law, noise level 0.1.
- The force target is heavy-tailed near the sun, so R2 is dominated by a few points; the relative-error analysis in
  `figs/failure.png` is the more informative view.
- Linear probes show what is decodable, not what the network uses. No causal interventions were run.

## Acknowledgments

Model, training loop and data generator are from Liu, Sanborn, Ganguli and Tolias
(https://github.com/KindXiaoming/newton-kepler). The orbit setting follows Vafa, Chang, Rambachan and Mullainathan,
"What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models".
