
## Fixed central mass (5 seeds)

| Context | Force: trained | Force: untrained | Ellipse shape (a, b): trained | Ellipse shape (a, b): untrained | Test MSE |
|---|---|---|---|---|---|
| 2 | 0.959 ± 0.032 | 0.852 ± 0.025 | 0.921 ± 0.021 | 0.950 ± 0.008 | 0.00357 |
| 5 | 0.884 ± 0.060 | 0.755 ± 0.028 | 0.954 ± 0.013 | 0.955 ± 0.006 | 0.00179 |
| 10 | 0.799 ± 0.022 | 0.720 ± 0.020 | 0.963 ± 0.011 | 0.959 ± 0.005 | 0.00045 |
| 20 | 0.702 ± 0.051 | 0.634 ± 0.035 | 0.979 ± 0.008 | 0.968 ± 0.008 | 0.00028 |
| 50 | 0.675 ± 0.049 | 0.610 ± 0.093 | 0.989 ± 0.007 | 0.989 ± 0.003 | 0.00031 |
| 100 | 0.788 ± 0.061 | 0.678 ± 0.019 | 0.998 ± 0.000 | 0.995 ± 0.001 | 0.00036 |

Fixed probe site, held-out R2 (trained / untrained):

| Context | Force at mlp_hidden1 | Ellipse shape (a, b) at mlp_hidden1 | Force at ln_f | Ellipse shape (a, b) at ln_f |
|---|---|---|---|---|
| 2 | 0.922 / 0.851 | 0.913 / 0.950 | 0.849 / 0.709 | 0.571 / 0.599 |
| 5 | 0.840 / 0.754 | 0.947 / 0.955 | 0.691 / 0.601 | 0.752 / 0.692 |
| 10 | 0.796 / 0.719 | 0.962 / 0.959 | 0.608 / 0.515 | 0.763 / 0.714 |
| 20 | 0.686 / 0.622 | 0.976 / 0.968 | 0.545 / 0.499 | 0.798 / 0.799 |
| 50 | 0.669 / 0.609 | 0.988 / 0.989 | 0.510 / 0.483 | 0.779 / 0.860 |
| 100 | 0.778 / 0.678 | 0.997 / 0.995 | 0.610 / 0.555 | 0.936 / 0.875 |

## Central mass varies per orbit (5 seeds)

| Context | Force: trained | Force: untrained | Ellipse shape (a, b): trained | Ellipse shape (a, b): untrained | Central mass: trained | Central mass: untrained | Test MSE |
|---|---|---|---|---|---|---|---|
| 2 | 0.889 ± 0.043 | 0.753 ± 0.053 | 0.699 ± 0.006 | 0.713 ± 0.007 | 0.470 ± 0.028 | 0.529 ± 0.014 | 0.00506 |
| 3 | 0.855 ± 0.045 | 0.731 ± 0.052 | 0.757 ± 0.008 | 0.859 ± 0.012 | 0.615 ± 0.033 | 0.834 ± 0.032 | 0.00425 |
| 5 | 0.770 ± 0.107 | 0.688 ± 0.089 | 0.838 ± 0.009 | 0.855 ± 0.011 | 0.755 ± 0.028 | 0.791 ± 0.038 | 0.00239 |
| 10 | 0.721 ± 0.074 | 0.619 ± 0.034 | 0.900 ± 0.006 | 0.885 ± 0.006 | 0.833 ± 0.055 | 0.756 ± 0.016 | 0.00115 |
| 20 | 0.621 ± 0.061 | 0.558 ± 0.036 | 0.930 ± 0.007 | 0.939 ± 0.006 | 0.757 ± 0.102 | 0.607 ± 0.033 | 0.00067 |
| 50 | 0.611 ± 0.029 | 0.556 ± 0.061 | 0.977 ± 0.011 | 0.983 ± 0.004 | 0.752 ± 0.109 | 0.263 ± 0.029 | 0.00071 |
| 100 | 0.606 ± 0.031 | 0.483 ± 0.009 | 0.987 ± 0.005 | 0.992 ± 0.001 | 0.878 ± 0.013 | 0.313 ± 0.033 | 0.00079 |

Fixed probe site, held-out R2 (trained / untrained):

| Context | Force at mlp_hidden1 | Ellipse shape (a, b) at mlp_hidden1 | Force at ln_f | Ellipse shape (a, b) at ln_f |
|---|---|---|---|---|
| 2 | 0.743 / 0.710 | 0.687 / 0.713 | 0.739 / 0.625 | 0.561 / 0.583 |
| 3 | 0.757 / 0.714 | 0.750 / 0.859 | 0.690 / 0.606 | 0.586 / 0.629 |
| 5 | 0.707 / 0.681 | 0.826 / 0.855 | 0.638 / 0.551 | 0.651 / 0.682 |
| 10 | 0.716 / 0.608 | 0.900 / 0.883 | 0.554 / 0.452 | 0.711 / 0.718 |
| 20 | 0.606 / 0.547 | 0.930 / 0.939 | 0.463 / 0.427 | 0.803 / 0.802 |
| 50 | 0.602 / 0.556 | 0.977 / 0.983 | 0.476 / 0.444 | 0.855 / 0.850 |
| 100 | 0.596 / 0.479 | 0.987 / 0.992 | 0.419 / 0.394 | 0.891 / 0.866 |

## Width study (held-out R2, trained / untrained)

| Model width | Force, context 2 | Ellipse shape (a, b), context 2 | Force, context 100 | Ellipse shape (a, b), context 100 |
|---|---|---|---|---|
| 16 | 0.968 ± 0.017 / 0.796 ± 0.027 | 0.867 ± 0.024 / 0.869 ± 0.016 | 0.644 ± 0.024 / 0.667 ± 0.051 | 0.995 ± 0.005 / 0.972 ± 0.008 |
| 32 | 0.959 ± 0.032 / 0.852 ± 0.025 | 0.921 ± 0.021 / 0.950 ± 0.008 | 0.788 ± 0.061 / 0.678 ± 0.019 | 0.998 ± 0.000 / 0.995 ± 0.001 |
| 64 | 0.963 ± 0.009 / 0.876 ± 0.042 | 0.941 ± 0.032 / 0.982 ± 0.003 | 0.805 ± 0.035 / 0.707 ± 0.031 | 1.000 ± 0.000 / 0.999 ± 0.000 |
| 128 | 0.968 ± 0.026 / 0.889 ± 0.048 | 0.941 ± 0.027 / 0.990 ± 0.001 | 0.880 ± 0.040 / 0.726 ± 0.046 | 1.000 ± 0.000 / 1.000 ± 0.000 |

## Depth study (held-out R2, trained / untrained)

| Number of layers | Force, context 2 | Ellipse shape (a, b), context 2 | Force, context 100 | Ellipse shape (a, b), context 100 |
|---|---|---|---|---|
| 1 | 0.923 ± 0.036 / 0.789 ± 0.033 | 0.922 ± 0.026 / 0.904 ± 0.007 | 0.697 ± 0.030 / 0.617 ± 0.036 | 0.994 ± 0.001 / 0.987 ± 0.002 |
| 2 | 0.959 ± 0.032 / 0.852 ± 0.025 | 0.921 ± 0.021 / 0.950 ± 0.008 | 0.788 ± 0.061 / 0.678 ± 0.019 | 0.998 ± 0.000 / 0.995 ± 0.001 |
| 4 | 0.949 ± 0.036 / 0.857 ± 0.042 | 0.898 ± 0.035 / 0.955 ± 0.008 | 0.698 ± 0.048 / 0.729 ± 0.047 | 0.998 ± 0.000 / 0.994 ± 0.001 |

## Force-law study (held-out R2, trained / untrained)

| Context length | 1/r^2.0: force | 1/r^2.0: energy and angular momentum | 1/r^1.5: force | 1/r^1.5: energy and angular momentum |
|---|---|---|---|---|
| 2 | 0.959 ± 0.034 / 0.852 ± 0.025 | 0.969 ± 0.012 / 0.986 ± 0.003 | 0.989 ± 0.006 / 0.953 ± 0.006 | 0.999 ± 0.000 / 0.999 ± 0.000 |
| 10 | 0.799 ± 0.022 / 0.720 ± 0.020 | 0.987 ± 0.006 / 0.982 ± 0.002 | 0.964 ± 0.009 / 0.886 ± 0.009 | 0.997 ± 0.002 / 0.998 ± 0.000 |
| 100 | 0.789 ± 0.061 / 0.678 ± 0.019 | 0.999 ± 0.000 / 0.991 ± 0.002 | 0.918 ± 0.025 / 0.753 ± 0.019 | 1.000 ± 0.000 / 0.986 ± 0.002 |

## Probe score during training (held-out R2, fixed mass)

| Context | Step | Force | Ellipse |
|---|---|---|---|
| 2 | 0 | 0.862 | 0.949 |
| 2 | 1000 | 0.986 | 0.939 |
| 2 | 2000 | 0.989 | 0.931 |
| 2 | 5000 | 0.980 | 0.892 |
| 2 | 10000 | 0.967 | 0.883 |
| 2 | 20000 | 0.961 | 0.920 |
| 100 | 0 | 0.676 | 0.996 |
| 100 | 1000 | 0.814 | 0.983 |
| 100 | 2000 | 0.796 | 0.983 |
| 100 | 5000 | 0.777 | 0.998 |
| 100 | 10000 | 0.773 | 0.998 |
| 100 | 20000 | 0.767 | 0.999 |

## Authors' protocol (in-sample, float32, all positions)

| Context | Force: trained | Force: untrained | Ellipse: trained | Ellipse: untrained |
|---|---|---|---|---|
| 2 | 0.748 ± 0.059 | 0.536 ± 0.054 | 0.651 ± 0.016 | 0.558 ± 0.013 |
| 5 | 0.524 ± 0.072 | 0.504 ± 0.052 | 0.654 ± 0.027 | 0.567 ± 0.016 |
| 10 | 0.345 ± 0.014 | 0.402 ± 0.027 | 0.627 ± 0.024 | 0.588 ± 0.023 |
| 20 | 0.248 ± 0.031 | 0.295 ± 0.017 | 0.595 ± 0.043 | 0.586 ± 0.016 |
| 50 | 0.155 ± 0.007 | 0.161 ± 0.021 | 0.533 ± 0.055 | 0.633 ± 0.022 |
| 100 | 0.470 ± 0.040 | 0.130 ± 0.005 | 0.822 ± 0.030 | 0.530 ± 0.087 |

## Authors' protocol (in-sample, float32, last position)

| Context | Force: trained | Force: untrained | Ellipse: trained | Ellipse: untrained |
|---|---|---|---|---|
| 2 | 0.983 ± 0.008 | 0.797 ± 0.090 | 0.860 ± 0.031 | 0.767 ± 0.039 |
| 5 | 0.970 ± 0.013 | 0.771 ± 0.055 | 0.933 ± 0.010 | 0.798 ± 0.010 |
| 10 | 0.898 ± 0.050 | 0.700 ± 0.050 | 0.942 ± 0.021 | 0.836 ± 0.018 |
| 20 | 0.876 ± 0.046 | 0.626 ± 0.080 | 0.974 ± 0.012 | 0.920 ± 0.005 |
| 50 | 0.849 ± 0.038 | 0.658 ± 0.105 | 0.987 ± 0.005 | 0.976 ± 0.003 |
| 100 | 0.919 ± 0.051 | 0.659 ± 0.083 | 0.997 ± 0.001 | 0.975 ± 0.003 |

## Semi-major-axis probe: relative error by eccentricity (held-out)

| Context | Model | e 0-0.2 | e 0.2-0.4 | e 0.4-0.6 | e 0.6-0.8 |
|---|---|---|---|---|---|
| 2 | trained | 0.19 | 0.24 | 0.32 | 0.59 |
| 2 | untrained | 0.16 | 0.20 | 0.26 | 0.37 |
| 5 | trained | 0.13 | 0.18 | 0.23 | 0.39 |
| 5 | untrained | 0.14 | 0.17 | 0.24 | 0.35 |
| 10 | trained | 0.13 | 0.17 | 0.21 | 0.30 |
| 10 | untrained | 0.15 | 0.18 | 0.24 | 0.31 |
| 20 | trained | 0.10 | 0.12 | 0.15 | 0.22 |
| 20 | untrained | 0.12 | 0.14 | 0.18 | 0.24 |
| 50 | trained | 0.07 | 0.08 | 0.10 | 0.14 |
| 50 | untrained | 0.06 | 0.07 | 0.08 | 0.13 |
| 100 | trained | 0.04 | 0.03 | 0.04 | 0.06 |
| 100 | untrained | 0.08 | 0.06 | 0.06 | 0.10 |


## Causal test (fixed mass, 5 seeds, `intervene.py`)

### Causal test: Steering the force reading at resid0 (positions held fixed)

Gain: how far the prediction moves along dF, in units of dF * dt^2 (1 = as physics says), mean over eps in [-0.5, -0.25, -0.1, 0.1, 0.25, 0.5], distances 0.3 to 2.0. Move ratio: mean shift of the prediction for the force edit over a random edit of the same size. Natural gain: share of F * dt^2 in the unedited prediction.

| Context | Network | Gain: radial | Gain: tangential | Gain: random | Move ratio: radial | Move ratio: tangential | Natural gain | Force probe R2 |
|---|---|---|---|---|---|---|---|---|
| 2 | trained | 0.68 ± 0.16 | 0.37 ± 0.18 | -0.00 ± 0.01 | 1.69 ± 0.19 | 1.16 ± 0.29 | 0.88 ± 0.02 | 0.86 ± 0.08 |
| 2 | untrained | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.00 ± 0.00 | 1.01 ± 0.16 | 1.01 ± 0.17 | n/a | 0.68 ± 0.03 |
| 10 | trained | -0.07 ± 0.62 | 0.03 ± 0.10 | 0.01 ± 0.01 | 1.58 ± 0.60 | 1.31 ± 0.52 | 0.94 ± 0.02 | 0.52 ± 0.05 |
| 10 | untrained | -0.01 ± 0.04 | -0.01 ± 0.04 | 0.00 ± 0.00 | 0.83 ± 0.31 | 0.82 ± 0.29 | n/a | 0.49 ± 0.02 |
| 100 | trained | 2.56 ± 0.94 | 2.21 ± 1.29 | 0.02 ± 0.03 | 1.65 ± 0.56 | 0.98 ± 0.29 | 0.96 ± 0.04 | 0.54 ± 0.05 |
| 100 | untrained | -0.07 ± 0.15 | -0.07 ± 0.15 | 0.00 ± 0.00 | 1.40 ± 0.41 | 1.43 ± 0.42 | n/a | 0.50 ± 0.02 |

### Causal test: Removing a reading at resid0 (test MSE after / before)

Force and ellipse: the reading set to its mean, positions held. Random: an edit of the same size per sequence, positions held (median over random directions). Position: the position reading set to its mean.

| Context | Network | Force | Random, same size | Force / random | Ellipse | Position |
|---|---|---|---|---|---|---|
| 2 | trained | 1.72 ± 0.20 | 1.21 ± 0.08 | 1.42 ± 0.15 | 1.14 ± 0.04 | 112.1 ± 22.5 |
| 2 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.0 ± 0.1 |
| 10 | trained | 20.02 ± 8.72 | 10.68 ± 5.62 | 2.54 ± 1.44 | 5.70 ± 2.92 | 2514.1 ± 1799.9 |
| 10 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.1 ± 0.1 |
| 100 | trained | 116.20 ± 24.94 | 98.36 ± 49.85 | 1.81 ± 1.38 | 26.00 ± 29.73 | 5257.9 ± 251.0 |
| 100 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.0 ± 0.1 |

### Causal test: Steering the force reading at mlp_hidden0 (positions held fixed)

Gain: how far the prediction moves along dF, in units of dF * dt^2 (1 = as physics says), mean over eps in [-0.5, -0.25, -0.1, 0.1, 0.25, 0.5], distances 0.3 to 2.0. Move ratio: mean shift of the prediction for the force edit over a random edit of the same size. Natural gain: share of F * dt^2 in the unedited prediction.

| Context | Network | Gain: radial | Gain: tangential | Gain: random | Move ratio: radial | Move ratio: tangential | Natural gain | Force probe R2 |
|---|---|---|---|---|---|---|---|---|
| 2 | trained | 0.33 ± 0.30 | 0.10 ± 0.10 | 0.00 ± 0.01 | 0.89 ± 0.13 | 0.71 ± 0.17 | 0.88 ± 0.02 | 0.95 ± 0.06 |
| 2 | untrained | -0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.00 | 0.93 ± 0.31 | 0.92 ± 0.32 | n/a | 0.76 ± 0.03 |
| 10 | trained | 0.00 ± 0.11 | 0.02 ± 0.05 | -0.00 ± 0.00 | 1.10 ± 0.14 | 0.86 ± 0.17 | 0.94 ± 0.02 | 0.75 ± 0.02 |
| 10 | untrained | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | 0.93 ± 0.21 | 0.90 ± 0.20 | n/a | 0.65 ± 0.02 |
| 100 | trained | 0.04 ± 0.04 | 0.04 ± 0.09 | -0.00 ± 0.00 | 0.93 ± 0.25 | 0.79 ± 0.18 | 0.96 ± 0.04 | 0.75 ± 0.05 |
| 100 | untrained | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.01 ± 0.24 | 0.97 ± 0.25 | n/a | 0.62 ± 0.01 |

### Causal test: Removing a reading at mlp_hidden0 (test MSE after / before)

Force and ellipse: the reading set to its mean, positions held. Random: an edit of the same size per sequence, positions held (median over random directions). Position: the position reading set to its mean.

| Context | Network | Force | Random, same size | Force / random | Ellipse | Position |
|---|---|---|---|---|---|---|
| 2 | trained | 1.35 ± 0.45 | 1.23 ± 0.27 | 1.08 ± 0.10 | 1.02 ± 0.04 | 29.2 ± 24.1 |
| 2 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.0 ± 0.0 |
| 10 | trained | 1.38 ± 0.28 | 1.31 ± 0.21 | 1.06 ± 0.14 | 1.49 ± 0.59 | 236.9 ± 146.2 |
| 10 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.0 ± 0.0 |
| 100 | trained | 1.47 ± 0.30 | 1.44 ± 0.20 | 1.02 ± 0.19 | 10.40 ± 10.81 | 597.1 ± 243.3 |
| 100 | untrained | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.0 ± 0.0 |

Worked example (context 2, seed 1, resid0, eps 0.25, r = 1.00): F = [ 0.987 -0.163], dF = [ 0.247 -0.041], prediction moved [ 0.0036 -0.004 ], physics says [ 0.0099 -0.0016]
true next position: gain 0.98 (a check on the physics formula at dt = 0.2)

## Probe stability (fixed mass, 5 seeds, `stability.py`)

### Probe penalty (best-site held-out R2, trained / untrained, mean over 5 seeds)

| Target | Context | No penalty | Ridge 0.0001 | Ridge 0.01 | Ridge 1 |
|---|---|---|---|---|---|
| force | 2 | 0.959 / 0.852 | 0.958 / 0.781 | 0.933 / 0.710 | 0.883 / 0.626 |
| force | 5 | 0.884 / 0.755 | 0.869 / 0.711 | 0.836 / 0.634 | 0.769 / 0.511 |
| force | 10 | 0.799 / 0.720 | 0.797 / 0.668 | 0.779 / 0.588 | 0.701 / 0.476 |
| force | 20 | 0.702 / 0.634 | 0.704 / 0.620 | 0.693 / 0.572 | 0.643 / 0.474 |
| force | 50 | 0.675 / 0.610 | 0.677 / 0.608 | 0.673 / 0.563 | 0.613 / 0.471 |
| force | 100 | 0.788 / 0.678 | 0.792 / 0.679 | 0.786 / 0.623 | 0.767 / 0.528 |
| ellipse | 2 | 0.921 / 0.950 | 0.924 / 0.856 | 0.858 / 0.718 | 0.659 / 0.538 |
| ellipse | 5 | 0.954 / 0.955 | 0.949 / 0.905 | 0.941 / 0.803 | 0.886 / 0.643 |
| ellipse | 10 | 0.963 / 0.959 | 0.962 / 0.935 | 0.951 / 0.867 | 0.894 / 0.750 |
| ellipse | 20 | 0.979 / 0.968 | 0.977 / 0.958 | 0.973 / 0.924 | 0.949 / 0.847 |
| ellipse | 50 | 0.989 / 0.989 | 0.988 / 0.987 | 0.988 / 0.976 | 0.975 / 0.938 |
| ellipse | 100 | 0.998 / 0.995 | 0.997 / 0.991 | 0.997 / 0.977 | 0.991 / 0.939 |

### Raw-input baseline: linear probe on every input position in the window, no network (held-out R2, mean over 5 seeds)

| Target | Context | No penalty | Ridge 0.0001 | Ridge 0.01 | Ridge 1 |
|---|---|---|---|---|---|
| force | 2 | 0.441 | 0.441 | 0.441 | 0.441 |
| force | 5 | 0.648 | 0.648 | 0.646 | 0.516 |
| force | 10 | 0.640 | 0.640 | 0.640 | 0.530 |
| force | 20 | 0.609 | 0.609 | 0.631 | 0.547 |
| force | 50 | 0.566 | 0.567 | 0.604 | 0.561 |
| force | 100 | 0.682 | 0.696 | 0.760 | 0.682 |
| ellipse | 2 | -0.002 | -0.002 | -0.002 | -0.002 |
| ellipse | 5 | -0.005 | -0.005 | -0.005 | -0.004 |
| ellipse | 10 | -0.004 | -0.004 | -0.004 | -0.002 |
| ellipse | 20 | -0.022 | -0.022 | -0.018 | -0.006 |
| ellipse | 50 | -0.049 | -0.049 | -0.037 | -0.010 |
| ellipse | 100 | -0.114 | -0.106 | -0.062 | -0.023 |

### Machine dependence (cuda vs cpu): largest change of a held-out R2

| Probe | Any site, any target | Scores changed by more than 0.01 | Best site, force | Best site, ellipse |
|---|---|---|---|---|
| ols | 0.309 (b2_s3, trained, mlp_hidden0, e) | 13 of 4800 | 0.007 | 0.000 |
| ridge0.0001 | 0.000 (b2_s4, trained, mlp_hidden0, LRL_x) | 0 of 4800 | 0.000 | 0.000 |
| ridge0.01 | 0.000 (b2_s4, trained, mlp_hidden0, LRL_x) | 0 of 4800 | 0.000 | 0.000 |
| ridge1 | 0.000 (b2_s4, trained, mlp_hidden0, b) | 0 of 4800 | 0.000 | 0.000 |
