"""Data-generating processes for the simulation study.

Both designs: stratified Cox model, Lambda_10(t) = t, Lambda_20(t) = t^2, reference Z0 = 0,
so the true quantile difference is Delta(p) = c_p - sqrt(c_p), c_p = -log(1-p).
Censoring: C ~ Uniform(0, cmax_i), cmax_i calibrated per group to the target rate.

Design A (Zhao & Zhao): Z ~ N(0,1) in both groups, beta0 = 0.7.
Design C (covariate imbalance): Z ~ N(0,1) in group 1, N(-1.5,1) in group 2, beta0 = 1.
          The plug-in EL scale factor kappa(p) is about 1.08-1.17 (largest at the median), and the
          risk sets at Q_i(p), p <= 0.75, are as large as in design A, so all quantiles stay inside
          follow-up. (A symmetric +-0.75 shift was rejected: with 40% censoring Q_1(0.75) falls
          beyond follow-up in group 1.)
"""
import numpy as np
from scipy.optimize import brentq

DESIGNS = {
    "A": {"beta": 0.7, "shift": {1: 0.0, 2: 0.0}},
    "C": {"beta": 1.0, "shift": {1: 0.0, 2: -1.5}},
}
_CMAX = {}


def truth(p):
    c = -np.log(1 - p)
    return c, c, np.sqrt(c), c - np.sqrt(c)     # c_p, Q1, Q2, Delta


def _draw(n, grp, design, rng):
    d = DESIGNS[design]
    Z = rng.standard_normal(n) + d["shift"][grp]
    E = rng.exponential(size=n)
    Y = E / np.exp(d["beta"] * Z)               # Lambda_10^{-1}(x) = x
    if grp == 2:
        Y = np.sqrt(Y)                          # Lambda_20^{-1}(x) = sqrt(x)
    return Z, Y


def cmax_for(rate, grp, design):
    """Deterministic calibration (fixed seed, 400k draws) of the censoring upper bound."""
    key = (rate, grp, design)
    if key not in _CMAX:
        r = np.random.default_rng(777)
        Z, Y = _draw(400000, grp, design, r)
        U = r.uniform(size=400000)
        _CMAX[key] = brentq(lambda cm: np.mean(U * cm < Y) - rate, 1e-3, 1e4)
    return _CMAX[key]


def generate(n1, n2, rate, design, rng):
    """Returns [T1, d1, Z1, T2, d2, Z2]."""
    out = []
    for grp, n in ((1, n1), (2, n2)):
        Z, Y = _draw(n, grp, design, rng)
        C = rng.uniform(size=n) * cmax_for(rate, grp, design)
        out += [np.minimum(Y, C), (Y <= C).astype(int), Z]
    return out
