#!/usr/bin/env python3
"""Quick self-test (~1-2 min): Breslow under ties, null calibration of PROEL, one replication
of each scenario type. Run on a login node after setup_env.sh:
    ~/proel_env/bin/python self_test.py
"""
import time, numpy as np
from proel import Fit
from dgp import generate, truth
from run_sim import rep_main, rep_bw, rep_bandapp

t0 = time.time()
# 1. Breslow jumps under ties match the direct formula
T = np.array([1, 2, 2, 2, 3, 4, 4, 5.]); d = np.array([1, 1, 1, 0, 1, 1, 0, 1]); Z = np.array([.3, -.2, .5, .1, -.4, .2, 0, .6])
F = Fit(T, d, Z, T[::-1].copy(), d[::-1].copy(), Z)
e = np.exp(F.bhat[0] * Z)
assert np.allclose(F.jump[0], [1 / e[T >= t].sum() for t in T[d == 1]]), "Breslow tie handling failed"
print("[1] Breslow with ties: OK")
# 2. null calibration: mean of PROEL statistic at the truth should be near 1
rng = np.random.default_rng(1); c, _, _, D = truth(0.5); s = []
for _ in range(150):
    F = Fit(*generate(50, 50, 0.2, "A", rng)); s.append(F.profile(D, c)[0])
s = np.array(s)
print(f"[2] PROEL null check (n=50/group, p=0.5, 150 reps): mean={s.mean():.2f} (expect ~1, +-0.25), "
      f"P(>3.84)={np.mean(s > 3.841):.3f} (expect ~0.05)")
assert 0.7 < s.mean() < 1.35, "null calibration looks wrong"
# 3. one replication of each scenario type
r = rep_main(generate(30, 30, 0.2, "A", rng), "A"); assert "PROELU" in r["point"]["0.5"]
r = rep_main(generate(30, 30, 0.4, "C", rng), "C"); assert "PROEL" in r["point"]["0.5"]
assert "rho" in r["point"]["0.5"]["PLELc"]
r = rep_bw(generate(30, 30, 0.2, "A", rng)); assert len(r["stat"]) >= 8
r = rep_bandapp(generate(100, 100, 0.2, "A", rng), "A"); assert r["est"] and "PROEL" in r
print("[3] one replication of each scenario type: OK")
print(f"self-test passed in {time.time() - t0:.0f} s")
