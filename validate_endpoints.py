#!/usr/bin/env python3
"""Check the interval-endpoint search (el_ci) against a dense scan of the profile ratio.

    python validate_endpoints.py --reps 40 --out results_validate/endpoints.json

For each simulated dataset and p in {0.25, 0.5, 0.75}, the 95% PROEL interval from el_ci is compared
with the set {Delta : L^P(Delta) <= chi2_{1,0.95}} located on a dense grid over the identifiable range
[-max T2, max T1] and refined by bisection. Reported per setting:
  - largest endpoint discrepancy (relative to max(1, |interval length|)) for limits found by both;
  - whether the accepted set is a single interval on the scan (no second component);
  - limits that el_ci returns beyond the identifiable range or unbracketed: whether the profile ratio at the
    identifiable limit is below the cutoff (cutoff not attained within follow-up) or not (a failed search).
Seeds: SeedSequence([20261201, setting, rep]); independent of the main study.
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from scipy.stats import chi2
from proel import Fit, el_ci, na_se
from dgp import generate, truth

CUT = float(chi2.ppf(0.95, 1))
SETTINGS = [("A", 20, 0.40), ("A", 30, 0.20), ("A", 100, 0.40), ("C", 20, 0.40), ("C", 30, 0.20), ("C", 100, 0.40)]
PP = [0.25, 0.5, 0.75]


def scan(F, c, lo_id, hi_id, d0, se):
    near = d0 + se * np.linspace(-15, 15, 241)
    grid = np.unique(np.clip(np.concatenate([near, np.linspace(lo_id, hi_id, 121), [lo_id, hi_id, d0]]), lo_id, hi_id))
    L = np.array([F.profile(x, c, True)[0] for x in grid])
    acc = L <= CUT
    k0 = int(np.argmin(np.abs(grid - d0)))
    # connected accepted component containing d0
    a = k0
    while a > 0 and acc[a - 1]:
        a -= 1
    b = k0
    while b < len(grid) - 1 and acc[b + 1]:
        b += 1
    ncomp = int(np.sum(np.diff(np.concatenate([[0], acc.astype(int), [0]])) == 1))

    def refine(x_in, x_out):
        for _ in range(50):
            m = 0.5 * (x_in + x_out)
            if F.profile(m, c, True)[0] <= CUT:
                x_in = m
            else:
                x_out = m
            if abs(x_out - x_in) < 1e-7 * max(1.0, abs(m)):
                break
        return 0.5 * (x_in + x_out)
    lo = refine(grid[a], grid[a - 1]) if a > 0 else None           # None: accepted up to the identifiable limit
    hi = refine(grid[b], grid[b + 1]) if b < len(grid) - 1 else None
    return lo, hi, ncomp, float(L[0]), float(L[-1])


def one(job):
    sid, rep = job
    design, n, cens = SETTINGS[sid]
    rng = np.random.default_rng(np.random.SeedSequence([20261201, sid, rep]))
    F = Fit(*generate(n, n, cens, design, rng), mode=2, kappa=0.7)
    lo_id, hi_id = -float(F.s[1].T[-1]), float(F.s[0].T[-1])
    out = []
    for p in PP:
        c = -np.log(1 - p)
        if not F.estimable(c):
            continue
        d0 = F.dhat(c); se = na_se(F, c)
        (elo, ehi), = el_ci(F, c, [CUT], True, se)
        slo, shi, ncomp, L_lo, L_hi = scan(F, c, lo_id, hi_id, d0, se)
        rec = {"p": p, "ncomp": ncomp, "len": None}
        for side, e, s, Lid, lim in (("lo", elo, slo, L_lo, lo_id), ("hi", ehi, shi, L_hi, hi_id)):
            beyond = (not np.isfinite(e)) or (e < lo_id if side == "lo" else e > hi_id)
            if s is None:                       # scan: cutoff not attained within the identifiable range
                rec[side] = {"type": "not_determined", "el_beyond": bool(beyond), "L_at_limit": Lid}
            elif beyond:                        # scan finds a limit inside the range but el_ci did not
                rec[side] = {"type": "MISMATCH_failed", "scan": s, "el": float(e)}
            else:
                rec[side] = {"type": "both", "diff": float(abs(e - s))}
        if rec["lo"]["type"] == "both" and rec["hi"]["type"] == "both":
            rec["len"] = float(shi - slo)
        out.append(rec)
    return sid, rep, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results_validate/endpoints.json")
    a = ap.parse_args()
    jobs = [(s, r) for s in range(len(SETTINGS)) for r in range(a.reps)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(one, jobs, chunksize=2)
    summ = []
    for sid, (design, n, cens) in enumerate(SETTINGS):
        recs = [x for s, r, o in res if s == sid for x in o]
        both = [(x[sd]["diff"], x["len"]) for x in recs for sd in ("lo", "hi") if x[sd]["type"] == "both"]
        rel = [dd / max(1.0, ll) if ll else dd for dd, ll in both]
        nd = [x[sd] for x in recs for sd in ("lo", "hi") if x[sd]["type"] == "not_determined"]
        summ.append({"design": design, "n": n, "cens": cens, "intervals": len(recs),
                     "limits_found_both": len(both), "max_abs_diff": max([dd for dd, _ in both], default=0.0),
                     "max_rel_diff": max(rel, default=0.0),
                     "not_determined": len(nd), "not_determined_el_agrees": sum(x["el_beyond"] for x in nd),
                     "max_L_at_limit_when_not_determined": max([x["L_at_limit"] for x in nd], default=None),
                     "failed_search": sum(1 for x in recs for sd in ("lo", "hi") if x[sd]["type"].startswith("MISMATCH")),
                     "multi_component": sum(1 for x in recs if x["ncomp"] > 1)})
        print(summ[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summ, "records": res}, open(a.out, "w"), default=float)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
