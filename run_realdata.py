#!/usr/bin/env python3
"""Real-data analysis: PROEL / PLEL / NA 95% pointwise intervals at p = 0.25, 0.5, 0.75 and the
PROEL 95% simultaneous band over the estimable range of p (grid step 0.025, capped at 0.80).

    python run_realdata.py --out-dir results_realdata                      # main analysis (kappa = 0.7)
    python run_realdata.py --out-dir results_realdata --kappa 1.0         # bandwidth sensitivity
    python run_realdata.py --out-dir results_realdata --eps-rule sym      # symmetric slope quotient

Output: <out-dir>/realdata_k<kappa>_<eps-rule>.json  (and realdata_results.json for the main analysis)
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import chi2
from proel import Fit, el_ci, na_se, band_critical_values, rho_hat

HERE = os.path.dirname(os.path.abspath(__file__))


def load_veteran():
    rows = [l.strip().split(",") for l in open(os.path.join(HERE, "data/veteran.arff"))
            if l.strip() and not l.startswith(("%", "@"))]
    df = pd.DataFrame(rows, columns=["trt", "cell", "time", "status", "karno", "diag", "age", "prior"])
    T = df.time.astype(float).values; d = (df.status == "dead").astype(int).values
    Z = ((df.karno.astype(float) - 60) / 10).values[:, None]          # reference: Karnofsky 60
    return "VA lung (standard - test)", T, d, Z, (df.trt == "standard").values


def load_gbsg2():
    df = pd.read_csv(os.path.join(HERE, "data/gbsg2.csv"))
    X = df[["age", "tsize", "pnodes", "progrec", "estrec"]].astype(float).copy()
    for v in ("pnodes", "progrec", "estrec"):
        X[v] = np.log1p(X[v])
    Z = ((X - X.mean()) / X.std()).values                               # reference: covariate means
    return "GBSG2 (hormone - no hormone)", df.time.values.astype(float), df.cens.values.astype(int), Z, \
        (df.horTh == "yes").values


def load_lung():
    df = pd.read_csv(os.path.join(HERE, "data/lung.csv")).dropna(subset=["age", "ph.ecog"])
    Z = np.column_stack([(df.age - df.age.mean()) / 10, df["ph.ecog"] - 1.0])   # mean age, ECOG 1
    d = (df.status == 2).astype(int).values if df.status.max() == 2 else df.status.values.astype(int)
    return "NCCTG lung (female - male)", df.time.values.astype(float), d, Z, (df.sex == 2).values


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", default="results_realdata")
    ap.add_argument("--kappa", type=float, default=0.7, help="bandwidth constant (main analysis 0.7)")
    ap.add_argument("--eps-rule", choices=("trunc", "sym"), default="trunc",
                    help="slope estimator: trunc = reported rule (upper point capped at 0.999 maxLam); "
                         "sym = symmetric quotient (sensitivity)")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    print(f"kappa = {a.kappa}, eps rule = {a.eps_rule}")
    res = {}
    for loader in (load_veteran, load_gbsg2, load_lung):
        name, T, d, Z, g1 = loader()
        F = Fit(T[g1], d[g1], Z[g1], T[~g1], d[~g1], Z[~g1], mode=2, kappa=a.kappa)
        F.eps_rule = a.eps_rule
        rec = {"n1": int(g1.sum()), "n2": int((~g1).sum()), "events": int(d.sum()), "cens": float(1 - d.mean()),
               "tmax": [float(T[g1].max()), float(T[~g1].max())], "beta": F.bhat.tolist(), "point": {}}
        for p in (0.25, 0.5, 0.75):
            c = -np.log(1 - p)
            if not F.estimable(c):
                rec["point"][str(p)] = None; continue
            se = na_se(F, c); dh = F.dhat(c)
            rec["point"][str(p)] = {"dhat": dh, "PROEL": el_ci(F, c, [chi2.ppf(.95, 1)], True, se)[0],
                                    "PLEL": el_ci(F, c, [chi2.ppf(.95, 1)], False, se)[0],
                                    "NA": (dh - 1.96 * se, dh + 1.96 * se), "rho": rho_hat(F, c)}
        pmax = min(1 - np.exp(-min(F.maxLam(0), F.maxLam(1))), 0.80)
        grid = np.round(np.arange(0.10, np.floor(pmax * 40) / 40 + 1e-9, 0.025), 3)
        cv = band_critical_values(F, list(grid), (0.95,))[0]
        curve = []
        for p in grid:
            c = -np.log(1 - p); se = na_se(F, c)
            pw, bd = el_ci(F, c, [chi2.ppf(.95, 1), cv], True, se)
            curve.append({"p": float(p), "dhat": F.dhat(c), "pw": pw, "band": bd,
                          "na": (F.dhat(c) - 1.96 * se, F.dhat(c) + 1.96 * se)})
        rec["band"] = {"range": [float(grid[0]), float(grid[-1])], "cv95": cv, "curve": curve,
                       "excludes_zero_at": [x["p"] for x in curve if x["band"][0] > 0 or x["band"][1] < 0]}
        res[name] = rec
        print(name, "beta", np.round(F.bhat, 3), "C_0.95", round(cv, 3))
        for p, r in rec["point"].items():
            print(f"  p={p}: " + ("not estimable" if r is None else
                  f"dhat={r['dhat']:.1f} PROEL=({r['PROEL'][0]:.1f},{r['PROEL'][1]:.1f}) "
                  f"PLEL=({r['PLEL'][0]:.1f},{r['PLEL'][1]:.1f}) NA=({r['NA'][0]:.1f},{r['NA'][1]:.1f})"))
        print("  band excludes 0 at p =", rec["band"]["excludes_zero_at"])
        for x in rec["band"]["curve"]:
            print(f"    p={x['p']:.3f} dhat={x['dhat']:9.2f} pw=({x['pw'][0]:9.2f},{x['pw'][1]:9.2f}) "
                  f"band=({x['band'][0]:9.2f},{x['band'][1]:9.2f})")
    tag = f"realdata_k{a.kappa:g}_{a.eps_rule}.json"
    json.dump(res, open(os.path.join(a.out_dir, tag), "w"), indent=1, default=float)
    if a.kappa == 0.7 and a.eps_rule == "trunc":
        json.dump(res, open(os.path.join(a.out_dir, "realdata_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
