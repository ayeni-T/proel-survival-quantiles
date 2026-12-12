#!/usr/bin/env python3
"""One SLURM array task = one chunk of replications of one scenario.

    python run_sim.py --task-id $SLURM_ARRAY_TASK_ID --out-dir results/raw

Each replication is appended as one JSON line to
    <out-dir>/<scenario>/chunk<k>.jsonl
and flushed immediately, so a task that is killed (time limit, node failure) resumes
from the last completed replication when resubmitted. Replication r of chunk k always
uses the same random stream (SeedSequence([BASE, scenario_id, k, r])), so results are
reproducible and independent of how the work is split or resumed.

Methods (main scenarios)
  PROEL  : profile EL, beta re-estimated, smoothed constraint (proposed)
  PLEL   : same constraint, beta fixed at beta_hat (plug-in), chi2_1 cutoff
  PROELU : profile EL with the indicator (unsmoothed) constraint   [design A only]
  NA     : Bahadur normal approximation with the full beta-adjusted variance
  PLELc  : PLEL with the estimated scale factor, cutoff rho_hat(p) * chi2_1   [added 2026]
Bandwidth-sensitivity scenarios record only the PROEL statistic at the true value
for kappa in {0.5, 0.7, 1.0, 1.5}.
Applied-band scenarios ("bandapp", added 2026) reproduce the real-data band configuration:
grid 0.10(0.025)p_max with p_max = min(largest estimable level, 0.80), chosen from the data.

None of the 2026 additions draws random numbers, so every replication of scenarios 0-47 is
identical to the original runs.
"""
import argparse, json, os, sys, time, traceback
import numpy as np
from scipy.stats import chi2, norm

from proel import Fit, el_ci, na_se, band_critical_values, rho_hat
from dgp import generate, truth
from scenarios import task, CHUNK

BASE_SEED = 20261008
PP = [0.25, 0.5, 0.75]
BAND = [round(x, 2) for x in np.arange(0.2, 0.601, 0.05)]
LEVELS = [0.90, 0.95]
CUT = [float(chi2.ppf(l, 1)) for l in LEVELS]
ZQ = [float(norm.ppf(0.5 + l / 2)) for l in LEVELS]
KAPPAS = [0.5, 0.7, 1.0, 1.5]
APP_PMIN, APP_PMAX, APP_STEP, APP_MINPTS = 0.10, 0.80, 0.025, 5   # applied band (real-data rule)


def fl(x):
    x = float(x)
    return x if np.isfinite(x) else (1e300 if x > 0 else -1e300)   # JSON-safe infinities


KAPPA = 0.7          # bandwidth constant h_i = KAPPA * sd(log event times) * D_i^(-1/3); set by --kappa


def rep_main(args, design):
    Fs = Fit(*args, mode=2, kappa=KAPPA)
    F0 = Fit(*args, mode=0) if design == "A" else None
    el_methods = [("PROEL", Fs, True), ("PLEL", Fs, False)]
    if F0 is not None:
        el_methods.append(("PROELU", F0, True))
    rec = {"bhat": Fs.bhat.tolist(), "tmax": [float(Fs.s[0].T[-1]), float(Fs.s[1].T[-1])],
           "h": [float(h) for h in Fs.h], "point": {}, "band": {}}
    for p in PP:
        c, _, _, D = truth(p)
        r = {"est": bool(Fs.estimable(c))}
        if r["est"]:
            se = na_se(Fs, c); dh = Fs.dhat(c)
            r["dhat"] = fl(dh); r["se"] = fl(se)
            for name, F, pb in el_methods:
                if not F.estimable(c):
                    continue
                stat = F.profile(D, c, pb)[0]
                cis = el_ci(F, c, CUT, pb, se)
                r[name] = {"stat": fl(stat), "ci": [[fl(a), fl(b)] for a, b in cis]}
            r["NA"] = {"ci": [[fl(dh - z * se), fl(dh + z * se)] for z in ZQ]}
            rho = rho_hat(Fs, c)                       # C2: calibrated plug-in comparator
            r["PLELc"] = {"rho": fl(rho)}
            if np.isfinite(rho) and rho > 0 and "PLEL" in r:
                cis = el_ci(Fs, c, [rho * ct for ct in CUT], False, se)
                r["PLELc"]["ci"] = [[fl(a), fl(b)] for a, b in cis]
        rec["point"][str(p)] = r
    # simultaneous band on BAND
    cs = [-np.log(1 - p) for p in BAND]
    b = {"est": bool(all(Fs.estimable(c) for c in cs))}
    if b["est"]:
        cv = band_critical_values(Fs, BAND, LEVELS)
        b["cv"] = [fl(v) for v in cv]
        se = [na_se(Fs, c) for c in cs]; dh = [Fs.dhat(c) for c in cs]
        b["dhat"] = [fl(x) for x in dh]; b["se"] = [fl(x) for x in se]
        rhos = np.array([rho_hat(Fs, c) for c in cs])
        b["rho"] = [fl(x) for x in rhos]
        for name, F, pb in el_methods:
            stats = [F.profile(truth(p)[3], c, pb)[0] for p, c in zip(BAND, cs)]
            b[name] = {"maxstat": fl(max(stats))}
            if name == "PLEL" and np.all(np.isfinite(rhos)) and np.all(rhos > 0):
                b["PLELc"] = {"maxstat": fl(max(np.array(stats) / rhos))}   # covers iff <= cv
            if name in ("PROEL", "PLEL"):        # band limits (widths) for the smoothed EL
                b[name]["ci"] = [[[fl(x), fl(y)] for x, y in el_ci(F, c, cv, pb, se[k])]
                                 for k, c in enumerate(cs)]
    rec["band"] = b
    return rec


def rep_bandapp(args, design):
    """C1: simultaneous band exactly as applied to the data (data-driven range, step 0.025)."""
    F = Fit(*args, mode=2, kappa=KAPPA)
    rec = {"tmax": [float(F.s[0].T[-1]), float(F.s[1].T[-1])]}
    pmax = min(1 - np.exp(-min(F.maxLam(0), F.maxLam(1))), APP_PMAX)
    grid = np.round(np.arange(APP_PMIN, np.floor(pmax * 40) / 40 + 1e-9, APP_STEP), 4)
    rec["est"] = bool(len(grid) >= APP_MINPTS)
    if not rec["est"]:
        return rec
    rec["range"] = [float(grid[0]), float(grid[-1])]
    cs = -np.log(1 - grid)
    cv = band_critical_values(F, list(grid), LEVELS)
    fine = np.round(np.arange(grid[0], grid[-1] + 1e-9, APP_STEP / 2), 5)
    rec["cv"] = [fl(v) for v in cv]
    rec["cv_fine"] = [fl(v) for v in band_critical_values(F, list(fine), LEVELS)]   # discretization check
    st = np.array([F.profile(truth(p)[3], c, True)[0] for p, c in zip(grid, cs)])
    rec["PROEL"] = {"maxstat": fl(st.max()), "argmax": float(grid[int(np.argmax(st))])}
    se = np.array([na_se(F, c) for c in cs]); dh = np.array([F.dhat(c) for c in cs])
    Dt = np.array([truth(p)[3] for p in grid])
    with np.errstate(invalid="ignore", divide="ignore"):
        rec["NA"] = {"maxstat": fl(np.max(((dh - Dt) / se) ** 2))}
    return rec


def rep_bw(args):
    rec = {"stat": {}}
    for kap in KAPPAS:
        F = Fit(*args, mode=2, kappa=kap)
        for p in PP:
            c, _, _, D = truth(p)
            if F.estimable(c):
                rec["stat"][f"{kap}_{p}"] = fl(F.profile(D, c, True)[0])
    return rec


def run_one(scen, args):
    if scen["kind"] == "bw":
        return rep_bw(args)
    if scen["kind"] == "bandapp":
        return rep_bandapp(args, scen["design"])
    return rep_main(args, scen["design"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--out-dir", default="results/raw")
    ap.add_argument("--max-reps", type=int, default=None, help="for quick tests")
    ap.add_argument("--kappa", type=float, default=0.7,
                    help="bandwidth constant for the smoothed constraint (main analysis 0.7; sensitivity 1.0)")
    a = ap.parse_args()
    global KAPPA
    KAPPA = a.kappa

    scen, chunk = task(a.task_id)
    if scen["kind"] == "bw" and a.kappa != 1.0:
        print(f"task {a.task_id}: bandwidth-sensitivity scenario is kappa-independent; skipped", flush=True)
        return
    if scen["kind"] == "bandapp" and a.kappa != 0.7:
        print(f"task {a.task_id}: applied-band scenario is run for the main kappa = 0.7 only; skipped", flush=True)
        return
    d = os.path.join(a.out_dir, scen["name"]); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"chunk{chunk:02d}.jsonl")
    done = set()
    if os.path.exists(path):                       # resume
        keep = []
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue                       # a partially written last line is dropped
                if "error" in r or r["rep"] in done:
                    continue                       # errored replications are recomputed
                done.add(r["rep"]); keep.append(line if line.endswith("\n") else line + "\n")
        with open(path + ".tmp", "w") as f:        # rewrite without errors/partials, atomically
            f.writelines(keep)
        os.replace(path + ".tmp", path)
    nrep = CHUNK if a.max_reps is None else min(CHUNK, a.max_reps)
    print(f"task {a.task_id}: {scen['name']} chunk {chunk}, {len(done)}/{nrep} done", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for r in range(nrep):
            if r in done:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, scen["id"], chunk, r]))
            args = generate(scen["n1"], scen["n2"], scen["cens"], scen["design"], rng)
            try:
                rec = run_one(scen, args)
            except Exception as e:
                rec = {"error": repr(e), "trace": traceback.format_exc()[-800:]}
            rec["rep"] = r
            f.write(json.dumps(rec, separators=(",", ":")) + "\n"); f.flush()
            if (r + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  rep {r + 1}/{nrep}  elapsed {el / 60:.1f} min", flush=True)
    print(f"task {a.task_id} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
