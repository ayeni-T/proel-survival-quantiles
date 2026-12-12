#!/usr/bin/env python3
"""Merge raw chunk files into summaries and LaTeX tables.

    python merge_results.py --raw results_k07/raw --out results_k07

Writes results/summary.json, results/summary_point.csv, results/summary_band.csv,
results/summary_bw.csv and results/tables/*.tex. Safe to run while jobs are still going:
incomplete scenarios are summarized with the replications available (the count is reported).
"""
import argparse, csv, glob, json, os
import numpy as np
from scipy.stats import chi2
from scenarios import SCEN, REPS
from dgp import truth

PP = ["0.25", "0.5", "0.75"]
BAND = [round(x, 2) for x in np.arange(0.2, 0.601, 0.05)]
CUT = [chi2.ppf(0.90, 1), chi2.ppf(0.95, 1)]
EL = ["PROEL", "PLEL", "PROELU"]
BIG = 1e299


def trunc(ci, tmax):
    """Intersect with the identifiable range [-max T2, max T1]; flag 'not reached'."""
    lo, hi = ci; t1, t2 = tmax
    nr = hi > t1 or lo < -t2 or abs(hi) > BIG or abs(lo) > BIG
    return min(hi, t1) - max(lo, -t2), nr


def load(raw, name):
    recs = []
    for f in sorted(glob.glob(os.path.join(raw, name, "chunk*.jsonl"))):
        seen = set()
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r["rep"] in seen:
                    continue
                seen.add(r["rep"]); recs.append(r)
    return recs


def summarize_main(recs):
    ok = [r for r in recs if "error" not in r]
    out = {"R": len(recs), "errors": len(recs) - len(ok), "point": {}, "band": {}}
    for p in PP:
        _, _, _, D = truth(float(p))
        est = [r for r in ok if r["point"][p]["est"]]
        o = {"est": len(est) / max(len(ok), 1), "n_est": len(est)}
        for m in EL + ["NA"]:
            xs = [r for r in est if m in r["point"][p]]
            if not xs:
                continue
            if m == "NA":
                cov = [[lo <= D <= hi for lo, hi in r["point"][p]["NA"]["ci"]] for r in xs]
            else:
                cov = [[r["point"][p][m]["stat"] <= ct for ct in CUT] for r in xs]
            L = [[trunc(ci, r["tmax"]) for ci in r["point"][p][m]["ci"]] for r in xs]
            o[m] = {"cov90": float(np.mean([c[0] for c in cov])), "cov95": float(np.mean([c[1] for c in cov])),
                    "len90": float(np.median([l[0][0] for l in L])), "len95": float(np.median([l[1][0] for l in L])),
                    "nr95": float(np.mean([l[1][1] for l in L]))}
            if m != "NA":
                s = np.array([r["point"][p][m]["stat"] for r in xs]); s = s[s < BIG]
                o[m]["meanstat"] = float(s.mean())
        xs = [r for r in est if "PLELc" in r["point"][p] and "PLEL" in r["point"][p]
              and 0 < r["point"][p]["PLELc"]["rho"] < BIG]
        if xs:                                     # C2: PLEL calibrated by rho_hat
            rho = np.array([r["point"][p]["PLELc"]["rho"] for r in xs])
            cov = [[r["point"][p]["PLEL"]["stat"] <= r["point"][p]["PLELc"]["rho"] * ct for ct in CUT] for r in xs]
            o["PLELc"] = {"cov90": float(np.mean([c[0] for c in cov])), "cov95": float(np.mean([c[1] for c in cov])),
                          "rho_mean": float(rho.mean()), "rho_median": float(np.median(rho)), "n": len(xs)}
            L = [[trunc(ci, r["tmax"]) for ci in r["point"][p]["PLELc"]["ci"]] for r in xs if "ci" in r["point"][p]["PLELc"]]
            if L:
                o["PLELc"].update({"len90": float(np.median([l[0][0] for l in L])),
                                   "len95": float(np.median([l[1][0] for l in L])),
                                   "nr95": float(np.mean([l[1][1] for l in L]))})
        out["point"][p] = o
    est = [r for r in ok if r["band"]["est"]]
    b = {"est": len(est) / max(len(ok), 1), "cv90": float(np.mean([r["band"]["cv"][0] for r in est])) if est else np.nan,
         "cv95": float(np.mean([r["band"]["cv"][1] for r in est])) if est else np.nan}
    Dt = np.array([truth(p)[3] for p in BAND])
    for m in EL + ["NA"]:
        xs = [r for r in est if (m == "NA" or m in r["band"])]
        if not xs:
            continue
        if m == "NA":
            cov = [[bool(np.all(np.abs(np.array(r["band"]["dhat"]) - Dt) <= np.sqrt(v) * np.array(r["band"]["se"])))
                    for v in r["band"]["cv"]] for r in xs]
            W = [[float(np.mean([min(2 * np.sqrt(v) * s, r["tmax"][0] + r["tmax"][1]) for s in r["band"]["se"]]))
                  for v in r["band"]["cv"]] for r in xs]
            NR = [[False, False] for _ in xs]
        else:
            cov = [[r["band"][m]["maxstat"] <= v for v in r["band"]["cv"]] for r in xs]
            W, NR = [], []
            for r in xs:
                if "ci" not in r["band"][m]:
                    continue
                t = [[trunc(ci, r["tmax"]) for ci in row] for row in r["band"][m]["ci"]]
                W.append([float(np.mean([row[l][0] for row in t])) for l in (0, 1)])
                NR.append([any(row[l][1] for row in t) for l in (0, 1)])
        b[m] = {"cov90": float(np.mean([c[0] for c in cov])), "cov95": float(np.mean([c[1] for c in cov]))}
        if W:
            b[m].update({"width90": float(np.median([w[0] for w in W])), "width95": float(np.median([w[1] for w in W])),
                         "nr95": float(np.mean([x[1] for x in NR]))})
    xs = [r for r in est if "PLELc" in r["band"]]
    if xs:
        b["PLELc"] = {"cov90": float(np.mean([r["band"]["PLELc"]["maxstat"] <= r["band"]["cv"][0] for r in xs])),
                      "cov95": float(np.mean([r["band"]["PLELc"]["maxstat"] <= r["band"]["cv"][1] for r in xs]))}
    out["band"] = b
    return out


def summarize_bandapp(recs):
    """C1: band at the applied configuration (data-driven range, grid step 0.025)."""
    ok = [r for r in recs if "error" not in r]
    est = [r for r in ok if r.get("est")]
    out = {"R": len(recs), "errors": len(recs) - len(ok), "est": len(est) / max(len(ok), 1), "n_est": len(est)}
    if not est:
        return out
    cv = np.array([r["cv"] for r in est]); cvf = np.array([r["cv_fine"] for r in est])
    up = np.array([r["range"][1] for r in est])
    out.update({"cv90": float(cv[:, 0].mean()), "cv95": float(cv[:, 1].mean()),
                "cv95_fine": float(cvf[:, 1].mean()), "cv95_reldiff": float(np.mean(cvf[:, 1] / cv[:, 1] - 1)),
                "pmax_mean": float(up.mean()), "pmax_min": float(up.min()), "pmax_full": float(np.mean(up >= 0.80 - 1e-9))})
    for m in ("PROEL", "NA"):
        ms = np.array([r[m]["maxstat"] for r in est])
        out[m] = {"cov90": float(np.mean(ms <= cv[:, 0])), "cov95": float(np.mean(ms <= cv[:, 1])),
                  "cov95_fine_cv": float(np.mean(ms <= cvf[:, 1]))}
    return out


def summarize_bw(recs):
    ok = [r for r in recs if "error" not in r]
    out = {"R": len(recs), "errors": len(recs) - len(ok), "stat": {}}
    keys = sorted({k for r in ok for k in r["stat"]})
    for k in keys:
        s = np.array([r["stat"][k] for r in ok if k in r["stat"]]); s = s[s < BIG]
        out["stat"][k] = {"mean": float(s.mean()), "rej95": float(np.mean(s > CUT[1])),
                          "rej90": float(np.mean(s > CUT[0])), "n": int(len(s))}
    return out


# ----------------------------------------------------------------------------- tables
def pct(x):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def write_tables(S, outdir):
    os.makedirs(outdir, exist_ok=True)
    mainA = [s for s in SCEN if s["kind"] == "main" and s["design"] == "A" and s["name"] in S]
    mainC = [s for s in SCEN if s["kind"] == "main" and s["design"] == "C" and s["name"] in S]

    def lab(s):
        return f"{int(round(100 * s['cens']))}\\% & ({s['n1']},{s['n2']})"

    def body(rows, fn):
        out, prev = [], None
        for s in rows:
            if prev is not None and s["cens"] != prev:
                out.append("\\midrule")
            prev = s["cens"]; out.append(lab(s) + " & " + " & ".join(fn(S[s["name"]])) + " \\\\")
        return "\n".join(out)

    rowsA = sorted(mainA, key=lambda s: (s["cens"], s["n1"] != s["n2"], s["n1"]))
    rowsC = sorted(mainC, key=lambda s: (s["cens"], s["n1"]))
    M4 = [("PROEL", "PROEL"), ("PLEL", "PLEL"), ("PROELU", "PROEL-U"), ("NA", "NA")]
    M3 = [("PROEL", "PROEL"), ("PLEL", "PLEL"), ("NA", "NA")]

    for lev in ("95", "90"):
        def f(x, lev=lev):
            c = [pct(g(x, "point", p, m, "cov" + lev)) for p in PP for m, _ in M4]
            return c + [pct(g(x, "point", "0.75", "est"))]
        tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}" "\n"
               r"\caption{Design A: empirical coverage (\%) of " + lev + r"\% pointwise intervals, "
               r"conditional on estimability. Est.: estimability rate (\%) at $p=0.75$.}\label{tab:pointA" + lev + "}\n"
               r"\begin{tabular}{llccccccccccccc}\toprule" "\n"
               r"& & \multicolumn{4}{c}{$p=0.25$} & \multicolumn{4}{c}{$p=0.50$} & \multicolumn{4}{c}{$p=0.75$} & \\" "\n"
               r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}" "\n"
               r"Cens. & $(n_1,n_2)$ & " + " & ".join([l for _, l in M4] * 3) + r" & Est.\\\midrule" "\n"
               + body(rowsA, f) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        open(os.path.join(outdir, f"pointA{lev}.tex"), "w").write(tex)

    def flen(x):
        c = []
        for p in PP:
            for m, _ in M4:
                v = g(x, "point", p, m, "len95"); nr = g(x, "point", p, m, "nr95") or 0
                c.append("--" if v is None else f"{v:.3f}" + (f"$^{{{100 * nr:.0f}}}$" if nr >= 0.005 else ""))
        return c
    tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.0pt}" "\n" r"\begin{threeparttable}" "\n"
           r"\caption{Design A: median length of 95\% pointwise intervals.}\label{tab:lenA95}" "\n"
           r"\begin{tabular}{llcccccccccccc}\toprule" "\n"
           r"& & \multicolumn{4}{c}{$p=0.25$} & \multicolumn{4}{c}{$p=0.50$} & \multicolumn{4}{c}{$p=0.75$}\\" "\n"
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}" "\n"
           r"Cens. & $(n_1,n_2)$ & " + " & ".join([l for _, l in M4] * 3) + r"\\\midrule" "\n"
           + body(rowsA, flen) + "\n" r"\bottomrule\end{tabular}" "\n"
           r"\begin{tablenotes}\footnotesize\item Intervals are intersected with $[-\max_jT_{2j},\max_jT_{1j}]$. "
           r"Superscript: \% of intervals not bounded within follow-up (``not reached'').\end{tablenotes}" "\n"
           r"\end{threeparttable}\end{table}" "\n")
    open(os.path.join(outdir, "lenA95.tex"), "w").write(tex)

    def fnull(x):
        return [("--" if g(x, "point", p, m, "meanstat") is None else f"{g(x, 'point', p, m, 'meanstat'):.2f}")
                for p in PP for m in ("PROEL", "PLEL", "PROELU")]
    tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}" "\n"
           r"\caption{Design A: mean of $L^P_N$ at the true $\Delta_0(p)$ (target 1).}\label{tab:null}" "\n"
           r"\begin{tabular}{llccccccccc}\toprule" "\n"
           r"& & \multicolumn{3}{c}{$p=0.25$} & \multicolumn{3}{c}{$p=0.50$} & \multicolumn{3}{c}{$p=0.75$}\\" "\n"
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}" "\n"
           r"Cens. & $(n_1,n_2)$ & " + " & ".join(["PROEL", "PLEL", "PROEL-U"] * 3) + r"\\\midrule" "\n"
           + body(rowsA, fnull) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    open(os.path.join(outdir, "null.tex"), "w").write(tex)

    def fband(x):
        c = [pct(g(x, "band", "est")), "--" if g(x, "band", "cv95") is None else f"{g(x, 'band', 'cv95'):.2f}"]
        c += [pct(g(x, "band", m, "cov" + l)) for l in ("90", "95") for m, _ in M4]
        for m in ("PROEL", "PLEL", "NA"):
            w = g(x, "band", m, "width95"); nr = g(x, "band", m, "nr95") or 0
            c.append("--" if w is None else f"{w:.3f}" + (f"$^{{{100 * nr:.0f}}}$" if nr >= 0.005 else ""))
        return c
    tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.0pt}" "\n"
           r"\caption{Design A: simultaneous bands on $\mathcal P=[0.2,0.6]$. Est.\ rate (\%), mean $\hat C_{0.95}$, "
           r"simultaneous coverage (\%), median band width at 95\% (averaged over $p$).}\label{tab:bandA}" "\n"
           r"\begin{tabular}{llcccccccccccccc}\toprule" "\n"
           r"& & & & \multicolumn{4}{c}{90\% band} & \multicolumn{4}{c}{95\% band} & \multicolumn{3}{c}{95\% width}\\" "\n"
           r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-15}" "\n"
           r"Cens. & $(n_1,n_2)$ & Est. & $\hat C_{0.95}$ & " + " & ".join([l for _, l in M4] * 2)
           + r" & PROEL & PLEL & NA\\\midrule" "\n" + body(rowsA, fband) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    open(os.path.join(outdir, "bandA.tex"), "w").write(tex)

    def fC(x):
        c = [pct(g(x, "point", p, m, "cov95")) for p in PP for m, _ in M3]
        return c + [pct(g(x, "band", m, "cov95")) for m, _ in M3] + [pct(g(x, "point", "0.75", "est"))]
    tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}" "\n"
           r"\caption{Design C (covariate imbalance): coverage (\%) of 95\% pointwise intervals and of the 95\% "
           r"simultaneous band on $\mathcal P=[0.2,0.6]$, conditional on estimability. Est.: estimability "
           r"rate (\%) at $p=0.75$.}\label{tab:designC}" "\n"
           r"\begin{tabular}{llccccccccccccc}\toprule" "\n"
           r"& & \multicolumn{3}{c}{$p=0.25$} & \multicolumn{3}{c}{$p=0.50$} & \multicolumn{3}{c}{$p=0.75$} & \multicolumn{3}{c}{Band} & \\" "\n"
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}" "\n"
           r"Cens. & $(n_1,n_2)$ & " + " & ".join([l for _, l in M3] * 4) + r" & Est.\\\midrule" "\n"
           + body(rowsC, fC) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    open(os.path.join(outdir, "designC.tex"), "w").write(tex)

    # ---- C2: calibrated plug-in comparator (PLEL with cutoff rho_hat * chi2_1)
    def fcal(x):
        c = []
        for p in PP:
            c += [pct(g(x, "point", p, "PROEL", "cov95")), pct(g(x, "point", p, "PLEL", "cov95")),
                  pct(g(x, "point", p, "PLELc", "cov95")),
                  "--" if g(x, "point", p, "PLELc", "rho_mean") is None else f"{g(x, 'point', p, 'PLELc', 'rho_mean'):.3f}"]
        return c + [pct(g(x, "band", "PLEL", "cov95")), pct(g(x, "band", "PLELc", "cov95"))]
    for dsg, rows in (("A", rowsA), ("C", rowsC)):
        if not rows:
            continue
        tex = (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.0pt}" "\n"
               r"\caption{Design " + ("A" if dsg == "A" else "B") + r": 95\% coverage (\%) of PROEL, PLEL and the "
               r"calibrated plug-in comparator PLEL$_c$ (cutoff $\hat\varrho(p)\chi^2_{1,0.95}$), and mean "
               r"$\hat\varrho(p)$; last two columns: 95\% band on $\mathcal P=[0.2,0.6]$.}\label{tab:plelc" + dsg + "}\n"
               r"\begin{tabular}{llcccccccccccccc}\toprule" "\n"
               r"& & \multicolumn{4}{c}{$p=0.25$} & \multicolumn{4}{c}{$p=0.50$} & \multicolumn{4}{c}{$p=0.75$} & \multicolumn{2}{c}{Band}\\" "\n"
               r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}\cmidrule(lr){15-16}" "\n"
               r"Cens. & $(n_1,n_2)$ & " + " & ".join(["PROEL", "PLEL", "PLEL$_c$", r"$\hat\varrho$"] * 3)
               + r" & PLEL & PLEL$_c$\\\midrule" "\n" + body(rows, fcal) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        open(os.path.join(outdir, f"plelc{dsg}.tex"), "w").write(tex)

    # ---- share of 95% PROEL intervals not bounded within follow-up (both designs)
    def fnr(x):
        return [pct(g(x, "point", p, "PROEL", "nr95")) for p in PP] + [pct(g(x, "point", "0.75", "est"))]
    rows = [("A", s) for s in rowsA] + [("B", s) for s in rowsC]
    if rows:
        out, prev = [], None
        for dl, s in rows:
            if prev is not None and dl != prev:
                out.append("\\midrule")
            prev = dl
            out.append(f"{dl} & " + lab(s) + " & " + " & ".join(fnr(S[s["name"]])) + " \\\\")
        tex = (r"\begin{table}[H]\centering\scriptsize" "\n"
               r"\caption{Share (\%) of estimable replications whose 95\% PROEL interval is not bounded within "
               r"follow-up (an endpoint beyond $[-\max_jT_{2j},\max_jT_{1j}]$ or not determined), and "
               r"estimability rate (\%) at $p=0.75$.}\label{tab:notbounded}" "\n"
               r"\begin{tabular}{lllcccc}\toprule" "\n"
               r"Design & Cens. & $(n_1,n_2)$ & $p=0.25$ & $p=0.50$ & $p=0.75$ & Est.\\\midrule" "\n"
               + "\n".join(out) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        open(os.path.join(outdir, "notbounded.tex"), "w").write(tex)

    # ---- C1: band at the applied configuration
    app = sorted([s for s in SCEN if s["kind"] == "bandapp" and s["name"] in S],
                 key=lambda s: (s["design"], s["cens"], s["n1"]))
    if app:
        out, prev = [], None
        for s in app:
            x = S[s["name"]]
            if prev is not None and s["design"] != prev:
                out.append("\\midrule")
            prev = s["design"]
            cells = [pct(x.get("est")), f"{x['pmax_mean']:.3f}" if "pmax_mean" in x else "--",
                     f"{x['cv95']:.2f}" if "cv95" in x else "--",
                     pct(g(x, "PROEL", "cov90")), pct(g(x, "PROEL", "cov95")), pct(g(x, "NA", "cov95")),
                     "--" if "cv95_reldiff" not in x else f"{100 * x['cv95_reldiff']:+.1f}"]
            out.append(("A" if s["design"] == "A" else "B") + " & " + lab(s) + " & " + " & ".join(cells) + " \\\\")
        tex = (r"\begin{table}[H]\centering\scriptsize" "\n"
               r"\caption{Simultaneous bands at the configuration used for the data: grid $0.10(0.025)\hat p_{\max}$, "
               r"$\hat p_{\max}=\min\{0.80$, largest estimable level$\}$ chosen from each sample. Est.\ rate (\%), "
               r"mean $\hat p_{\max}$, mean $\hat C_{0.95}$, simultaneous coverage (\%), and relative change (\%) in "
               r"$\hat C_{0.95}$ when the grid step is halved.}\label{tab:bandapp}" "\n"
               r"\begin{tabular}{lllccccccc}\toprule" "\n"
               r"Design & Cens. & $(n_1,n_2)$ & Est. & $\hat p_{\max}$ & $\hat C_{0.95}$ & PROEL 90 & PROEL 95 & NA 95 & "
               r"$\Delta\hat C$\\\midrule" "\n" + "\n".join(out) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        open(os.path.join(outdir, "bandapp.tex"), "w").write(tex)

    bw = [s for s in SCEN if s["kind"] == "bw" and s["name"] in S]
    rows = []
    for s in bw:
        st = S[s["name"]]["stat"]
        kaps = sorted({float(k.split("_")[0]) for k in st})
        for i, k in enumerate(kaps):
            cells = []
            for p in PP:
                e = st.get(f"{k}_{float(p)}")
                cells.append("--" if e is None else f"{e['mean']:.2f} / {100 * e['rej95']:.1f} / {100 * e['rej90']:.1f}")
            rows.append((lab(s) if i == 0 else " & ") + f" & {k:g} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    if rows:
        tex = (r"\begin{table}[H]\centering\small" "\n"
               r"\caption{Bandwidth sensitivity ($h_i=\kappa\hat s_iD_i^{-1/3}$): mean of $L^P_N$ at the truth / "
               r"rejection rate (\%) at 5\% / at 10\%.}\label{tab:bw}" "\n"
               r"\begin{tabular}{lllccc}\toprule" "\n"
               r"Cens. & $(n_1,n_2)$ & $\kappa$ & $p=0.25$ & $p=0.50$ & $p=0.75$\\\midrule" "\n"
               + "\n".join(rows[:-1]) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        open(os.path.join(outdir, "bw.tex"), "w").write(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    S, status = {}, []
    for s in SCEN:
        recs = load(a.raw, s["name"])
        if not recs:
            status.append((s["name"], 0)); continue
        S[s["name"]] = {"bw": summarize_bw, "bandapp": summarize_bandapp}.get(s["kind"], summarize_main)(recs)
        S[s["name"]]["scenario"] = s
        status.append((s["name"], len(recs)))
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    with open(os.path.join(a.out, "summary_point.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "R", "errors", "p", "est", "method", "cov90", "cov95",
                                       "len90", "len95", "nr95", "meanstat"])
        for name, x in S.items():
            if x["scenario"]["kind"] != "main":
                continue
            for p in PP:
                for m in EL + ["NA", "PLELc"]:
                    e = g(x, "point", p, m)
                    if e:
                        w.writerow([name, x["R"], x["errors"], p, x["point"][p]["est"], m, e["cov90"], e["cov95"],
                                    e.get("len90", ""), e.get("len95", ""), e.get("nr95", ""),
                                    e.get("meanstat", e.get("rho_mean", ""))])
    with open(os.path.join(a.out, "summary_band.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "R", "est", "cv90", "cv95", "method", "cov90", "cov95",
                                       "width90", "width95", "nr95"])
        for name, x in S.items():
            if x["scenario"]["kind"] != "main":
                continue
            b = x["band"]
            for m in EL + ["NA", "PLELc"]:
                e = b.get(m)
                if e:
                    w.writerow([name, x["R"], b["est"], b["cv90"], b["cv95"], m, e["cov90"], e["cov95"],
                                e.get("width90", ""), e.get("width95", ""), e.get("nr95", "")])
    with open(os.path.join(a.out, "summary_bw.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "kappa_p", "n", "mean", "rej90", "rej95"])
        for name, x in S.items():
            if x["scenario"]["kind"] == "bw":
                for k, e in x["stat"].items():
                    w.writerow([name, k, e["n"], e["mean"], e["rej90"], e["rej95"]])
    with open(os.path.join(a.out, "summary_bandapp.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "R", "est", "pmax_mean", "cv95", "cv95_fine", "PROEL_cov90",
                                       "PROEL_cov95", "PROEL_cov95_finecv", "NA_cov95"])
        for name, x in S.items():
            if x["scenario"]["kind"] == "bandapp" and "cv95" in x:
                w.writerow([name, x["R"], x["est"], x["pmax_mean"], x["cv95"], x["cv95_fine"], x["PROEL"]["cov90"],
                            x["PROEL"]["cov95"], x["PROEL"]["cov95_fine_cv"], x["NA"]["cov95"]])
    write_tables(S, os.path.join(a.out, "tables"))
    present = [(nm, n) for nm, n in status if n > 0]
    done = sum(1 for _, n in present if n >= REPS)
    print(f"{done}/{len(present)} scenarios present in {a.raw} are complete ({REPS} reps); "
          f"{len(status) - len(present)} scenarios not part of this run.")
    for name, n in present:
        if n < REPS:
            print(f"  {name}: {n}/{REPS}")
    err = sum(x.get("errors", 0) for x in S.values())
    print(f"total errored replications: {err}")


if __name__ == "__main__":
    main()
