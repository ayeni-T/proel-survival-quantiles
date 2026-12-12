#!/usr/bin/env python3
"""Build the revision tables from the ARCTIC summaries (merge_results.py output).
   python build_revision_tables.py <results_k07/summary.json> <results_k1/summary.json> <tables_dir>"""
import json, sys, os
k07, k1, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
PP = ["0.25", "0.5", "0.75"]


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def scen(S, kind, design):
    L = [x["scenario"] for x in S.values() if x["scenario"]["kind"] == kind and x["scenario"]["design"] == design]
    return sorted(L, key=lambda s: (s["cens"], s["n1"] != s["n2"], s["n1"]))


def lab(s):
    return f"{int(round(100 * s['cens']))}\\% & ({s['n1']},{s['n2']})"


def body(S, rows, fn):
    out, prev = [], None
    for s in rows:
        if prev is not None and s["cens"] != prev:
            out.append("\\midrule")
        prev = s["cens"]
        out.append(lab(s) + " & " + " & ".join(fn(S[s["name"]])) + " \\\\")
    return "\n".join(out)


def ipct(x):
    return "--" if x is None else f"{100 * x:.0f}"


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


# ---------------- not-bounded tables (Design A: same layout as before; Design B: new)
def notbounded(S, design, label, caption):
    M = ["PROEL", "PLEL", "PROELU", "NA"] if design == "A" else ["PROEL", "PLEL", "NA"]
    ML = {"PROELU": "PROEL-U"}
    BM = ["PROEL", "PLEL", "NA"]

    def f(x):
        c = []
        for p in PP:
            c += [ipct(g(x, "point", p, m, "nr95")) for m in M]
        c += [ipct(g(x, "band", m, "nr95")) if m != "NA" else "--" for m in BM]
        return c
    nm = len(M); cols = "ll" + "c" * (3 * nm + 3)
    hdr = " & ".join(f"\\multicolumn{{{nm}}}{{c}}{{$p={p if p != '0.5' else '0.50'}$}}" for p in PP)
    cm = "".join(f"\\cmidrule(lr){{{3 + j * nm}-{2 + (j + 1) * nm}}}" for j in range(3)) + \
         f"\\cmidrule(lr){{{3 + 3 * nm}-{5 + 3 * nm}}}"
    names = " & ".join([ML.get(m, m) for m in M] * 3 + BM)
    rows = scen(S, "main", design)
    return (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{" + ("1.1pt" if nm == 4 else "2.0pt") + "}\n"
            r"\begin{threeparttable}" "\n" r"\caption{" + caption + r"}\label{" + label + "}\n"
            r"\begin{tabular}{" + cols + r"}\toprule" "\n& & " + hdr + r" & \multicolumn{3}{c}{Band}\\" "\n" + cm + "\n"
            r"Cens. & $(n_1,n_2)$ & " + names + r"\\\midrule" "\n" + body(S, rows, f) + "\n"
            r"\bottomrule\end{tabular}" "\n"
            r"\begin{tablenotes}\footnotesize\item Percentages are rounded; 0 means below $0.5\%$. Intervals are "
            r"evaluated among estimable replications. An NA limit is counted as not bounded when it falls outside "
            r"$[-\max_jT_{2j},\max_jT_{1j}]$; NA band limits are not assessed (--).\end{tablenotes}" "\n" r"\end{threeparttable}\end{table}" "\n")


open(os.path.join(out, "notbounded_k07.tex"), "w").write(notbounded(
    k07, "A", "tab:notbounded", r"Design A, main analysis, $\kappa=0.7$: percentage of 95\% pointwise intervals and of "
    r"95\% simultaneous bands with at least one limit not bounded within follow-up."))
open(os.path.join(out, "notbounded_k1.tex"), "w").write(notbounded(
    k1, "A", "tab:notbounded_k1", r"Design A, sensitivity analysis, $\kappa=1$: percentage of 95\% pointwise intervals "
    r"and of 95\% simultaneous bands with at least one limit not bounded within follow-up."))
open(os.path.join(out, "notboundedB_k07.tex"), "w").write(notbounded(
    k07, "C", "tab:notboundedB", r"Design B, main analysis, $\kappa=0.7$: percentage of 95\% pointwise intervals and of "
    r"95\% simultaneous bands with at least one limit not bounded within follow-up."))


# ---------------- Design B coverage table with the estimability column
def designB(S, kap):
    M3 = ["PROEL", "PLEL", "NA"]

    def f(x):
        c = [pct(g(x, "point", p, m, "cov95")) for p in PP for m in M3]
        return c + [pct(g(x, "band", m, "cov95")) for m in M3] + [pct(g(x, "point", "0.75", "est")), pct(g(x, "band", "est"))]
    return (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.0pt}" "\n"
            r"\caption{Design B (covariate imbalance)" + kap + r": coverage (\%) of 95\% pointwise intervals and of the 95\% "
            r"simultaneous band on the grid $p=0.20,0.25,\dots,0.60$, both conditional on estimability. Est.: percentage of "
            r"replications in which $p=0.75$ (pointwise) or the whole grid (band) is estimable; it is at least "
            r"$99.9\%$ at $p=0.25$ and at least $96.5\%$ at $p=0.5$ in every setting. Monte Carlo standard error of a coverage near $95\%$: $0.3$ points.}"
            r"\label{tab:designC" + ("" if "0.7" in kap else "_k1") + "}\n"
            r"\begin{tabular}{llcccccccccccccc}\toprule" "\n"
            r"& & \multicolumn{3}{c}{$p=0.25$} & \multicolumn{3}{c}{$p=0.50$} & \multicolumn{3}{c}{$p=0.75$} & "
            r"\multicolumn{3}{c}{Band} & \multicolumn{2}{c}{Est.}\\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(lr){15-16}" "\n"
            r"Cens. & $(n_1,n_2)$ & " + " & ".join(M3 * 4) + r" & $p{=}0.75$ & Band\\\midrule" "\n"
            + body(S, scen(S, "main", "C"), f) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")


open(os.path.join(out, "designC_k07.tex"), "w").write(designB(k07, r", main analysis, $\kappa=0.7$"))
open(os.path.join(out, "designC_k1.tex"), "w").write(designB(k1, r", sensitivity analysis, $\kappa=1$"))


# ---------------- C2: calibrated plug-in comparator
def plelc(S, design, dl):
    def f(x):
        c = []
        for p in PP:
            r = g(x, "point", p, "PLELc", "rho_mean")
            c += [pct(g(x, "point", p, "PROEL", "cov95")), pct(g(x, "point", p, "PLEL", "cov95")),
                  pct(g(x, "point", p, "PLELc", "cov95")), "--" if r is None else f"{r:.3f}"]
        return c + [pct(g(x, "band", m, "cov95")) for m in ("PROEL", "PLEL", "PLELc")]
    rows = [s for s in scen(S, "main", design) if s["cens"] in (0.2, 0.4)]
    return (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{1.25pt}" "\n"
            r"\caption{Design " + dl + r", $\kappa=0.7$: coverage (\%) of 95\% intervals from PROEL, PLEL and the "
            r"calibrated plug-in PLEL$_{\rm c}$, which compares the PLEL ratio with $\hat\varrho(p)\chi^2_{1,0.95}$; "
            r"$\bar\varrho$: Monte Carlo mean of $\hat\varrho(p)$. Band: 95\% simultaneous band on $p=0.20,0.25,\dots,0.60$ "
            r"(PLEL$_{\rm c}$ divides each pointwise ratio by $\hat\varrho(p)$ before taking the maximum). Conditional on "
            r"estimability; $10\%$ censoring is omitted (it lies between the rows shown).}\label{tab:plelc" + dl + "}\n"
            r"\begin{tabular}{llccccccccccccccc}\toprule" "\n"
            r"& & \multicolumn{4}{c}{$p=0.25$} & \multicolumn{4}{c}{$p=0.50$} & \multicolumn{4}{c}{$p=0.75$} & "
            r"\multicolumn{3}{c}{Band}\\" "\n"
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}\cmidrule(lr){15-17}" "\n"
            r"Cens. & $(n_1,n_2)$ & " + " & ".join(["PROEL", "PLEL", "PLEL$_{\\rm c}$", r"$\bar\varrho$"] * 3)
            + r" & PROEL & PLEL & PLEL$_{\rm c}$\\\midrule" "\n"
            + body(S, rows, f) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")


open(os.path.join(out, "plelcA_k07.tex"), "w").write(plelc(k07, "A", "A"))
open(os.path.join(out, "plelcB_k07.tex"), "w").write(plelc(k07, "C", "B"))


# ---------------- C1: band at the applied configuration
def bandapp(S):
    out, prev = [], None
    app = sorted([x for x in S.values() if x["scenario"]["kind"] == "bandapp"],
                 key=lambda x: (x["scenario"]["design"], x["scenario"]["cens"], x["scenario"]["n1"]))
    for x in app:
        s = x["scenario"]
        if prev is not None and s["design"] != prev:
            out.append("\\midrule")
        prev = s["design"]
        out.append(("A" if s["design"] == "A" else "B") + " & " + lab(s) + " & " + " & ".join([
            pct(x["est"]), f"{x['pmax_mean']:.3f}", f"{x['cv95']:.2f}", pct(x["PROEL"]["cov90"]),
            pct(x["PROEL"]["cov95"]), pct(x["NA"]["cov95"]), f"{100 * x['cv95_reldiff']:.1f}",
            pct(x["PROEL"]["cov95_fine_cv"])]) + " \\\\")
    return (r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}" "\n"
            r"\caption{Simultaneous bands at the configuration used for the data ($\kappa=0.7$): grid "
            r"$p=0.10,0.125,\dots,\hat p_{\max}$, with $\hat p_{\max}=\min\{0.80$, largest estimable level$\}$ chosen from "
            r"each sample. Est.: replications with at least five grid levels (\%); $\hat p_{\max}$, $\hat C_{0.95}$: "
            r"Monte Carlo means; PROEL and NA: simultaneous coverage (\%) of the 90\% and 95\% bands; "
            r"$\delta\hat C$: mean relative increase (\%) of $\hat C_{0.95}$ when the grid step is halved to $0.0125$; "
            r"last column: coverage of the PROEL statistic on the original grid against that finer-grid critical value. "
            r"5{,}000 replications per row.}\label{tab:bandapp}" "\n"
            r"\begin{tabular}{lllcccccccc}\toprule" "\n"
            r"& & & & & & \multicolumn{2}{c}{PROEL} & NA & & PROEL\\" "\n"
            r"\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){11-11}" "\n"
            r"Design & Cens. & $(n_1,n_2)$ & Est. & $\hat p_{\max}$ & $\hat C_{0.95}$ & 90\% & 95\% & 95\% & "
            r"$\delta\hat C$ & 95\%, fine $\hat C$\\\midrule" "\n" + "\n".join(out) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")


open(os.path.join(out, "bandapp_k07.tex"), "w").write(bandapp(k07))
print("tables written to", out)
