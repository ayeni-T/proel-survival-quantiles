#!/usr/bin/env python3
"""Simulation figures for the paper: coverage and interval length versus sample size.

    python make_plots.py --summary results/summary.json --out results/figures [--label "kappa = 1"]
    python make_plots.py --summary results_k07/summary.json --compare results/summary.json \
                         --out results_k07/figures --label "kappa = 0.7" --compare-label "kappa = 1"

Output (PDF for LaTeX + PNG for viewing), laid out as in the manuscript:
  main/fig1_coverage95_A    95% pointwise coverage, design A (rows = censoring, cols = p)
  main/fig2_designC         design C: 95% pointwise and band coverage (why beta is re-estimated)
  main/fig3_bands_A         simultaneous bands, design A: coverage (90%, 95%) and width
  supplement/figS1_length95_A    median length of 95% intervals, design A
  supplement/figS2_coverage90_A  90% pointwise coverage, design A
  supplement/figS3_kappa_A, figS4_kappa_C   (with --compare) PROEL under the two bandwidths
  captions.tex              suggested LaTeX captions
In-figure titles are off by default (captions carry them); --titles turns them on.
Only balanced scenarios (n1 = n2) are plotted against n; unbalanced ones stay in the tables.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

STYLE = {  # colour + marker + dash: identity never relies on colour alone
    "PROEL":  dict(color="#2a78d6", marker="o", ls="-",  lw=2.2, label="PROEL"),
    "PLEL":   dict(color="#eb6834", marker="s", ls="--", lw=1.6, label="PLEL"),
    "PROELU": dict(color="#1baf7a", marker="^", ls="-.", lw=1.6, label="PROEL-U"),
    "NA":     dict(color="#eda100", marker="D", ls=":",  lw=1.8, label="NA"),
}
INK, MUTED, GRID = "#2b2b2b", "#6f6f6f", "#e7e7e7"
TITLES = False      # journals put the title in the LaTeX caption; --titles turns them on for viewing


def title(fig, text):
    if TITLES:
        fig.suptitle(text, fontsize=10.5, color=INK)
PP = ["0.25", "0.5", "0.75"]
CENS = [0.1, 0.2, 0.4]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def series(S, design, cens, getter):
    pts = []
    for x in S.values():
        sc = x["scenario"]
        if sc["kind"] == "main" and sc["design"] == design and sc["n1"] == sc["n2"] and abs(sc["cens"] - cens) < 1e-9:
            v = getter(x)
            if v is not None:
                pts.append((sc["n1"], v))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def xaxis(ax, ns):
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off(); ax.grid(axis="y", color=GRID, lw=0.6)


def nominal(ax, level, R=5000):
    se = 100 * 1.96 * np.sqrt(level * (1 - level) / R)
    ax.axhspan(100 * level - se, 100 * level + se, color="#d9d9d9", alpha=0.5, lw=0)
    ax.axhline(100 * level, color=MUTED, lw=0.9, ls=(0, (4, 3)))


def plain_log_y(ax):
    """Log-scale y axis labelled with plain decimals (0.2, 0.5, 1, 2) instead of 6x10^-1."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"), dpi=170)
    plt.close(fig)


def legend(fig, methods, extra=None):
    h = [plt.Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], ls=STYLE[m]["ls"],
                    lw=STYLE[m]["lw"], label=STYLE[m]["label"]) for m in methods]
    if extra:
        h += extra
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8.5)


def grid_plot(S, design, methods, getter, ylab, ttl, out, name, level=None, ylim=None, logy=False):
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.6), sharex=True, sharey=not logy)
    allns = sorted({x["scenario"]["n1"] for x in S.values() if x["scenario"]["kind"] == "main"
                    and x["scenario"]["design"] == design and x["scenario"]["n1"] == x["scenario"]["n2"]})
    for r, c in enumerate(CENS):
        for k, p in enumerate(PP):
            ax = axes[r, k]
            if level:
                nominal(ax, level)
            for m in methods:
                ns, v = series(S, design, c, lambda x, m=m, p=p: getter(x, p, m))
                if ns:
                    st = STYLE[m]
                    ax.plot(ns, v, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=4.5)
            xaxis(ax, allns)
            if logy:
                plain_log_y(ax)
            if ylim:
                ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(f"p = {p}", fontsize=9.5, color=INK)
            if k == 0:
                ax.set_ylabel(f"{int(c * 100)}% censoring\n{ylab}")
            if r == 2:
                ax.set_xlabel("n per group")
    extra = [plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.6,
                           label=f"nominal ± 1.96 MC s.e.")] if level else None
    legend(fig, methods, extra)
    title(fig, ttl)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97 if TITLES else 1))
    save(fig, out, name)


def band_plot(S, out, name="fig_band_A", sfx=""):
    methods = ["PROEL", "PLEL", "PROELU", "NA"]
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.6), sharex=True)
    allns = sorted({x["scenario"]["n1"] for x in S.values() if x["scenario"]["kind"] == "main"
                    and x["scenario"]["design"] == "A" and x["scenario"]["n1"] == x["scenario"]["n2"]})
    for k, c in enumerate(CENS):
        for r, (what, lev) in enumerate((("cov90", 0.90), ("cov95", 0.95), ("width95", None))):
            ax = axes[r, k]
            if lev:
                nominal(ax, lev)
            for m in methods:
                ns, v = series(S, "A", c, lambda x, m=m: (None if g(x, "band", m, what) is None else
                                                         (100 * g(x, "band", m, what) if lev else g(x, "band", m, what))))
                if ns:
                    st = STYLE[m]
                    ax.plot(ns, v, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=4.5)
            xaxis(ax, allns)
            if r == 0:
                ax.set_title(f"{int(c * 100)}% censoring", fontsize=9.5, color=INK)
            if k == 0:
                ax.set_ylabel({0: "90% band coverage (%)", 1: "95% band coverage (%)", 2: "95% band width"}[r])
            if r == 2:
                ax.set_xlabel("n per group"); plain_log_y(ax)
    legend(fig, methods, [plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.6, label="nominal ± 1.96 MC s.e.")])
    title(fig, "Design A: simultaneous confidence bands on p ∈ [0.2, 0.6]" + sfx)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97 if TITLES else 1))
    save(fig, out, name)


def designC_plot(S, out, name="fig_designC", sfx=""):
    methods = ["PROEL", "PLEL", "NA"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.6), sharex=True, sharey=True)
    allns = sorted({x["scenario"]["n1"] for x in S.values() if x["scenario"]["kind"] == "main"
                    and x["scenario"]["design"] == "C"})
    cols = [(p, f"p = {p}") for p in PP] + [("band", "95% band, p ∈ [0.2, 0.6]")]
    for r, c in enumerate(CENS):
        for k, (key, lab) in enumerate(cols):
            ax = axes[r, k]; nominal(ax, 0.95)
            for m in methods:
                get = (lambda x, m=m: None if g(x, "band", m, "cov95") is None else 100 * g(x, "band", m, "cov95")) \
                    if key == "band" else \
                    (lambda x, m=m, key=key: None if g(x, "point", key, m, "cov95") is None else 100 * g(x, "point", key, m, "cov95"))
                ns, v = series(S, "C", c, get)
                if ns:
                    st = STYLE[m]
                    ax.plot(ns, v, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=4.5)
            xaxis(ax, allns)
            if r == 0:
                ax.set_title(lab, fontsize=9.5, color=INK)
            if k == 0:
                ax.set_ylabel(f"{int(c * 100)}% censoring\ncoverage (%)")
            if r == 2:
                ax.set_xlabel("n per group")
    legend(fig, methods, [plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.6, label="nominal ± 1.96 MC s.e.")])
    title(fig, "Design C (covariate imbalance): coverage of 95% intervals and bands" + sfx)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97 if TITLES else 1))
    save(fig, out, name)


def kappa_plot(S, C, lab, clab, out, names=("fig_kappa_A", "fig_kappa_C")):
    """PROEL coverage (95%) under the two bandwidth constants: one figure per design,
    rows = censoring, columns = p and the band; two lines per panel."""
    for design in ("A", "C"):
        fig, axes = plt.subplots(3, 4, figsize=(11, 7.4), sharex=True, sharey=True)
        allns = sorted({x["scenario"]["n1"] for x in S.values() if x["scenario"]["kind"] == "main"
                        and x["scenario"]["design"] == design and x["scenario"]["n1"] == x["scenario"]["n2"]})
        for r, cc in enumerate(CENS):
            for k, key in enumerate(PP + ["band"]):
                ax = axes[r, k]; nominal(ax, 0.95)
                for D, colr, mk, ls, lw in ((S, "#2a78d6", "o", "-", 2.2), (C, "#6f6f6f", "s", "--", 1.6)):
                    get = (lambda x: None if g(x, "band", "PROEL", "cov95") is None else 100 * g(x, "band", "PROEL", "cov95")) \
                        if key == "band" else (lambda x, key=key: None if g(x, "point", key, "PROEL", "cov95") is None
                                               else 100 * g(x, "point", key, "PROEL", "cov95"))
                    ns, v = series(D, design, cc, get)
                    ax.plot(ns, v, color=colr, marker=mk, ls=ls, lw=lw, ms=4.5)
                xaxis(ax, allns)
                if r == 0:
                    ax.set_title("95% band, p ∈ [0.2, 0.6]" if key == "band" else f"p = {key}", fontsize=9.5, color=INK)
                if k == 0:
                    ax.set_ylabel(f"{int(cc * 100)}% censoring\nPROEL coverage (%)")
                if r == 2:
                    ax.set_xlabel("n per group")
        h = [plt.Line2D([], [], color="#2a78d6", ls="-", lw=2.2, marker="o", label=lab),
             plt.Line2D([], [], color="#6f6f6f", ls="--", lw=1.6, marker="s", label=clab),
             plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.6, label="nominal ± 1.96 MC s.e.")]
        fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5)
        title(fig, f"Design {design}: PROEL coverage of 95% intervals and bands under two bandwidth constants")
        fig.tight_layout(rect=(0, 0.05, 1, 0.97 if TITLES else 1))
        save(fig, out, names[0] if design == "A" else names[1])


CAPTIONS = {
    "fig1_coverage95_A": "Empirical coverage (\\%) of 95\\% pointwise confidence intervals for $\\Delta(p)$ in design A, "
                         "by sample size per group, censoring rate (rows) and quantile level (columns); 5{,}000 "
                         "replications. The grey band is $95\\pm1.96$ Monte Carlo standard errors.",
    "fig2_designC": "Design C (covariate imbalance between groups): empirical coverage (\\%) of 95\\% pointwise "
                    "intervals ($p=0.25,0.5,0.75$) and of the 95\\% simultaneous band on $p\\in[0.2,0.6]$.",
    "fig3_bands_A": "Simultaneous confidence bands on $p\\in[0.2,0.6]$ in design A: coverage at the 90\\% and 95\\% "
                    "levels and median band width at 95\\%, by censoring rate (columns).",
    "figS1_length95_A": "Median length of 95\\% pointwise intervals in design A (log scale), after intersecting with "
                        "the identifiable range $[-\\max_jT_{2j},\\max_jT_{1j}]$.",
    "figS2_coverage90_A": "Empirical coverage (\\%) of 90\\% pointwise intervals in design A.",
    "figS3_kappa_A": "Design A: coverage (\\%) of 95\\% PROEL intervals and bands with bandwidth constant "
                     "{lab} (main analysis) and {clab}; identical simulated data under both.",
    "figS4_kappa_C": "Design C: coverage (\\%) of 95\\% PROEL intervals and bands with bandwidth constant "
                     "{lab} (main analysis) and {clab}; identical simulated data under both.",
}


def main():
    global TITLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.json")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--label", default="", help='e.g. "κ = 0.7" (used in titles and captions)')
    ap.add_argument("--compare", default=None, help="summary.json of the sensitivity run (adds figS3/S4)")
    ap.add_argument("--compare-label", default="comparison")
    ap.add_argument("--titles", action="store_true", help="draw titles inside the figures (for viewing)")
    a = ap.parse_args()
    TITLES = a.titles
    S = json.load(open(a.summary))
    main_dir, supp_dir = os.path.join(a.out, "main"), os.path.join(a.out, "supplement")
    os.makedirs(main_dir, exist_ok=True); os.makedirs(supp_dir, exist_ok=True)
    sfx = f" ({a.label})" if a.label else ""
    cov = lambda lev: (lambda x, p, m: None if g(x, "point", p, m, "cov" + lev) is None
                       else 100 * g(x, "point", p, m, "cov" + lev))
    four = ["PROEL", "PLEL", "PROELU", "NA"]

    # main text
    grid_plot(S, "A", four, cov("95"), "coverage (%)", "Design A: coverage of 95% pointwise intervals" + sfx,
              main_dir, "fig1_coverage95_A", level=0.95)
    designC_plot(S, main_dir, name="fig2_designC", sfx=sfx)
    band_plot(S, main_dir, name="fig3_bands_A", sfx=sfx)
    # supplement
    grid_plot(S, "A", four, lambda x, p, m: g(x, "point", p, m, "len95"), "median length",
              "Design A: median length of 95% pointwise intervals" + sfx, supp_dir, "figS1_length95_A", logy=True)
    grid_plot(S, "A", four, cov("90"), "coverage (%)", "Design A: coverage of 90% pointwise intervals" + sfx,
              supp_dir, "figS2_coverage90_A", level=0.90)
    made = ["fig1_coverage95_A", "fig2_designC", "fig3_bands_A", "figS1_length95_A", "figS2_coverage90_A"]
    if a.compare:
        kappa_plot(S, json.load(open(a.compare)), a.label or "main", a.compare_label, supp_dir,
                   names=("figS3_kappa_A", "figS4_kappa_C"))
        made += ["figS3_kappa_A", "figS4_kappa_C"]

    lab = a.label.replace("κ", "$\\kappa$") or "main"
    clab = a.compare_label.replace("κ", "$\\kappa$")
    with open(os.path.join(a.out, "captions.tex"), "w") as f:
        for name in made:
            where = "main" if name.startswith("fig") and not name.startswith("figS") else "supplement"
            cap = CAPTIONS[name].replace("{lab}", lab).replace("{clab}", clab)
            f.write(f"% {where}/{name}.pdf\n\\caption{{{cap}}}\n\n")
    print("main text :", ", ".join(m for m in made if not m.startswith("figS")))
    print("supplement:", ", ".join(m for m in made if m.startswith("figS")))
    print("figures and captions.tex written to", a.out)


if __name__ == "__main__":
    main()
