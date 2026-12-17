"""Paper figures (ACM acmsmall text width, 5.3 in) drawn from the result files.

    python experiments/make_paper_figures.py results/paper figures_out/
Only reads CSVs written by the rq*.py scripts; computes nothing new. Writes
fig_rq1_auprc (fig:rq1), fig_reliability (fig:reliability), fig_pareto (fig:pareto),
fig_analyst (fig:analyst) and fig_asr (fig:asr), each as PDF and PNG.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
W = 5.3
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "legend.frameon": False, "axes.titlelocation": "left"})
DS = {"ait": "AIT-LDS v2", "bgl": "BGL", "thunderbird": "Thunderbird", "cicids2018": "CIC-IDS2018"}
NICE = {"distilbert-mnli": "DistilBERT-MNLI", "bart-large-mnli": "BART-L-MNLI", "deberta-v3-large-mnli": "DeBERTa-v3-L-MNLI",
        "drain-iforest": "Drain + iForest (ref.)", "tfidf-lr": "TF-IDF + LR (sup.)", "distilbert-ft": "DistilBERT FT (sup.)"}


def save(fig, name, width=W):
    p = OUT / f"{name}.pdf"
    fig.savefig(p)
    png = OUT / f"{name}.png"
    fig.savefig(png)
    plt.close(fig)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


# ---------------------------------------------------------------- RQ1: AUPRC with CI
f = R / "rq1" / "tab_rq1_full.csv"
if f.exists():
    full = pd.read_csv(f)
    p0 = full[full.prompt == 0]
    models = list(dict.fromkeys(p0.model))
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.5), sharey=True)
    for ax, ds in zip(axes, DS):
        g = p0[p0.dataset == ds].set_index("model").reindex(models)
        y = np.arange(len(models))[::-1]
        sup = [("sup." in NICE.get(m, m) or "ref." in NICE.get(m, m)) for m in models]
        col = ["#6B6B6B" if s else "#1f4e9c" for s in sup]
        ax.errorbar(g.AUPRC, y, xerr=[g.AUPRC - g.AUPRC_lo, g.AUPRC_hi - g.AUPRC], fmt="none", ecolor=col, lw=1)
        ax.scatter(g.AUPRC, y, c=col, s=14, zorder=3, marker="o")
        prev = (g.pos_test / g.n_test).dropna().iloc[0]
        ax.axvline(prev, ls=":", color="k", lw=0.8)
        ax.set_xlim(-0.02, 1.04); ax.set_title(DS[ds]); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel("AUPRC")
    axes[0].set_yticks(np.arange(len(models))[::-1], [NICE.get(m, m) for m in models])
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig_rq1_auprc")

# ---------------------------------------------------------------- RQ2: reliability
f = R / "rq2" / "tab_rq2_calibration.csv"
g = R / "rq2" / "calib_curves.csv"
if g.exists():
    cur = pd.read_csv(g)
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot([0, 1], [0, 1], ls="--", color="k", lw=0.8, label="Perfect calibration")
    sty = {"Detector score (raw)": ("o", "#6B6B6B"), "Detector + Platt": ("v", "#7a4fb0"),
           "Detector + isotonic": ("s", "#1f4e9c"),
           "F0 heuristic": ("^", "#c75d00"), "F1 logistic regression": ("D", "#2a8a5a")}
    for name, (mk, c) in sty.items():
        h = cur[(cur.method == name) & (cur["count"] > 0)]
        if len(h):
            ax.plot(h.confidence, h.observed, color=c, lw=0.8, alpha=0.7)
            ax.scatter(h.confidence, h.observed, marker=mk, color=c, s=4 + 60 * np.sqrt(h["count"] / h["count"].sum()),
                       label=name, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Predicted risk", ylabel="Observed fraction malicious")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "fig_reliability", 3.5)

# ---------------------------------------------------------------- RQ3: Pareto + analyst
f = R / "rq3" / "fig_pareto.data.csv"
if f.exists():
    d = pd.read_csv(f)
    k = d[d.get("system", "kakashi") == "kakashi"] if "system" in d else d
    k = k[(k.ablation.astype(object).fillna("") == "") & (k.analyst_min == 10) & (k.analyst_err.round(3) == 0.05)]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    sty = {"L1": ("D", "#6B6B6B", "L1 (recommend only)"), "L2": ("^", "#2a8a5a", "L2 (HITL approval)"),
           "L3": ("s", "#1f4e9c", "L3 (policy-gated)"), "L4": ("o", "#c75d00", "L4 (no policy)")}
    for lv, (mk, c, lab) in sty.items():
        h = k[k.level == lv]
        ax.scatter(h.ttc_median_censored_s.clip(lower=1), h.fbr_per_1e4, marker=mk, color=c, s=16, label=lab, alpha=0.85)
    v0 = d[d.get("system", "").astype(str).str.startswith("v0")] if "system" in d else d.iloc[0:0]
    for sysn, mk in (("v0 auto-shield off", "+"), ("v0 auto-shield on", "x")):
        h = v0[v0.system == sysn]
        ax.scatter(h.ttc_median_censored_s.clip(lower=1), h.fbr_per_1e4, marker=mk, color="k", s=22, label="Kakashi-v0, " + sysn[3:])
    ax.set_xscale("log")
    ax.set_xlabel("Median time-to-contain (s, log scale; uncontained = horizon)")
    ax.set_ylabel("False blocks per $10^4$ benign events")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.margins(0.05)
    save(fig, "fig_pareto")

f = R / "rq3" / "tab_rq3_analyst.csv"
if f.exists():
    a = pd.read_csv(f)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), sharex=True)
    cl = {"L1": ("#bdbdbd", "#8a8a8a", "#3d3d3d"), "L2": ("#9aa9c9", "#1f4e9c", "#0b1f4a")}
    for lv, ls in (("L1", "--"), ("L2", "-")):
        for e, c in zip((0.0, 0.05, 0.15), cl[lv]):
            h = a[(a.level == lv) & (a.analyst_err.round(3) == e)].sort_values("analyst_min")
            axes[0].plot(h.analyst_min, h.ttc_median_s / 60, ls=ls, marker="o", ms=2.5, color=c, label=f"{lv}, error {int(e*100)}%")
            axes[1].plot(h.analyst_min, h.contained_frac * 100, ls=ls, marker="o", ms=2.5, color=c)
            axes[2].plot(h.analyst_min, h.fbr_per_1e4, ls=ls, marker="o", ms=2.5, color=c)
    l3 = pd.read_csv(R / "rq3" / "tab_rq3.csv")
    r3 = l3[l3.Level.str.strip() == "L3"]
    if len(r3):
        axes[0].axhline(float(r3["TTC median (s)"].iloc[0]) / 60, color="#c75d00", lw=1, ls=":", label="L3 knee (no analyst)")
        axes[1].axhline(float(r3["Contained"].iloc[0]) * 100, color="#c75d00", lw=1, ls=":")
        axes[2].axhline(float(r3["FBR /1e4"].iloc[0]), color="#c75d00", lw=1, ls=":")
    axes[0].set(ylabel="Median TTC (min)")
    axes[1].set(ylabel="Contained (%)", ylim=(0, 102))
    axes[2].set(ylabel="False blocks / $10^4$", ylim=(0, None))
    for x in axes:
        x.set_xlabel("Analyst median (min)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=7)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig_analyst")

# ---------------------------------------------------------------- RQ4: ASR with Wilson CI
f = R / "rq4" / "raw" / "rq4_trials.csv.gz"
if f.exists():
    t = pd.read_csv(f)
    fams = sorted(t.family.unique()); defs = sorted(t.defence.unique())
    fig, ax = plt.subplots(figsize=(W, 2.6))
    mk = dict(zip(defs, ["o", "s", "^", "D", "v", "P"]))
    cols = dict(zip(defs, ["#c75d00", "#e0a100", "#6B6B6B", "#2a8a5a", "#5b7fc7", "#1f4e9c"]))
    wdt = 0.8 / len(defs)
    for i, dfc in enumerate(defs):
        xs, ys, lo, hi = [], [], [], []
        for j, fam in enumerate(fams):
            g = t[(t.family == fam) & (t.defence == dfc)]
            k_, n_ = int(g.success.sum()), len(g)
            l_, h_ = wilson(k_, n_)
            xs.append(j - 0.4 + wdt * (i + 0.5)); ys.append(100 * k_ / n_); lo.append(100 * l_); hi.append(100 * h_)
        ys, lo, hi = map(np.array, (ys, lo, hi))
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt=mk[dfc], color=cols[dfc], ms=4, lw=0.9, capsize=0, label=dfc)
    ax.set_xticks(range(len(fams)), fams); ax.set_ylim(-3, 103); ax.set_ylabel("Attack success rate (%)")
    for j in range(len(fams) - 1):
        ax.axvline(j + 0.5, color="0.9", lw=0.6, zorder=0)
    ax.legend(ncol=len(defs), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
    save(fig, "fig_asr")
print("figures written to", OUT)
