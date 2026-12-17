"""RQ1: zero-shot detection across scale.

Writes (each its own file set under results/<profile>/rq1/):
  tab_models                 tab:models
  tab_rq1                    tab:rq1   AUPRC (mean ± sd over prompts), F1@0.5 / F1@tau*
  tab_rq1_full               every metric, every model x dataset x prompt, with 95% bootstrap CIs
  tab_rq1_templates          per-unique-template metrics (leakage control)
  tab_rq1_balanced           the balanced subset
  tab_rq1_prompt_sensitivity sd across the 3 prompts
  tab_cost                   tab:cost
  fig_scaling                fig:scaling (AUPRC vs params on AIT + collapse rate)
  fig_scaling_<dataset>      the same curve for each other dataset
  stats_rq1                  McNemar vs the v0 detector per dataset, Wilcoxon across datasets, Holm
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATASET_NAMES, Ctx, log, parse_args
from kakashi import metrics as M
from kakashi.data.sampling import dedup_by_template
from kakashi.detectors import MODEL_REGISTRY


def prompts_for(ctx, model):
    r = ctx.cfg["rq1"]
    kind = MODEL_REGISTRY[model]["kind"]
    if kind not in ("nli", "decoder") or model in r.get("single_prompt_models", []):
        return [0]
    return list(r.get("prompts", [0]))


def eval_one(y, s, tids, tau_star, B, seed):
    out = {"AUPRC": M.auprc(y, s), "AUROC": M.auroc(y, s), "F1@0.5": M.f1_at(y, s, 0.5),
           "F1@tau*": M.f1_at(y, s, tau_star), "tau*": tau_star, "FPR@95R": M.fpr_at_recall(y, s),
           "ECE": M.ece(y, s), "Brier": M.brier(y, s), "collapse_rate": M.collapse_rate(tids, s),
           "global_collapse": M.global_collapse(s), "pos_rate_pred": float((np.asarray(s) >= 0.5).mean())}
    lo, hi = M.bootstrap_ci(M.auprc, y, s, n=B, seed=seed)
    out["AUPRC_lo"], out["AUPRC_hi"] = lo, hi
    return out


def main(ctx: Ctx):
    r = ctx.cfg["rq1"]
    B = int(r.get("bootstrap", 1000))
    models, datasets = r["models"], ctx.cfg["data"]["datasets"]
    w = ctx.writer
    w.table("rq1", "tab_models", pd.DataFrame([
        {"Tier": MODEL_REGISTRY[m]["tier"], "Model": m, "HF checkpoint": MODEL_REGISTRY[m].get("hf", "-"),
         "Params (B)": MODEL_REGISTRY[m]["params_b"] if MODEL_REGISTRY[m]["params_b"] else "-",
         "Scoring": {"nli": "entailment prob.", "decoder": "next-token log-prob", "iforest": "anomaly score",
                     "tfidf_lr": "softmax (supervised)", "finetune": "softmax (supervised)"}[MODEL_REGISTRY[m]["kind"]]}
        for m in models]), paper_label="tab:models", caption="Model ladder", float_fmt="{:.3f}")

    rows, trows, brows, costs, preds = [], [], [], [], {}
    for model in models:
        for ds in datasets:
            for p in prompts_for(ctx, model):
                log(f"RQ1 {model} {ds} prompt {p}")
                dev, test, s_dev, s_test, st = ctx.scores(ds, model, p)
                tau = M.tune_threshold(dev.label.values, s_dev)
                y = test.label.values
                rec = {"model": model, "dataset": ds, "prompt": p, "n_test": len(y), "pos_test": int(y.sum()),
                       **eval_one(y, s_test, test.template_id.values, tau, B, ctx.seed), **st}
                rows.append(rec)
                yt, st_ = dedup_by_template(test, s_test)
                trows.append({"model": model, "dataset": ds, "prompt": p, "n_templates": len(yt),
                              "AUPRC_tmpl": M.auprc(yt, st_), "AUROC_tmpl": M.auroc(yt, st_),
                              "F1@0.5_tmpl": M.f1_at(yt, st_, 0.5)})
                if p == 0:
                    preds[(model, ds)] = (y, (s_test >= tau).astype(int))
                    if ctx.cfg["rq1"].get("balanced", True) and model not in r.get("skip_balanced_models", []):
                        bdev, btest, bs_dev, bs_test, _ = ctx.scores(ds, model, 0, kind="balanced")
                        brows.append({"model": model, "dataset": ds, "n": len(btest),
                                      "AUPRC": M.auprc(btest.label, bs_test), "AUROC": M.auroc(btest.label, bs_test),
                                      "F1@0.5": M.f1_at(btest.label, bs_test, 0.5)})
            if model in r.get("cost_models", models) and ds == datasets[0]:
                costs.append((model, st))
        ctx.release(model)

    full = pd.DataFrame(rows)
    w.table("rq1", "tab_rq1_full", full, caption="RQ1 all metrics (test split)", float_fmt="{:.4f}")
    w.table("rq1", "tab_rq1_templates", pd.DataFrame(trows), paper_label="tab:rq1extra", caption="RQ1 per unique template", float_fmt="{:.4f}")
    if brows:
        w.table("rq1", "tab_rq1_balanced", pd.DataFrame(brows), paper_label="tab:rq1extra", caption="RQ1 balanced subset", float_fmt="{:.4f}")

    # tab:rq1 (paper layout)
    paper = []
    for model in models:
        row = {"Tier": MODEL_REGISTRY[model]["tier"], "Model": model}
        for ds in datasets:
            g = full[(full.model == model) & (full.dataset == ds)]
            g0 = g[g.prompt == 0].iloc[0]
            sd = g.AUPRC.std(ddof=0) if len(g) > 1 else np.nan
            row[f"{DATASET_NAMES[ds]} AUPRC"] = f"{g.AUPRC.mean():.3f}" + (f" ± {sd:.3f}" if not np.isnan(sd) else "")
            row[f"{DATASET_NAMES[ds]} F1 / F1*"] = f"{g0['F1@0.5']:.3f} / {g0['F1@tau*']:.3f}"
        paper.append(row)
    w.table("rq1", "tab_rq1", pd.DataFrame(paper), paper_label="tab:rq1",
            caption="RQ1 zero-shot detection. AUPRC mean ± sd over prompts; F1 at tau=0.5 / tuned tau*")

    ps = full.groupby(["model", "dataset"]).agg(n_prompts=("prompt", "nunique"), AUPRC_mean=("AUPRC", "mean"),
                                                AUPRC_sd=("AUPRC", lambda x: x.std(ddof=0)),
                                                F1_sd=("F1@0.5", lambda x: x.std(ddof=0))).reset_index()
    w.table("rq1", "tab_rq1_prompt_sensitivity", ps, caption="Prompt sensitivity", float_fmt="{:.4f}")

    # tab:cost
    usd = float(r.get("usd_per_gpu_hour", 2.5))
    w.table("rq1", "tab_cost", pd.DataFrame([{
        "Model": m, "Latency/line (ms)": s["ms_per_line"], "Lines/s": s["lines_per_s"],
        "Peak mem. (GB)": s["peak_mem_gb"], "$ per 1M lines": usd * (1e6 / s["lines_per_s"]) / 3600}
        for m, s in costs]), paper_label="tab:cost (GPU rows)", caption="Inference cost per detector (this hardware)",
        float_fmt="{:.2f}", note=f"Hardware: see manifest. Price assumes ${usd}/accelerator-hour.")

    # fig:scaling
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam_style = {"NLI": ("s", "gray"), "Gemma 3": ("o", "tab:blue"), "Qwen3": ("^", "tab:orange")}
    for ds in datasets:
        agg = full[full.prompt == 0].copy()
        agg = agg[agg.dataset == ds]
        agg["family"] = agg.model.map(lambda m: MODEL_REGISTRY[m]["family"])
        agg["params_b"] = agg.model.map(lambda m: MODEL_REGISTRY[m]["params_b"])
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for fam, (mk, col) in fam_style.items():
            g = agg[agg.family == fam].sort_values("params_b")
            if g.empty:
                continue
            ax[0].plot(g.params_b, g.AUPRC, marker=mk, color=col, label=fam)
            ax[0].fill_between(g.params_b, g.AUPRC_lo, g.AUPRC_hi, color=col, alpha=0.15)
            ax[1].plot(g.params_b, g.pos_rate_pred, marker=mk, color=col, label=fam)
        ref = agg[agg.family == "Reference"]
        for _, rr in ref.iterrows():
            ax[0].axhline(rr.AUPRC, ls="--", lw=1, color="tab:red" if rr.model == "tfidf-lr" else "tab:green",
                          label=f"{rr.model} (ref.)")
        prev = full[(full.dataset == ds)].pos_test.iloc[0] / full[(full.dataset == ds)].n_test.iloc[0]
        ax[0].axhline(prev, ls=":", color="k", lw=1, label="prevalence")
        ax[1].axhline(prev, ls=":", color="k", lw=1, label="true prevalence")
        from matplotlib.ticker import NullFormatter, ScalarFormatter
        for a, t, yl in ((ax[0], f"(a) AUPRC on {DATASET_NAMES[ds]}", "AUPRC"),
                         (ax[1], "(b) Predicted-positive rate at τ=0.5 (collapse: near 0 or 1)", "Fraction predicted positive")):
            a.set_xscale("log"); a.set_ylim(0, 1); a.set_xlabel("Parameters (billions, log scale)")
            a.xaxis.set_major_formatter(ScalarFormatter()); a.xaxis.set_minor_formatter(NullFormatter())
            a.set_ylabel(yl); a.set_title(t, fontsize=9); a.grid(alpha=0.3)
        ax[1].legend(fontsize=7)
        ax[0].legend(fontsize=7)
        rid = "fig_scaling" if ds == datasets[0] else f"fig_scaling_{ds}"
        w.figure("rq1", rid, fig, data=agg[["model", "family", "params_b", "AUPRC", "AUPRC_lo", "AUPRC_hi", "pos_rate_pred", "collapse_rate", "global_collapse"]],
                 paper_label=None)   # paper uses fig:rq1 from make_paper_figures.py

    # statistics. AUPRC differences: paired, class-stratified bootstrap CI and a paired
    # permutation test (both on the same test items). McNemar is applied only to the
    # thresholded decisions at tau*, which is what it is designed for.
    ref = r.get("reference_model", "distilbert-mnli")
    st_rows, auprc_rows = [], []
    for (m, ds), (y, pr) in preds.items():
        if m == ref or (ref, ds) not in preds:
            continue
        _, _, _, s_m, _ = ctx.scores(ds, m, 0)
        _, _, _, s_r, _ = ctx.scores(ds, ref, 0)
        d, lo, hi, pb = M.paired_bootstrap_diff(M.auprc, y, s_m, s_r, n=B, seed=ctx.seed)
        pp = M.paired_permutation_test(M.auprc, y, s_m, s_r, n=B, seed=ctx.seed)
        auprc_rows.append({"model": m, "dataset": ds, "reference": ref, "ΔAUPRC": d, "CI lo": lo, "CI hi": hi,
                           "p (bootstrap)": pb, "p (permutation)": pp})
        diff, p = M.mcnemar(y, pr, preds[(ref, ds)][1])
        st_rows.append({"test": "McNemar on decisions at tau* vs " + ref, "model": m, "dataset": ds,
                        "stat(b-c)": diff, "p": p})
    if auprc_rows:
        ad = pd.DataFrame(auprc_rows)
        ad["p_holm (permutation)"] = M.holm(ad["p (permutation)"].tolist())
        w.table("rq1", "tab_rq1_delta_auprc", ad, float_fmt="{:.4f}", paper_label="tab:rq1delta",
                caption=f"RQ1 paired AUPRC differences vs {ref} (prompt 0): stratified paired bootstrap 95% CI "
                        f"({B} resamples) and paired permutation test ({B} permutations), Holm-corrected")

    # cross-dataset threshold transfer: tau* tuned on the dev slice of one dataset, F1 on the test
    # split of another (the score itself is zero-shot; only the operating point is transferred)
    tr_rows = []
    for model in models:
        for a in datasets:
            dev_a, _, s_dev_a, _, _ = ctx.scores(a, model, 0)
            tau_a = M.tune_threshold(dev_a.label.values, s_dev_a)
            for b in datasets:
                _, test_b, _, s_test_b, _ = ctx.scores(b, model, 0)
                tr_rows.append({"model": model, "tau from": a, "test on": b, "tau*": tau_a,
                                "F1": M.f1_at(test_b.label.values, s_test_b, tau_a)})
    w.table("rq1", "tab_rq1_transfer", pd.DataFrame(tr_rows), float_fmt="{:.3f}", paper_label="tab:transfer",
            caption="RQ1 threshold transfer: tau* tuned on one dataset's dev slice, F1 on another's test split")
    for m in models:
        if m == ref:
            continue
        a = [full[(full.model == m) & (full.dataset == d) & (full.prompt == 0)].AUPRC.mean() for d in datasets]
        b = [full[(full.model == ref) & (full.dataset == d) & (full.prompt == 0)].AUPRC.mean() for d in datasets]
        st_rows.append({"test": "Wilcoxon AUPRC across datasets vs " + ref, "model": m, "dataset": "all",
                        "stat(b-c)": float(np.nanmean(np.array(a) - np.array(b))), "p": M.wilcoxon(a, b)})
    st = pd.DataFrame(st_rows)
    if len(st):
        st["p_holm"] = M.holm(st.p.tolist())
    w.table("rq1", "stats_rq1", st, caption="RQ1 significance tests (Holm-corrected)", float_fmt="{:.4g}",
            note="With only 4 datasets the Wilcoxon test cannot reach p<0.05; it is reported for completeness.")


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
