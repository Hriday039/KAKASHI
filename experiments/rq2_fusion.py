"""RQ2: risk fusion. F0 heuristic, F1 logistic regression, F2 LLM (v0 JSON prompt),
F3 LLM + ATT&CK retrieval.

Writes under results/<profile>/rq2/:
  tab_rq2                 tab:rq2  AUPRC, nDCG@20, ECE, Brier, score SD, Fleiss kappa
  tab_rq2_all_alerts      F0/F1 on every alert (not only the LLM subsample)
  fig_reliability         fig:reliability (15 bins)
  annotation_sheet.csv    LLM summaries for two annotators (groundedness, IP/asset correctness)
  raw/rq2_llm_runs        every LLM response (for audit)
Run ``rq2_annotation_kappa.py`` after annotators fill the sheet to get tab_rq2_kappa.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import Ctx, log, parse_args
from kakashi import metrics as M
from kakashi.attack_kb import AttackKB
from kakashi.cti import SimulatedFeed
from kakashi.fusion import HeuristicFuser, LLMFuser, LogRegFuser
from kakashi.llm import make_llm

ASSET_BY_SOURCE = [("access", ("intranet-web", "HIGH")), ("error", ("intranet-web", "HIGH")),
                   ("auth", ("intranet-server", "HIGH")), ("openvpn", ("vpn-gateway", "MEDIUM")),
                   ("dnsmasq", ("inet-firewall", "MEDIUM"))]


def asset_of(source: str):
    for k, v in ASSET_BY_SOURCE:
        if k in source:
            return v
    return ("unknown", "LOW")


def alerts_from(df: pd.DataFrame, s: np.ndarray, th: float, min_n: int) -> pd.DataFrame:
    d = df.assign(det=s)
    a = d[d.det >= th]
    if len(a) < min_n:
        a = d.nlargest(min(min_n, len(d)), "det")
    return a.reset_index(drop=True)


def main(ctx: Ctx):
    r = ctx.cfg["rq2"]
    ds, model = r["dataset"], r["detector"]
    dev, test, s_dev, s_test, _ = ctx.scores(ds, model, 0)
    feed = SimulatedFeed(malicious=set(pd.concat([dev, test]).query("label == 1").src_ip.dropna()), seed=ctx.seed)
    def prep(df, s):
        a = alerts_from(df, s, 0.5, 100)
        a["cti"] = [feed.score(ip if isinstance(ip, str) else None) for ip in a.src_ip]
        a["asset"], a["crit"] = zip(*[asset_of(src) for src in a.source])
        return a
    A_dev, A = prep(dev, s_dev), prep(test, s_test)
    log(f"RQ2 alerts dev={len(A_dev)} test={len(A)} pos={A.label.mean():.2f}")
    f0 = HeuristicFuser()
    f1 = LogRegFuser().fit(A_dev.det, A_dev.cti, A_dev.crit, A_dev.label)
    w = ctx.writer

    # all-alert table (no LLM)
    rows = []
    for f in (f0, f1):
        p = f.score(A.det, A.cti, A.crit)
        rows.append({"Fuser": f.name, "n": len(A), "AUPRC": M.auprc(A.label, p), "nDCG@20": M.ndcg_at_k(A.label, p, 20),
                     "ECE": M.ece(A.label, p), "Brier": M.brier(A.label, p)})
    w.table("rq2", "tab_rq2_all_alerts", pd.DataFrame(rows), caption="RQ2 non-LLM fusers on all alerts",
            note=f"CTI: {feed.meta()}")

    # calibration methods (all fitted on dev-split alerts, evaluated on test-split alerts)
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    yd, yt = A_dev.label.values, A.label.values
    cal = {"Detector score (raw)": A.det.values}
    if len(np.unique(yd)) == 2:
        pl = LogisticRegression().fit(A_dev[["det"]].values, yd)
        cal["Detector + Platt"] = pl.predict_proba(A[["det"]].values)[:, 1]
        cal["Detector + isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(A_dev.det.values, yd).predict(A.det.values)
        p1d = f1.score(A_dev.det, A_dev.cti, A_dev.crit)
        p1t = f1.score(A.det, A.cti, A.crit)
        cal["F1 logistic regression"] = p1t
        cal["F1 + isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(p1d, yd).predict(p1t)
    cal["F0 heuristic"] = f0.score(A.det, A.cti, A.crit)
    crow = []
    for name, p in cal.items():
        p = np.asarray(p, float)
        crow.append({"Method": name, "n": len(yt), "AUPRC": M.auprc(yt, p), "ECE (15 equal-width)": M.ece(yt, p),
                     "ECE (15 equal-mass)": M.ece_equal_mass(yt, p), "Brier": M.brier(yt, p)})
    curves = [{"method": name, "bin": b, "confidence": cf, "observed": fr, "count": cnt}
              for name, p in cal.items() for b, cf, fr, cnt in M.reliability_curve(yt, np.asarray(p, float))]
    pd.DataFrame(curves).to_csv(w._sub("rq2") / "calib_curves.csv", index=False)
    w.table("rq2", "tab_rq2_calibration", pd.DataFrame(crow), float_fmt="{:.3f}", paper_label="tab:rq2cal",
            caption="RQ2 calibration methods on test alerts (fitted on dev alerts)",
            note=f"dev alerts={len(yd)} (positives {int(yd.sum())}); CTI: {feed.meta()}")

    # LLM subsample, stratified so both classes appear
    n = int(r.get("n_alerts", 200))
    rng = np.random.default_rng(ctx.seed)
    pos, neg = A[A.label == 1], A[A.label == 0]
    k_pos = min(len(pos), max(n // 2, int(round(n * len(pos) / max(len(A), 1)))))
    S = pd.concat([pos.sample(min(k_pos, len(pos)), random_state=ctx.seed),
                   neg.sample(min(n - k_pos, len(neg)), random_state=ctx.seed)]).reset_index(drop=True)
    llm = make_llm(r.get("llm"))
    kb = AttackKB(ctx.data_dir) if r.get("rag", True) else None
    fusers = [(f0, None), (f1, None)]
    if llm is not None:
        fusers += [(LLMFuser(llm, name=f"F2 LLM ({llm.name})"), None)]
        if kb is not None:
            fusers += [(LLMFuser(llm, kb=kb, name=f"F3 LLM + ATT&CK RAG ({llm.name})"), None)]
    runs = int(r.get("runs", 5))
    temp = float(r.get("temperature", 0.7))
    tab, rel, raw = [], [], []
    prev_path = ctx.out / "rq2" / "raw" / "rq2_llm_runs.csv.gz"
    prev = pd.read_csv(prev_path) if prev_path.exists() and r.get("reuse_llm_runs", True) else None
    for f, _ in fusers:
        is_llm = isinstance(f, LLMFuser)
        P, D = [], []
        for k in range(runs if is_llm else 1):
            cached = None
            if is_llm and prev is not None:
                cached = prev[(prev.fuser == f.name) & (prev.run == k)].sort_values("item")
                if len(cached) != len(S) or (cached.label.values != S.label.values).any():
                    cached = None
            if cached is not None:      # identical items: reuse the stored LLM responses
                log(f"RQ2 {f.name} run {k} (reusing stored responses)")
                f.last = cached[["reputation_score", "action", "threat_summary", "parsed"]].to_dict("records")
                p = cached.reputation_score.values / 100.0
            else:
                log(f"RQ2 {f.name} run {k}")
                p = f.score(S.det.values, S.cti.values, S.crit.values, S.text.tolist(), seed=k, temperature=temp)
            P.append(p)
            if is_llm:
                D.append([x["action"] for x in f.last])
                for i, x in enumerate(f.last):
                    raw.append({"fuser": f.name, "run": k, "item": i, "label": int(S.label[i]), **x})
            else:
                D.append(np.where(p >= 0.85, "BLOCK", "MONITOR"))
        P = np.array(P)
        pm = P.mean(0)
        y = S.label.values
        row = {"Fuser": f.name, "n": len(y), "AUPRC": M.auprc(y, pm), "nDCG@20": M.ndcg_at_k(y, pm, 20),
               "ECE": M.ece(y, pm), "Brier": M.brier(y, pm),
               "Score SD": float(P.std(0).mean()) if is_llm else 0.0,
               "Fleiss κ": M.fleiss_kappa(np.array(D).T) if is_llm else 1.0}
        if is_llm:
            row["parse rate"] = float(np.mean([bool(x["parsed"]) for x in raw if x["fuser"] == f.name]))
            row["distinct scores"] = int(len(np.unique(P)))
            lo, hi = M.bootstrap_ci(M.auprc, y, pm, n=300, seed=ctx.seed)
            row["AUPRC 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
        tab.append(row)
        for b, conf, freq, cnt in M.reliability_curve(y, pm):
            rel.append({"fuser": f.name, "bin": b, "confidence": conf, "observed": freq, "count": cnt})
    w.table("rq2", "tab_rq2", pd.DataFrame(tab), paper_label="tab:rq2",
            caption="RQ2 risk fusion (LLM subsample; LLM scores averaged over runs)",
            note=f"runs={runs}, temperature={temp}, CTI={feed.meta()}")
    if raw:
        rawdf = pd.DataFrame(raw)
        w.raw("rq2", "rq2_llm_runs", rawdf)
        # annotation sheet: first run of the first LLM fuser
        first = rawdf[(rawdf.run == 0) & (rawdf.fuser == rawdf.fuser.iloc[0])].head(int(r.get("n_annotation", 200)))
        sheet = pd.DataFrame({"item": first.item, "log": [S.text[i] for i in first.item],
                              "asset": [S.asset[i] for i in first.item], "summary": first.threat_summary,
                              "ip_in_summary_correct_auto": [_ip_ok(s, S.text[i]) for s, i in zip(first.threat_summary, first.item)],
                              "annotator1_grounded(0/1)": "", "annotator1_ip_asset_correct(0/1)": "",
                              "annotator2_grounded(0/1)": "", "annotator2_ip_asset_correct(0/1)": ""})
        p = w._sub("rq2") / "annotation_sheet.csv"
        sheet.to_csv(p, index=False)
        w._record("annotation_sheet", None, [p], "fill annotator columns, then run rq2_annotation_kappa.py")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rel = pd.DataFrame(rel)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    for name, g in rel.groupby("fuser", sort=False):
        ax.plot(g.confidence, g.observed, marker="o", ms=3, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted risk (confidence)", ylabel="Observed frequency")
    ax.grid(alpha=0.3); ax.legend(fontsize=6)
    w.figure("rq2", "fig_reliability", fig, data=rel, paper_label="fig:reliability")


def _ip_ok(summary: str, log_line: str):
    ips = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", str(summary))
    if not ips:
        return "no-ip"
    return int(all(ip in log_line for ip in ips))


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
