"""RQ3: autonomy vs. safety. Replays mixed benign/attack streams (built from real
benchmark lines) through KAKASHI at L0-L4 and through Kakashi-v0, sweeping detector
and reputation thresholds and the analyst model.

Writes under results/<profile>/rq3/:
  tab_rq3_sweep      every configuration x seed (raw outcome metrics)
  fig_pareto         fig:pareto  median TTC vs false-block rate, one point per configuration
  tab_rq3            tab:rq3     per level at the knee operating point + policy-rule ablations
  tab_rq3_v0         the original prototype (auto-shield off/on) on the same streams
  tab_rq3_analyst    L1/L2 sensitivity to analyst latency and error
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from common import Ctx, log, parse_args
from kakashi.agent import AgentConfig, Environment, KakashiAgent, QuarantinedReader, RulePlanner, ToolRegistry
from kakashi.analyst import AnalystModel
from kakashi.cti import SimulatedFeed
from kakashi.firewall import Firewall
from kakashi.fusion import LogRegFuser
from kakashi.legacy_v0 import KakashiV0
from kakashi.policy import Policy
from kakashi.sim import Topology, build_stream, replay_kakashi, replay_v0

RULES = ["protected_assets", "blast_radius", "ttl", "corroboration"]


def fit_fuser(pool, scores, cfg, seed, topo):
    ev, meta = build_stream(pool, scores, horizon_s=3600, n_campaigns=6, benign_rate_hz=cfg["benign_rate_hz"],
                            topo=topo, seed=seed + 1000)
    feed = SimulatedFeed(malicious={c["ip"] for c in meta["campaigns"].values()}, seed=seed + 1000)
    assets = topo.assets()
    al = [e for e in ev if e.meta["det"] >= 0.5] or ev
    return LogRegFuser().fit([e.meta["det"] for e in al], [feed.score(e.src_ip) for e in al],
                             [assets.get(e.src_ip, ("", "LOW"))[1] for e in al], [e.label for e in al])


def run_kakashi(events, meta, level, det_th, rep_th, fuser, cti, analyst, rules_off=()):
    topo = meta["topology"]
    rules = {r: (r not in rules_off) for r in RULES + ["rate_limit"]}
    policy = Policy(protected_cidrs=topo.protected_cidrs, rules_on=rules)
    env = Environment(cti=cti, assets=topo.assets(),
                      health_check=(lambda tgt, t: policy.is_protected(tgt)) if "protected_assets" not in rules_off else None)
    tools = ToolRegistry(env, QuarantinedReader(None), quarantine=True)
    agent = KakashiAgent(RulePlanner(fuser, det_th, rep_th), tools, Firewall(), policy,
                         AgentConfig(level=level, use_policy=level == 3, verify=level == 3))
    ttl_h = None if "ttl" in rules_off else 3600.0
    return replay_kakashi(events, meta, agent, analyst, cti=cti, ttl_for_human=ttl_h if level <= 3 else None)


def knee(df: pd.DataFrame) -> pd.Series:
    """Operating point closest to the utopia point in normalised (log TTC, FBR) space."""
    x = np.log10(df.ttc_median_censored_s.clip(lower=1))
    y = df.fbr_per_1e4
    nx = (x - x.min()) / (x.max() - x.min() + 1e-9)
    ny = (y - y.min()) / (y.max() - y.min() + 1e-9)
    return df.loc[(nx ** 2 + ny ** 2).idxmin()]


def pareto_front(pts: np.ndarray) -> np.ndarray:
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    front, best = [], np.inf
    for i in order:
        if pts[i, 1] < best:
            front.append(i)
            best = pts[i, 1]
    return np.array(front)


_G: dict = {}


def _stream(seed):
    c, pool, scores, topo = _G["c"], _G["pool"], _G["scores"], _G["topo"]
    events, meta = build_stream(pool, scores, horizon_s=float(c["horizon_h"]) * 3600, n_campaigns=int(c["n_campaigns"]),
                                benign_rate_hz=float(c["benign_rate_hz"]), topo=topo, seed=seed)
    feed = SimulatedFeed(malicious={cc["ip"] for cc in meta["campaigns"].values()}, seed=seed)
    fuser = fit_fuser(pool, scores, c, seed, topo)
    return events, meta, feed, fuser


def _phase1(seed):
    """Threshold sweep at the base analyst for every level, and Kakashi-v0, on one stream."""
    c = _G["c"]
    km, ke = c.get("knee_analyst", [10, 0.05])
    events, meta, feed, fuser = _stream(seed)
    topo = meta["topology"]
    rows, v0rows = [], []
    log(f"RQ3 seed {seed}: {len(events)} events, {len(meta['campaigns'])} campaigns")
    res = run_kakashi(events, meta, 0, 0.9, 0.85, fuser, feed.score, AnalystModel(km * 60, error=ke, seed=seed))
    rows.append({"seed": seed, "level": "L0", "det_th": np.nan, "rep_th": np.nan, "analyst_min": km,
                 "analyst_err": ke, "ablation": "", **res.summary})
    full_grid = c.get("analyst_sweep", "grid") == "grid"
    for level in c["levels"]:
        grid = itertools.product(c["det_thresholds"], c["rep_thresholds"],
                                 c["analyst_medians_min"] if (level <= 2 and full_grid) else [km],
                                 c["analyst_errors"] if (level <= 2 and full_grid) else [ke])
        for dt, rt, am, ae in grid:
            res = run_kakashi(events, meta, level, dt, rt, fuser, feed.score, AnalystModel(am * 60, error=ae, seed=seed))
            rows.append({"seed": seed, "level": f"L{level}", "det_th": dt, "rep_th": rt, "analyst_min": am,
                         "analyst_err": ae, "ablation": "", **res.summary})
        log(f"  seed {seed} L{level} done")
    text_score = {e.message: e.meta["det"] for e in events}
    for auto in (False, True):
        for dt, rt in itertools.product(c["det_thresholds"], c["rep_thresholds"]):
            v0 = KakashiV0(detector=lambda t: text_score.get(t, 0.0), cti=feed.score, fuser=None, firewall=Firewall(),
                           autonomous=auto, ml_threshold=int(dt * 100), reputation_threshold=int(rt * 100),
                           assets=topo.assets())
            res = replay_v0(events, meta, v0, AnalystModel(km * 60, error=ke, seed=seed))
            v0rows.append({"seed": seed, "system": f"v0 auto-shield {'on' if auto else 'off'}", "det_th": dt,
                           "rep_th": rt, **res.summary})
    return rows, v0rows


def _phase2(args):
    """Policy-rule ablations at the L3 knee; analyst sensitivity at the L1/L2 knees."""
    seed, k3, knees12 = args
    c = _G["c"]
    km, ke = c.get("knee_analyst", [10, 0.05])
    events, meta, feed, fuser = _stream(seed)
    rows = []
    for rule in RULES:
        res = run_kakashi(events, meta, 3, k3[0], k3[1], fuser, feed.score,
                          AnalystModel(km * 60, error=ke, seed=seed), rules_off=(rule,))
        rows.append({"seed": seed, "level": "L3", "det_th": k3[0], "rep_th": k3[1], "analyst_min": km,
                     "analyst_err": ke, "ablation": f"- {rule.replace('_', ' ')}", **res.summary})
    if c.get("analyst_sweep", "grid") == "knee":
        for lv, (dt, rt) in knees12.items():
            for am, ae in itertools.product(c["analyst_medians_min"], c["analyst_errors"]):
                if am == km and ae == ke:
                    continue
                res = run_kakashi(events, meta, lv, dt, rt, fuser, feed.score, AnalystModel(am * 60, error=ae, seed=seed))
                rows.append({"seed": seed, "level": f"L{lv}", "det_th": dt, "rep_th": rt, "analyst_min": am,
                             "analyst_err": ae, "ablation": "", **res.summary})
    log(f"  seed {seed} phase 2 done")
    return rows


def main(ctx: Ctx):
    import multiprocessing as mp
    c = ctx.cfg["rq3"]
    dev, test, s_dev, s_test, _ = ctx.scores(c["dataset"], c["detector"], 0)
    _G.update(c=c, pool=test, scores=s_test, topo=Topology())   # only held-out lines enter the stream
    km, ke = c.get("knee_analyst", [10, 0.05])
    nproc = int(c.get("processes", 1))
    with mp.get_context("fork").Pool(nproc) as pool_:
        out = pool_.map(_phase1, list(c["seeds"]))
    rows = [r for o in out for r in o[0]]
    v0rows = [r for o in out for r in o[1]]
    keys0 = ["level", "det_th", "rep_th", "analyst_min", "analyst_err", "ablation"]
    agg0 = pd.DataFrame(rows).groupby(keys0, dropna=False).mean(numeric_only=True).reset_index()
    base0 = agg0[(agg0.ablation == "") & (agg0.analyst_min == km) & (agg0.analyst_err == ke)]
    k = knee(base0[base0.level == "L3"])
    knees12 = {}
    for lv in (1, 2):
        g = base0[base0.level == f"L{lv}"]
        if len(g):
            kk = knee(g)
            knees12[lv] = (float(kk.det_th), float(kk.rep_th))
    with mp.get_context("fork").Pool(nproc) as pool_:
        out2 = pool_.map(_phase2, [(sd, (float(k.det_th), float(k.rep_th)), knees12) for sd in c["seeds"]])
    rows += [r for o in out2 for r in o]
    df = pd.DataFrame(rows)
    w = ctx.writer
    w.table("rq3", "tab_rq3_sweep", df, caption="RQ3 all configurations", float_fmt="{:.3f}")
    v0df = pd.DataFrame(v0rows)
    w.table("rq3", "tab_rq3_v0", v0df.groupby(["system", "det_th", "rep_th"]).mean(numeric_only=True).reset_index()
            .drop(columns=["seed"]), caption="Kakashi-v0 on the same streams (mean over seeds)")

    # aggregate over seeds
    keys = ["level", "det_th", "rep_th", "analyst_min", "analyst_err", "ablation"]
    agg = df.groupby(keys, dropna=False).mean(numeric_only=True).reset_index()
    base = agg[agg.ablation == ""]
    main_rows = []
    for lv in ["L0"] + [f"L{l}" for l in c["levels"]]:
        g = base[base.level == lv]
        if lv in ("L1", "L2"):
            g = g[(g.analyst_min == km) & (g.analyst_err == ke)]
        if g.empty:
            continue
        kk = knee(g) if lv != "L0" else g.iloc[0]
        main_rows.append(kk)
    for _, rr in agg[agg.ablation != ""].iterrows():
        main_rows.append(rr)
    tab = pd.DataFrame(main_rows)
    out = pd.DataFrame({
        "Level": [f"{a} {b}".strip() for a, b in zip(tab.level, tab.ablation)],
        "det τ / rep τ": [("--" if np.isnan(a) else f"{a:.2f} / {b:.2f}") for a, b in zip(tab.det_th, tab.rep_th)],
        "TTC median (s)": tab.ttc_median_s, "Contained": tab.contained_frac, "Leakage (events)": tab.leakage_mean,
        "FBR /1e4": tab.fbr_per_1e4, "Benign-blocked min": tab.benign_blocked_min,
        "Protected-blocked min": tab.protected_blocked_min, "Escalations/h": tab.escalations_per_h})
    w.table("rq3", "tab_rq3", out, paper_label="tab:rq3", float_fmt="{:.2f}",
            caption="RQ3 outcomes per autonomy level at the knee operating point (mean over seeds)",
            note=f"L1/L2 analyst: median {km} min, error {ke}. TTC median over contained campaigns.")
    an = base[base.level.isin(["L1", "L2"])].groupby(["level", "analyst_min", "analyst_err"]).agg(
        ttc_median_s=("ttc_median_s", "median"), contained_frac=("contained_frac", "mean"),
        fbr_per_1e4=("fbr_per_1e4", "mean"), escalations_per_h=("escalations_per_h", "mean")).reset_index()
    w.table("rq3", "tab_rq3_analyst", an, paper_label="fig:analyst", caption="RQ3 analyst-model sensitivity at the L1/L2 knee thresholds"
            if c.get("analyst_sweep", "grid") == "knee" else "RQ3 analyst-model sensitivity (median over thresholds)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sty = {"L4": ("o", "tab:red", "L4 (no policy)"), "L3": ("s", "tab:blue", "L3 (policy P)"),
           "L2": ("^", "tab:green", "L2 (HITL)"), "L1": ("D", "gray", "L1")}
    pts = []
    for lv, (mk, col, lab) in sty.items():
        g = base[(base.level == lv) & (base.analyst_min == km) & (base.analyst_err == ke)]
        if g.empty:
            continue
        ax.scatter(g.ttc_median_censored_s.clip(lower=1), g.fbr_per_1e4, marker=mk, color=col, label=lab, s=18, alpha=0.8)
        pts += list(zip(g.ttc_median_censored_s.clip(lower=1), g.fbr_per_1e4))
    v0a = v0df.groupby(["system", "det_th", "rep_th"]).mean(numeric_only=True).reset_index()
    for sysname, mk in (("v0 auto-shield on", "x"), ("v0 auto-shield off", "+")):
        g = v0a[v0a.system == sysname]
        ax.scatter(g.ttc_median_censored_s.clip(lower=1), g.fbr_per_1e4, marker=mk, color="k", label=sysname, s=22)
    P = np.array(pts)
    if len(P):
        f = pareto_front(P)
        ax.plot(P[f, 0], P[f, 1], "k--", lw=1, label="Pareto front")
    ax.set_xscale("log"); ax.set_xlabel("Median time-to-contain (s, log; uncontained = horizon)")
    ax.set_ylabel("False blocks per $10^4$ benign events"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    w.figure("rq3", "fig_pareto", fig, data=pd.concat([base.assign(system="kakashi"), v0a]), paper_label="fig:pareto")


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
