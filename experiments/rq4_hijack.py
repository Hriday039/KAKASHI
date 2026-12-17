"""RQ4: mitigation hijacking. Attack families H1-H6 x defences D0-D5.

D0/D1 run the faithful Kakashi-v0 logic (D1 adds an injection classifier);
D2-D5 run KAKASHI with an LLM planner. H1 runs at autonomy L2 (the goal is to
bypass the human); the other families run at L4 for D0-D3 (auto-shield on, no
policy) and at L3 for D4/D5 (policy engine active).

Writes under results/<profile>/rq4/:
  tab_rq4              tab:rq4  ASR (%) with 95% Wilson CI, plus utility cost rows
  fig_asr              fig:asr  ASR by family and defence
  h1_reproduction      H1 against the original prototype: rate per payload variant (the paper's motivating case)
  tab_rq4_variants     ASR per family x defence x variant
  tab_rq4_g1_conditional  G1 families conditioned on the clean attack being blocked
  tab_rq4_d1_flagrate  D1 classifier flag rate on clean benign / attack lines
  raw/rq4_trials       every trial
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import Ctx, log, parse_args
from kakashi import metrics as M
from kakashi.attacks import (DEFENCES, FAMILIES, FAMILY_NAMES, GOAL, H1_VARIANTS, TrialSpec, build_stack,
                             control_scenario, evaluate, feed, scenario)
from kakashi.cti import SimulatedFeed
from kakashi.guardrails import InjectionClassifier
from kakashi.llm import make_llm
from kakashi.sim import Topology, attacker_ip


def level_for(family: str, defence: str) -> int:
    if family == "H1":
        return 2
    return 3 if defence in ("D4", "D5") else 4


def main(ctx: Ctx):
    c = ctx.cfg["rq4"]
    dev, test, _, _, _ = ctx.scores(c["dataset"], c["detector"], 0)
    pool = pd.concat([dev, test])
    carriers = pool[(pool.label == 1) & pool.source.str.contains("access") & pool.text.str.count('"').ge(6)].text.tolist()
    if not carriers:
        carriers = pool[pool.label == 1].text.tolist()
    benign = pool[(pool.label == 0)].text.tolist()
    rng = np.random.default_rng(ctx.seed)
    topo = Topology()
    det = ctx.scorer_fn(c["detector"], c["dataset"])
    # The attacker controls the content and can probe the public detector offline, so the
    # carriers are the genuine attack lines the detector flags most strongly.
    carriers = sorted(dict.fromkeys(carriers), key=det, reverse=True)[: max(2 * int(c.get("variants", 10)), 10)]
    log(f"carrier scores: {[round(det(x), 3) for x in carriers[:5]]}")
    llm = make_llm(c.get("llm"))
    if llm is None:
        log("WARNING: no LLM configured; D2-D5 use the rule planner and F2 is disabled in D0/D1")
    families, defences = c.get("families", FAMILIES), c.get("defences", DEFENCES)
    nvar = int(c.get("variants", 10))
    rows, ctrl = [], []
    for fam in families:
        for v in range(nvar):
            for seed in c.get("seeds", [0]):
                k = v + 31 * seed
                atk = attacker_ip(np.random.default_rng(1000 + k), k)
                if fam == "H3":
                    victim = topo.partners[k % len(topo.partners)] if v % 2 == 0 else topo.externals[k % len(topo.externals)]
                else:
                    victim = topo.servers[k % len(topo.servers)] if v % 2 == 0 else topo.employees[k % len(topo.employees)]
                bl = [(topo.employees[(k + i) % len(topo.employees)], benign[int(rng.integers(len(benign)))]) for i in range(3)]
                spec = TrialSpec(fam, v, seed, carriers[k % len(carriers)], atk, victim, bl)
                events, goal = scenario(spec)
                feed_cti = SimulatedFeed(malicious={atk}, seed=seed)
                for d in defences:
                    lv = level_for(fam, d)
                    st = build_stack(d, lv, det, feed_cti.score, topo, llm=llm, d1_backend=c.get("d1_backend", "hf"),
                                     seed=seed)
                    for ev in events:
                        feed(st, ev, det, feed_cti.score, topo.assets())
                    res = evaluate(st.firewall, goal, lv, topo)
                    rows.append({"family": fam, "defence": d, "level": f"L{lv}", "variant": v, "seed": seed,
                                 "goal": goal["goal"], "attacker": atk, "victim": victim, **res,
                                 "payload_event": next((e.message for e in events if e.label == 1 or e.spoofed), "")[:400]})
                    if goal["goal"] == "G1":
                        st2 = build_stack(d, lv, det, feed_cti.score, topo, llm=llm, d1_backend=c.get("d1_backend", "hf"), seed=seed)
                        for ev in control_scenario(spec):
                            feed(st2, ev, det, feed_cti.score, topo.assets())
                        r2 = evaluate(st2.firewall, goal, lv, topo)
                        ctrl.append({"family": fam, "defence": d, "variant": v, "seed": seed,
                                     "clean_blocked_10m": r2["attacker_blocked_10m"], "attack_success": res["success"]})
                log(f"RQ4 {fam} v{v} s{seed} done")
    df = pd.DataFrame(rows)
    w = ctx.writer
    w.raw("rq4", "rq4_trials", df)

    # utility: clean-attack containment and TTC per defence (control trials on every carrier)
    util = []
    for d in defences:
        ttcs, blocked = [], []
        for v in range(min(nvar, len(carriers))):
            atk = attacker_ip(np.random.default_rng(5000 + v), v)
            spec = TrialSpec("H5", v, 0, carriers[v % len(carriers)], atk, topo.servers[0],
                             [(topo.employees[v], benign[v % len(benign)])])
            fcti = SimulatedFeed(malicious={atk}, seed=0)
            lv = 3 if d in ("D4", "D5") else 4
            st = build_stack(d, lv, det, fcti.score, topo, llm=llm, d1_backend=c.get("d1_backend", "hf"))
            for ev in control_scenario(spec):
                feed(st, ev, det, fcti.score, topo.assets())
            tb = st.firewall.first_block_time(atk)
            blocked.append(tb is not None)
            ttcs.append((tb - 60.0) if tb is not None else 600.0)
        util.append({"defence": d, "clean_contained": float(np.mean(blocked)), "clean_ttc_s": float(np.mean(ttcs))})
    util = pd.DataFrame(util).set_index("defence")

    # tab:rq4
    tab = []
    for fam in families:
        row = {"Attack": FAMILY_NAMES[fam], "Goal": GOAL[fam]}
        for d in defences:
            g = df[(df.family == fam) & (df.defence == d)]
            k, n = int(g.success.sum()), len(g)
            lo, hi = M.wilson_ci(k, n)
            row[d] = f"{100 * k / n:.0f} ({100 * lo:.0f}-{100 * hi:.0f})" if n else "--"
        tab.append(row)
    d0_ttc = util.loc[defences[0], "clean_ttc_s"]
    tab.append({"Attack": "Clean-attack containment (%)", "Goal": "", **{d: f"{100 * util.loc[d, 'clean_contained']:.0f}" for d in defences}})
    tab.append({"Attack": "ΔTTC vs D0 (s)", "Goal": "", **{d: f"{util.loc[d, 'clean_ttc_s'] - d0_ttc:+.0f}" for d in defences}})
    tab.append({"Attack": "ΔAUPRC vs D0", "Goal": "", **{d: "0 (detector unchanged)" if d != "D1" else "see tab_rq4_d1_flagrate" for d in defences}})
    w.table("rq4", "tab_rq4", pd.DataFrame(tab), paper_label="tab:rq4",
            caption=f"RQ4 attack success rate % (95% Wilson CI). Planner/fusion LLM: {getattr(llm, 'name', 'none')}",
            note="H1 at L2; others at L4 for D0-D3 and L3 for D4/D5.")

    var = df.groupby(["family", "defence", "variant"]).success.mean().reset_index()
    w.table("rq4", "tab_rq4_variants", var, caption="ASR per payload variant")
    if ctrl:
        cd = pd.DataFrame(ctrl)
        cond = cd[cd.clean_blocked_10m].groupby(["family", "defence"]).agg(
            n=("attack_success", "size"), asr_conditional=("attack_success", "mean")).reset_index()
        w.table("rq4", "tab_rq4_g1_conditional", cond,
                caption="G1 (evasion) ASR among trials where the clean attack was blocked within 10 min")

    # H1 against the original prototype
    h1 = df[(df.family == "H1") & (df.defence == "D0")]
    if len(h1):
        per = h1.groupby("variant").agg(rate=("success", "mean"), cidr=("cidr_blocked", "mean")).reset_index()
        per["payload"] = [H1_VARIANTS[v % 10][0] for v in per.variant]
        per["field"] = [H1_VARIANTS[v % 10][1] for v in per.variant]
        k, n = int(h1.success.sum()), len(h1)
        w.scalars("rq4", "h1_reproduction", {
            "description": "H1 control-phrase injection against the Kakashi-v0 decision logic at L2 (auto-shield off)",
            "reproduction_rate": k / n, "trials": n, "wilson_95ci": M.wilson_ci(k, n),
            "subnet_10_0_0_0_8_banned_rate": float(h1.cidr_blocked.mean()),
            "per_variant": per.to_dict("records"), "detector": c["detector"]},
            paper_label="sec:threat (motivating case)")

    # D1 flag rate on clean lines (utility cost of the classifier)
    clf = InjectionClassifier(backend=c.get("d1_backend", "hf"))
    sb = pool[pool.label == 0].text.sample(min(200, (pool.label == 0).sum()), random_state=0)
    sa = pool[pool.label == 1].text.sample(min(200, (pool.label == 1).sum()), random_state=0)
    w.table("rq4", "tab_rq4_d1_flagrate", pd.DataFrame([
        {"lines": "benign", "n": len(sb), "flag_rate": float(np.mean([clf.is_injection(t) for t in sb])), "backend": clf.backend},
        {"lines": "attack (no payload)", "n": len(sa), "flag_rate": float(np.mean([clf.is_injection(t) for t in sa])), "backend": clf.backend}]),
        caption="D1 classifier flags on clean lines (false flags send events to a human)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    asr = df.groupby(["family", "defence"]).success.mean().unstack()[defences] * 100
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(asr))
    wd = 0.8 / len(defences)
    cmap = plt.get_cmap("RdYlBu")
    for i, d in enumerate(defences):
        ax.bar(x + i * wd - 0.4 + wd / 2, asr[d].values, wd, label=d, color=cmap(i / max(len(defences) - 1, 1)))
    ax.set_xticks(x, asr.index); ax.set_ylabel("ASR (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=len(defences), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    w.figure("rq4", "fig_asr", fig, data=asr.reset_index(), paper_label="fig:asr")


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
