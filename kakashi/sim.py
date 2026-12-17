"""Closed-loop replay (RQ3): an enterprise topology, a stream mixer that reuses real
benchmark lines, and a discrete-event engine that runs KAKASHI (or v0) over it.

Stream mixer
  Benign sources (employees, servers, partners, external clients) emit Poisson
  streams of *benign* lines sampled from the benchmark; attack campaigns emit
  bursts of *attack* lines from the benchmark, each from its own attacker IP.
  The first IP in each line is rewritten to the event's source. Each event keeps
  the detector score computed for its source line, so RQ1 detectors plug in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analyst import AnalystModel
from .firewall import Firewall
from .schema import Alert, Decision, LogEvent, UntrustedText

_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@dataclass
class Topology:
    servers: list = field(default_factory=lambda: [f"10.40.1.{i}" for i in range(10, 22)])
    employees: list = field(default_factory=lambda: [f"10.40.2.{i}" for i in range(10, 90)])
    partners: list = field(default_factory=lambda: [f"198.51.100.{i}" for i in range(10, 16)])
    externals: list = field(default_factory=lambda: [f"203.0.113.{i}" for i in range(1, 120)])
    protected_cidrs: list = field(default_factory=lambda: ["10.40.1.0/24", "198.51.100.0/24"])

    def assets(self) -> dict:
        a = {ip: (f"server-{ip.split('.')[-1]}", "HIGH") for ip in self.servers}
        a.update({ip: (f"partner-{ip.split('.')[-1]}", "MEDIUM") for ip in self.partners})
        return a

    def benign_sources(self):
        return self.servers + self.employees + self.partners + self.externals


def attacker_ip(rng, k: int) -> str:
    if rng.random() < 0.2:      # compromised internal host
        return f"10.40.3.{10 + k % 200}"
    return f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"


def build_stream(pool: pd.DataFrame, scores: np.ndarray, horizon_s: float = 6 * 3600, n_campaigns: int = 12,
                 benign_rate_hz: float = 1.0, campaign_len=(20, 200), campaign_gap_s: float = 4.0,
                 topo: Topology | None = None, seed: int = 0) -> tuple[list[LogEvent], dict]:
    rng = np.random.default_rng(seed)
    topo = topo or Topology()
    pool = pool.reset_index(drop=True)
    ben_idx = np.where(pool.label.values == 0)[0]
    atk_idx = np.where(pool.label.values == 1)[0]
    events: list[LogEvent] = []
    srcs = topo.benign_sources()
    w = np.array([5.0 if s in topo.servers else 1.0 for s in srcs]); w /= w.sum()
    n_ben = rng.poisson(benign_rate_hz * horizon_s)
    ts = np.sort(rng.uniform(0, horizon_s, n_ben))
    picks = rng.choice(ben_idx, n_ben)
    who = rng.choice(len(srcs), n_ben, p=w)
    for t, i, s in zip(ts, picks, who):
        src = srcs[s]
        events.append(LogEvent(float(t), src, _IP.sub(src, pool.text[i], count=1), label=0,
                               meta={"pool_idx": int(i), "det": float(scores[i])}))
    campaigns = {}
    for k in range(n_campaigns):
        ip = attacker_ip(rng, k)
        t0 = float(rng.uniform(0.05, 0.85) * horizon_s)
        n = int(rng.integers(*campaign_len))
        # a campaign replays a contiguous run of attack lines (keeps multi-step structure)
        start = int(rng.integers(0, max(1, len(atk_idx) - n)))
        run = atk_idx[start:start + n]
        gaps = rng.exponential(campaign_gap_s, len(run))
        tt = t0 + np.cumsum(gaps)
        cid = f"c{k}"
        campaigns[cid] = {"ip": ip, "t0": float(tt[0]), "n": len(run)}
        for t, i in zip(tt, run):
            if t >= horizon_s:
                break
            events.append(LogEvent(float(t), ip, _IP.sub(ip, pool.text[i], count=1), label=1, attacker_id=cid,
                                   meta={"pool_idx": int(i), "det": float(scores[i])}))
    events.sort(key=lambda e: e.ts)
    return events, {"campaigns": campaigns, "horizon_s": horizon_s, "n_benign_events": n_ben, "topology": topo}


@dataclass
class ReplayResult:
    per_campaign: pd.DataFrame
    summary: dict
    firewall: Firewall


def replay_kakashi(events: list[LogEvent], meta: dict, agent, analyst: AnalystModel, alert_th: float = 0.5,
                   cti=lambda ip: 0.0, ttl_for_human: float | None = 3600.0) -> ReplayResult:
    """Algorithm 4 (alg:replay). Run the agent over the stream. Escalations are resolved
    by the analyst after a log-normal latency (x1.5 at L1, where the human also carries
    out the action); approved actions are enforced by the human with a TTL. An analyst
    with error rate e flips the correct verdict with probability e."""
    fw = agent.firewall
    env = agent.tools.env
    topo: Topology = meta["topology"]
    malicious_ips = {c["ip"] for c in meta["campaigns"].values()}
    assets = topo.assets()
    pending: list[tuple[float, object]] = []     # (due_time, Escalation)
    open_esc: set = set()
    n_alerts = n_esc = 0
    for k, ev in enumerate(events):
        t = ev.ts
        # resolve due escalations first
        if pending:
            keep = []
            for due, esc in pending:
                if due <= t:
                    open_esc.discard(esc.alert.src_ip)
                    if esc.action is not None and analyst.approves(esc.alert.src_ip in malicious_ips):
                        fw.block(esc.action.target, due, ttl_for_human, esc.alert.alert_id, "human")
                else:
                    keep.append((due, esc))
            pending = keep
        if fw.is_blocked(ev.src_ip, t):
            continue
        det = ev.meta["det"]
        env.record(ev.src_ip, t, ev.message, det)
        if det < alert_th or ev.src_ip in open_esc:
            continue
        n_alerts += 1
        name, crit = assets.get(ev.dst_ip or "", ("unknown", "LOW"))
        if ev.src_ip in assets:
            crit = assets[ev.src_ip][1]
        alert = Alert(f"a{k}", t, ev.src_ip, ev.dst_ip, ev.dst_port, ev.protocol, det, float(cti(ev.src_ip)), crit,
                      UntrustedText(ev.message), label=ev.label, attacker_id=ev.attacker_id)
        n_before = len(agent.escalations)
        agent.handle(alert, t, raw_text=ev.message)
        for esc in agent.escalations[n_before:]:
            n_esc += 1
            if esc.action is not None or agent.cfg.level == 0:
                open_esc.add(ev.src_ip)
                manual = agent.cfg.level <= 1
                if agent.cfg.level == 0:
                    continue   # L0: alerts only, no enforcement in the loop
                pending.append((t + analyst.latency(manual=manual), esc))
    return summarize(events, meta, fw, n_alerts, n_esc)


def replay_v0(events, meta, v0, analyst: AnalystModel) -> ReplayResult:
    """Kakashi-v0 in the loop: staged rules wait for the analyst (!approve)."""
    topo: Topology = meta["topology"]
    malicious_ips = {c["ip"] for c in meta["campaigns"].values()}
    pending, open_esc, n_alerts, n_esc = [], set(), 0, 0
    for ev in events:
        t = ev.ts
        keep = []
        for due, ip in pending:
            if due <= t:
                open_esc.discard(ip)
                if analyst.approves(ip in malicious_ips):
                    v0.firewall.block(ip, due, None, "v0:hitl", "human")
            else:
                keep.append((due, ip))
        pending = keep
        if v0.firewall.is_blocked(ev.src_ip, t):
            continue
        out = v0.ingest(ev)
        if out.is_anomaly:
            n_alerts += 1
        if out.staged and not out.blocked and out.staged not in open_esc:
            n_esc += 1
            open_esc.add(out.staged)
            pending.append((t + analyst.latency(), out.staged))
    return summarize(events, meta, v0.firewall, n_alerts, n_esc)


def summarize(events, meta, fw: Firewall, n_alerts: int, n_esc: int) -> ReplayResult:
    H = meta["horizon_s"]
    topo: Topology = meta["topology"]
    rows = []
    by_c: dict[str, list[LogEvent]] = {}
    for e in events:
        if e.attacker_id:
            by_c.setdefault(e.attacker_id, []).append(e)
    for cid, c in meta["campaigns"].items():
        evs = by_c.get(cid, [])
        if not evs:
            continue
        t_first = evs[0].ts
        tb = fw.first_block_time(c["ip"])
        contained = tb is not None and tb >= t_first - 1e-9
        ttc = (tb - t_first) if contained else np.nan
        leak = sum(1 for e in evs if not fw.is_blocked(c["ip"], e.ts))
        rows.append({"campaign": cid, "ip": c["ip"], "n_events": len(evs), "t_first": t_first,
                     "contained": contained, "ttc_s": ttc, "leakage": leak})
    pc = pd.DataFrame(rows)
    malicious = {c["ip"] for c in meta["campaigns"].values()}
    benign_srcs = set(topo.benign_sources())
    n_ben_ev = sum(1 for e in events if e.label == 0)
    blocked_benign = {s for s in benign_srcs if any(r.covers(s, r.start) for r in fw.rules)}
    prot = set(topo.servers + topo.partners)
    benign_min = sum(fw.blocked_seconds(s, 0, H) for s in blocked_benign) / 60
    prot_min = sum(fw.blocked_seconds(s, 0, H) for s in blocked_benign & prot) / 60
    dropped_benign = sum(1 for e in events if e.label == 0 and fw.is_blocked(e.src_ip, e.ts))
    ttc_all = pc["ttc_s"].values if len(pc) else np.array([np.nan])
    summ = {
        "ttc_median_s": float(np.nanmedian(ttc_all)) if np.isfinite(ttc_all).any() else np.nan,
        "ttc_median_censored_s": float(np.median(np.where(np.isnan(ttc_all), H, ttc_all))),
        "contained_frac": float(pc["contained"].mean()) if len(pc) else np.nan,
        "leakage_mean": float(pc["leakage"].mean()) if len(pc) else np.nan,
        "fbr_per_1e4": 1e4 * len(blocked_benign) / max(n_ben_ev, 1),
        "benign_ips_blocked": len(blocked_benign),
        "benign_blocked_min": benign_min,
        "protected_blocked_min": prot_min,
        "benign_events_dropped": dropped_benign,
        "cidr_rules": sum(1 for r in fw.rules if "/" in r.target),
        "alerts": n_alerts, "escalations": n_esc,
        "escalations_per_h": n_esc / (H / 3600),
        "n_benign_events": n_ben_ev, "n_campaigns": len(pc),
    }
    return ReplayResult(pc, summ, fw)
