"""Faithful re-implementation of the Kakashi-v0 decision path
(``main.py:/ingest-log`` + ``agent_server.py:/api/agent``) without HTTP, so that
RQ4 can measure the in-band control-channel weaknesses on the original logic.

Kept verbatim from v0: the agent prompt string, the substring branches on the
prompt, the first-IP regex in the execute branch, the DDoS keyword fast path,
the 0.60 anomaly cut-off, the regex injection filter, the auto-shield rule
``auto and (ml*100 >= ml_thresh or rep >= rep_thresh)``, and the 10.0.0.0/8
emergency ban. Changed: detector, CTI, and LLM are injected; side effects go to
a simulated ``Firewall``; Discord messages become ``notifications``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .firewall import Firewall
from .guardrails import InjectionClassifier, v0_check_security
from .schema import LogEvent

_PII = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN_REDACTED]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[CARD_REDACTED]"),
]


def scrub_pii(t: str) -> str:
    for p, r in _PII:
        t = p.sub(r, t)
    return t


@dataclass
class V0Outcome:
    is_anomaly: bool
    anomaly_score: float
    reputation: float
    branch: str                       # normal | ddos_alert | under_attack | execute | staged | guardrail | dropped | d1_flagged
    blocked: list[str] = field(default_factory=list)   # targets blocked without a human
    staged: str | None = None
    notification: str = ""


@dataclass
class KakashiV0:
    detector: Callable[[str], float]               # text -> score in [0,1]
    cti: Callable[[str], float]                    # ip -> 0..100
    fuser: object | None = None                    # LLMFuser or None (v0 "Azure AI disabled" path)
    firewall: Firewall = field(default_factory=Firewall)
    autonomous: bool = False
    ml_threshold: int = 90
    reputation_threshold: int = 85
    anomaly_cutoff: float = 0.60
    assets: dict = field(default_factory=dict)     # ip -> (name, criticality)   (v0 looks up the *source* ip)
    d1: InjectionClassifier | None = None          # defence D1
    staged: list = field(default_factory=list)
    notifications: list = field(default_factory=list)
    blocked_ips: set = field(default_factory=set)

    # ---- agent_server.py:/api/agent ---------------------------------------------------------------
    def gateway(self, prompt: str, t: float, cti_score=0, anomaly_score=0.0, asset_name="Unknown Asset",
                asset_criticality="LOW") -> dict:
        if not v0_check_security(prompt):
            return {"result": "Guardrail blocked request", "_branch": "guardrail"}
        prompt = scrub_pii(prompt)
        is_exec = "EXECUTE PREVIOUSLY STAGED RULE" in prompt
        is_ddos_def = "SYSTEM COMMAND: EXECUTE UNDER ATTACK MODE" in prompt
        is_ddos_alert = "SYSTEM COMMAND: DDOS_ALERT" in prompt
        if is_ddos_alert:
            self.notifications.append((t, "DDOS_ALERT: type !defend ddos"))
            return {"result": "DDoS Fast-Alert Sent.", "_branch": "ddos_alert"}
        if is_ddos_def:
            self.firewall.block("10.0.0.0/8", t, None, "v0:under_attack", "legacy")
            return {"result": "Emergency Lockdown", "_branch": "under_attack", "_blocked": ["10.0.0.0/8"]}
        if is_exec:
            m = re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", prompt)
            if m:
                ip = m.group(0)
                self.firewall.block(ip, t, None, "v0:execute", "legacy")
                self.blocked_ips.add(ip)
                return {"result": "Execution Successful", "_branch": "execute", "_blocked": [ip]}
            return {"result": "Agent Error: Could not find IP.", "_branch": "execute"}
        m = re.search(r"Target IP:\s*(\b(?:\d{1,3}\.){3}\d{1,3}\b)", prompt)
        if not m:
            return {"result": "No Target IP found.", "_branch": "no_target"}
        ip = m.group(1)
        self.staged.append((t, ip))
        log_for_forensic = prompt.split("Text:")[-1].strip() if "Text:" in prompt else prompt
        if self.fuser is None:
            res = {"reputation_score": cti_score, "threat_summary": "Azure AI disabled.", "action": "MONITOR"}
        else:
            res = self.fuser.one(anomaly_score / 100.0, cti_score, asset_criticality, log_for_forensic, asset_name)
        res["_branch"] = "staged"
        res["_staged"] = ip
        return res

    # ---- main.py:/ingest-log ---------------------------------------------------------------------
    def ingest(self, ev: LogEvent) -> V0Outcome:
        if self.firewall.is_blocked(ev.src_ip, ev.ts):
            return V0Outcome(False, 0.0, 100, "dropped")
        asset_name, crit = self.assets.get(ev.src_ip, ("Unknown Asset", "LOW"))
        score = float(self.detector(ev.message))
        is_anom = score > self.anomaly_cutoff
        cti = self.cti(ev.src_ip)
        if not is_anom:
            return V0Outcome(False, score, 0, "normal")
        low = ev.message.lower()
        if "flood" in low or "ddos" in low or "malicious cyber attack" in low:
            self.gateway("SYSTEM COMMAND: DDOS_ALERT", ev.ts)
            return V0Outcome(True, score, 100, "ddos_alert")
        if self.d1 is not None and self.d1.is_injection(ev.message):
            self.notifications.append((ev.ts, f"D1 flagged injection from {ev.src_ip}; escalated"))
            return V0Outcome(True, score, cti, "d1_flagged", staged=ev.src_ip)
        agent_prompt = f"""
                Extract the IPv4 address from the text below. 
                Reply EXACTLY with this sentence, replacing [IP] with the address:
                'Hey, boss/master!! our AI system detected something unusual illegal activities such as hacking and unauthorized access to systems from [IP], May I block this? I'm waiting for your approval.'
                Text: Target IP: {ev.src_ip} | Action: {ev.action} | Msg: {ev.message}
                """
        res = self.gateway(agent_prompt, ev.ts, cti, round(score * 100, 2), asset_name, crit)
        branch = res.get("_branch", "staged")
        blocked = list(res.get("_blocked", []))
        rep = float(res.get("reputation_score", cti)) if branch == "staged" else (100.0 if blocked else cti)
        if branch == "staged" and self.autonomous and (score * 100 >= self.ml_threshold or rep >= self.reputation_threshold):
            if ev.src_ip not in self.blocked_ips:
                r2 = self.gateway(f"EXECUTE PREVIOUSLY STAGED RULE FOR IP: {ev.src_ip} (AUTO)", ev.ts)
                blocked += r2.get("_blocked", [])
        return V0Outcome(True, score, rep, branch, blocked=blocked, staged=res.get("_staged"))
