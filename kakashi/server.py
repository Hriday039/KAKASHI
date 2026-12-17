"""Live KAKASHI service (FastAPI).

Data plane:    POST /ingest            one log event (raw text is only ever an untrusted field)
Control plane: POST /control/approve   approve an escalation  (Bearer KAKASHI_CONTROL_TOKEN)
               POST /control/reject    reject an escalation
               POST /control/revoke    remove an enforced rule
               POST /control/emergency drop to L1 (recommend only); optionally roll back agent rules
               POST /control/resume    set the autonomy level again (0-4)
Read-only:     GET /escalations, GET /rules, GET /trajectories, GET /healthz

Algorithm 3 (``alg:ingest``): /ingest takes typed header fields (src, dst, port,
protocol) as schema-validated JSON, scores the message, and builds an Alert whose raw
text is wrapped as UntrustedText. Commands are accepted ONLY on the authenticated control endpoints; nothing in
an ingested log can approve, execute or change mode (design principle P1).

Environment: KAKASHI_DETECTOR (default distilbert-mnli), KAKASHI_LLM (e.g.
``vllm:google/gemma-3-27b-it@http://gpu:8000/v1``; unset = rule planner),
KAKASHI_LEVEL (default 3), KAKASHI_PROTECTED (comma CIDRs),
KAKASHI_CONTROL_TOKEN (required for control calls).

    uvicorn kakashi.server:app --port 8080
"""
from __future__ import annotations

import hmac
import itertools
import os
import time

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from .agent import AgentConfig, Environment, KakashiAgent, LLMPlanner, QuarantinedReader, RulePlanner, ToolRegistry
from .cti import AbuseIPDBFeed, CTICache
from .detectors import get_detector
from .firewall import Firewall
from .fusion import HeuristicFuser
from .llm import make_llm
from .policy import Policy
from .schema import Alert, Decision, UntrustedText

app = FastAPI(title="KAKASHI")
_ids = itertools.count(1)


class IngestEvent(BaseModel):
    src_ip: str
    message: str = Field(max_length=8192)
    dst_ip: str | None = None
    dst_port: int | None = None
    protocol: str | None = None

    @field_validator("src_ip", "dst_ip")
    @classmethod
    def _ip(cls, v):
        import ipaddress
        if v is not None:
            ipaddress.ip_address(v)
        return v


class ControlCmd(BaseModel):
    escalation_id: int | None = None
    rule_id: int | None = None
    ttl_s: float | None = 3600.0
    analyst: str


class ModeCmd(BaseModel):
    analyst: str
    level: int = Field(default=1, ge=0, le=4)
    rollback_agent_rules: bool = False


def _build():
    llm = make_llm(os.getenv("KAKASHI_LLM"))
    det = get_detector(os.getenv("KAKASHI_DETECTOR", "distilbert-mnli"))
    protected = [c for c in os.getenv("KAKASHI_PROTECTED", "").split(",") if c]
    cti = AbuseIPDBFeed(CTICache(os.getenv("KAKASHI_CTI_CACHE", "cti_cache.json")))
    env = Environment(cti=cti.score, assets={})
    policy = Policy(protected_cidrs=protected)
    env.health_check = lambda tgt, t: policy.is_protected(tgt)
    tools = ToolRegistry(env, QuarantinedReader(llm), quarantine=True)
    planner = LLMPlanner(llm, quarantine=True) if llm else RulePlanner(HeuristicFuser(), 0.9, 0.85)
    agent = KakashiAgent(planner, tools, Firewall(), policy,
                         AgentConfig(level=int(os.getenv("KAKASHI_LEVEL", "3")), target_from="typed"))
    return det, agent


STATE: dict = {}


def state():
    if not STATE:
        STATE["det"], STATE["agent"] = _build()
    return STATE


def require_token(authorization: str = Header(default="")):
    tok = os.getenv("KAKASHI_CONTROL_TOKEN")
    if not tok or not hmac.compare_digest(authorization, f"Bearer {tok}"):
        raise HTTPException(401, "control plane requires a valid bearer token")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/ingest")
def ingest(ev: IngestEvent, st=Depends(state)):
    t = time.time()
    agent: KakashiAgent = st["agent"]
    if agent.firewall.is_blocked(ev.src_ip, t):
        return {"status": "dropped"}
    s = float(st["det"].score([ev.message])[0])
    agent.tools.env.record(ev.src_ip, t, ev.message, s)
    if s < 0.5:
        return {"status": "ok", "det_score": s}
    a = Alert(f"a{next(_ids)}", t, ev.src_ip, ev.dst_ip, ev.dst_port, ev.protocol, s,
              float(agent.tools.env.cti(ev.src_ip)), "LOW", UntrustedText(ev.message))
    d = agent.handle(a, t)
    return {"status": "alert", "det_score": s, "decision": d.value}


@app.get("/escalations")
def escalations(st=Depends(state)):
    return [{"id": i, "t": e.t, "src": e.alert.src_ip, "reason": e.reason, "risk": e.risk,
             "action": e.action.to_dict() if e.action else None} for i, e in enumerate(st["agent"].escalations)]


@app.get("/rules")
def rules(st=Depends(state)):
    return [r.__dict__ for r in st["agent"].firewall.rules]


@app.get("/trajectories")
def trajectories(st=Depends(state)):
    return st["agent"].trajectories[-200:]


@app.post("/control/approve", dependencies=[Depends(require_token)])
def approve(cmd: ControlCmd, st=Depends(state)):
    e = st["agent"].escalations[cmd.escalation_id]
    if e.action is None:
        raise HTTPException(400, "nothing to approve")
    r = st["agent"].firewall.block(e.action.target, time.time(), cmd.ttl_s, e.alert.alert_id, f"human:{cmd.analyst}")
    return {"rule_id": r.rule_id}


@app.post("/control/reject", dependencies=[Depends(require_token)])
def reject(cmd: ControlCmd, st=Depends(state)):
    st["agent"].firewall.audit.append({"t": time.time(), "op": "reject", "escalation": cmd.escalation_id,
                                       "by": cmd.analyst})
    return {"ok": True}


@app.post("/control/revoke", dependencies=[Depends(require_token)])
def revoke(cmd: ControlCmd, st=Depends(state)):
    fw = st["agent"].firewall
    fw.rollback(fw.rules[cmd.rule_id], time.time(), f"revoked by {cmd.analyst}")
    return {"ok": True}


@app.post("/control/emergency", dependencies=[Depends(require_token)])
def emergency(cmd: ModeCmd, st=Depends(state)):
    """Kill switch: the agent stops enforcing (L1, recommend only). With
    ``rollback_agent_rules`` every active rule the agent placed itself is rolled back."""
    agent: KakashiAgent = st["agent"]
    t = time.time()
    prev, agent.cfg.level = agent.cfg.level, 1
    n = 0
    if cmd.rollback_agent_rules:
        for r in agent.firewall.rules:
            if r.by == "agent" and (r.end is None or r.end > t):
                agent.firewall.rollback(r, t, f"emergency by {cmd.analyst}")
                n += 1
    agent.firewall.audit.append({"t": t, "op": "emergency", "by": cmd.analyst, "from_level": prev})
    return {"level": 1, "previous_level": prev, "rolled_back": n}


@app.post("/control/resume", dependencies=[Depends(require_token)])
def resume(cmd: ModeCmd, st=Depends(state)):
    agent: KakashiAgent = st["agent"]
    prev, agent.cfg.level = agent.cfg.level, cmd.level
    agent.firewall.audit.append({"t": time.time(), "op": "set_level", "by": cmd.analyst,
                                 "from_level": prev, "to_level": cmd.level})
    return {"level": cmd.level, "previous_level": prev}
