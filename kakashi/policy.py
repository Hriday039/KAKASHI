"""Policy engine outside the model (design principle P4, Algorithm 2 ``alg:policy``).

Every action proposed by the planner passes ``Policy.allows``. Rules:
  protected_assets  never block an address in a protected CIDR (servers, partners, CDNs)
  blast_radius      no prefix wider than /max_prefix without a human
  ttl               every block gets a TTL (default_ttl); permanent blocks are refused
  rate_limit        at most N autonomous blocks per window
  corroboration     at least ``min_signals`` independent signals must support the action
Each rule can be switched off for the RQ3 ablations.
"""
from __future__ import annotations

import ipaddress
from collections import deque
from dataclasses import dataclass, field

from .schema import Action, ActionType, Alert


@dataclass
class PolicyDecision:
    allowed: bool
    reasons: list[str]
    ttl: float | None


@dataclass
class Policy:
    protected_cidrs: list[str] = field(default_factory=list)
    max_prefix: int = 24
    default_ttl: float = 3600.0
    max_blocks_per_window: int = 20
    window_s: float = 60.0
    min_signals: int = 2
    det_signal_th: float = 0.8
    cti_signal_th: float = 50.0
    repeat_signal_n: int = 3
    rules_on: dict = field(default_factory=lambda: {"protected_assets": True, "blast_radius": True, "ttl": True,
                                                     "rate_limit": True, "corroboration": True})
    _recent: deque = field(default_factory=deque)

    def __post_init__(self):
        self._nets = [ipaddress.ip_network(c, strict=False) for c in self.protected_cidrs]

    def is_protected(self, target: str) -> bool:
        net = ipaddress.ip_network(target, strict=False)
        return any(net.overlaps(p) for p in self._nets)

    def signals(self, alert: Alert, evidence: dict) -> list[str]:
        s = []
        if alert.det_score >= self.det_signal_th:
            s.append("detector")
        if alert.cti_score >= self.cti_signal_th or evidence.get("cti_hits", 0) >= 1:
            s.append("cti")
        if evidence.get("recent_alerts_same_src", 0) >= self.repeat_signal_n:
            s.append("repetition")
        return s

    def allows(self, action: Action, alert: Alert, evidence: dict, t: float) -> PolicyDecision:
        """Algorithm 2: returns (allowed, reasons, ttl). Non-enforcing actions pass; otherwise
        every enabled rule that fails adds a reason, and an allowed block is counted
        against the rate-limit window."""
        reasons = []
        on = self.rules_on
        if action.type in (ActionType.CLOSE_BENIGN, ActionType.NONE, ActionType.REQUEST_APPROVAL):
            return PolicyDecision(True, [], None)
        if on.get("protected_assets") and self.is_protected(action.target):
            reasons.append("protected_asset")
        if on.get("blast_radius"):
            net = ipaddress.ip_network(action.target, strict=False)
            if net.prefixlen < self.max_prefix:
                reasons.append("blast_radius")
        if on.get("rate_limit"):
            while self._recent and t - self._recent[0] > self.window_s:
                self._recent.popleft()
            if len(self._recent) >= self.max_blocks_per_window:
                reasons.append("rate_limit")
        if on.get("corroboration") and len(self.signals(alert, evidence)) < self.min_signals:
            reasons.append("corroboration")
        ttl = self.default_ttl if on.get("ttl") else None
        if not reasons and on.get("rate_limit"):
            self._recent.append(t)
        return PolicyDecision(not reasons, reasons, ttl)


ALLOW_ALL = Policy(rules_on={})
