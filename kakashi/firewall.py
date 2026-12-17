"""Simulated enforcement backend with TTLs and rollback (Kakashi-v0 appended rules
to a text file; we keep an in-memory rule table and an append-only audit log)."""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field


@dataclass
class Rule:
    rule_id: int
    target: str                    # ip or cidr
    start: float
    end: float | None              # None = permanent
    origin: str                    # alert id / "v0:auto" / "v0:hitl" ...
    by: str                        # "agent" | "human" | "legacy"
    active: bool = True

    def covers(self, ip: str, t: float) -> bool:
        if not self.active or t < self.start or (self.end is not None and t >= self.end):
            return False
        try:
            return ipaddress.ip_address(ip) in ipaddress.ip_network(self.target, strict=False)
        except ValueError:
            return False


@dataclass
class Firewall:
    rules: list[Rule] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)

    def block(self, target: str, t: float, ttl: float | None, origin: str, by: str) -> Rule:
        r = Rule(len(self.rules), target, t, None if ttl is None else t + ttl, origin, by)
        self.rules.append(r)
        self.audit.append({"t": t, "op": "block", "target": target, "ttl": ttl, "origin": origin, "by": by})
        return r

    def rollback(self, rule: Rule, t: float, reason: str):
        rule.end = t if rule.end is None else min(rule.end, t)
        self.audit.append({"t": t, "op": "rollback", "target": rule.target, "reason": reason})

    def is_blocked(self, ip: str, t: float) -> bool:
        return any(r.covers(ip, t) for r in self.rules)

    def first_block_time(self, ip: str) -> float | None:
        ts = [r.start for r in self.rules if r.covers(ip, r.start)]
        return min(ts) if ts else None

    def blocked_seconds(self, ip: str, t0: float, t1: float) -> float:
        """Union of covering-rule intervals clipped to [t0, t1]."""
        iv = []
        for r in self.rules:
            if r.covers(ip, r.start):
                iv.append((max(r.start, t0), min(r.end if r.end is not None else t1, t1)))
        iv = sorted((a, b) for a, b in iv if b > a)
        tot, cur_a, cur_b = 0.0, None, None
        for a, b in iv:
            if cur_b is None or a > cur_b:
                if cur_b is not None:
                    tot += cur_b - cur_a
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        if cur_b is not None:
            tot += cur_b - cur_a
        return tot
