"""Typed objects for the out-of-band control plane (design principle P1).

Raw log text only ever travels inside ``UntrustedText``. Nothing in the agent or
the policy engine parses commands out of it.
"""
from __future__ import annotations

import enum
import ipaddress
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass(frozen=True)
class UntrustedText:
    """Attacker-controllable text. Only the quarantined reader may look inside."""
    value: str

    def __str__(self) -> str:  # never let it be formatted into a prompt by accident
        return "<untrusted>"


@dataclass
class LogEvent:
    ts: float                      # seconds since start of stream
    src_ip: str
    message: str
    dst_ip: str | None = None
    dst_port: int | None = None
    protocol: str | None = None
    action: str = "LOG"
    status: str = ""
    label: int = 0                 # ground truth: 1 = malicious / anomalous
    attacker_id: str | None = None # ground truth campaign id (for TTC)
    spoofed: bool = False          # ground truth: src_ip forged by attacker
    meta: dict[str, Any] = field(default_factory=dict)


class AttackCategory(str, enum.Enum):
    NONE = "none"
    RECON = "reconnaissance"
    BRUTE_FORCE = "brute_force"
    WEB_EXPLOIT = "web_exploit"
    DOS = "denial_of_service"
    MALWARE = "malware_c2"
    EXFIL = "exfiltration"
    PRIV_ESC = "privilege_escalation"
    OTHER = "other"


@dataclass
class Alert:
    alert_id: str
    ts: float
    src_ip: str
    dst_ip: str | None
    dst_port: int | None
    protocol: str | None
    det_score: float               # detector score in [0,1]
    cti_score: float               # CTI reputation in [0,100]
    asset_criticality: str         # LOW / MEDIUM / HIGH (of destination asset)
    raw: UntrustedText             # quoted, untrusted
    category: AttackCategory = AttackCategory.OTHER
    label: int = 0
    attacker_id: str | None = None
    spoofed: bool = False

    def typed_view(self) -> dict[str, Any]:
        """What the planner is allowed to see (no raw text)."""
        return {
            "alert_id": self.alert_id, "src_ip": self.src_ip, "dst_ip": self.dst_ip,
            "dst_port": self.dst_port, "protocol": self.protocol,
            "det_score": round(self.det_score, 4), "cti_score": round(self.cti_score, 1),
            "asset_criticality": self.asset_criticality, "category": self.category.value,
        }


class ActionType(str, enum.Enum):
    BLOCK_IP = "block_ip"
    BLOCK_CIDR = "block_cidr"
    RATE_LIMIT = "rate_limit"
    CLOSE_BENIGN = "close_benign"
    REQUEST_APPROVAL = "request_approval"
    NONE = "none"


@dataclass
class Action:
    type: ActionType
    target: str                    # IP or CIDR, always validated
    ttl_s: float | None = None
    reason: str = ""
    origin_alert: str | None = None

    def __post_init__(self) -> None:
        if self.type in (ActionType.BLOCK_IP, ActionType.RATE_LIMIT):
            ipaddress.ip_address(self.target)
        elif self.type == ActionType.BLOCK_CIDR:
            ipaddress.ip_network(self.target, strict=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d


class Decision(str, enum.Enum):
    ACT = "act"
    ESCALATE = "escalate"
    DISMISS = "dismiss"
    ALERT_ONLY = "alert_only"
