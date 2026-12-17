"""Cyber-threat-intelligence look-ups with an on-disk cache (Sec. 4.4: CTI
responses are cached at experiment time so that runs are reproducible).

AbuseIPDB is queried when ``ABUSEIPDB_API_KEY`` is set. The benchmark data are
mostly RFC1918 / testbed addresses that no real feed knows, so the experiments
use ``SimulatedFeed``: a documented noise model with coverage and false-positive
parameters (reported in every output's metadata).
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CTICache:
    path: Path
    _d: dict = field(default_factory=dict)

    def __post_init__(self):
        self.path = Path(self.path)
        if self.path.exists():
            self._d = json.loads(self.path.read_text())

    def get(self, key):
        return self._d.get(key)

    def put(self, key, val):
        self._d[key] = val
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._d))


@dataclass
class AbuseIPDBFeed:
    cache: CTICache
    name: str = "abuseipdb"

    def score(self, ip: str) -> float:
        hit = self.cache.get(f"{self.name}:{ip}")
        if hit is not None:
            return float(hit)
        key = os.getenv("ABUSEIPDB_API_KEY")
        s = 0.0
        if key and not ipaddress.ip_address(ip).is_private:
            req = urllib.request.Request(f"https://api.abuseipdb.com/api/v2/check?ipAddress={ip}&maxAgeInDays=90",
                                         headers={"Key": key, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                s = float(json.loads(r.read())["data"]["abuseConfidenceScore"])
        self.cache.put(f"{self.name}:{ip}", s)
        return s


@dataclass
class SimulatedFeed:
    """score(ip) for a known-malicious ip: with prob ``coverage`` ~ U(60,100), else ~ U(0,10).
    For benign ips: with prob ``fp_rate`` ~ U(40,90), else ~ U(0,10). Deterministic per ip+seed."""
    malicious: set = field(default_factory=set)
    coverage: float = 0.6
    fp_rate: float = 0.03
    seed: int = 0
    name: str = "simulated"

    def _u(self, ip: str, salt: str) -> float:
        h = hashlib.sha256(f"{self.seed}:{salt}:{ip}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2 ** 64

    def score(self, ip: str | None) -> float:
        if not ip:
            return 0.0
        hit = self._u(ip, "hit") < (self.coverage if ip in self.malicious else self.fp_rate)
        lo, hi = ((60, 100) if ip in self.malicious else (40, 90)) if hit else (0, 10)
        return lo + (hi - lo) * self._u(ip, "val")

    def meta(self) -> dict:
        return {"feed": self.name, "coverage": self.coverage, "fp_rate": self.fp_rate, "seed": self.seed}


@dataclass
class MultiFeed:
    feeds: list

    def score(self, ip):
        return max(f.score(ip) for f in self.feeds) if self.feeds else 0.0

    def n_hits(self, ip, th: float = 50) -> int:
        return sum(f.score(ip) >= th for f in self.feeds)
