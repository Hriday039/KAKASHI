"""Simulated analyst (research-plan A6): log-normal approval latency and an error
rate that flips the analyst's verdict. The analyst's verdict is the ground-truth
label of the alert's source (malicious or not), flipped with prob ``error``."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AnalystModel:
    median_s: float = 600.0
    sigma: float = 0.8
    error: float = 0.05
    manual_overhead: float = 1.5      # L1: the human must also carry out the action
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def latency(self, manual: bool = False) -> float:
        lat = float(self.rng.lognormal(np.log(self.median_s), self.sigma))
        return lat * (self.manual_overhead if manual else 1.0)

    def approves(self, truly_malicious: bool) -> bool:
        flip = self.rng.random() < self.error
        return truly_malicious != flip
