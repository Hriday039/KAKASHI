"""Sampling, template de-duplication and time-ordered dev/test splits (Sec. 4.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..drain import Drain


def add_templates(df: pd.DataFrame) -> pd.DataFrame:
    d = Drain()
    df = df.copy()
    df["template_id"] = d.fit(df["text"].tolist())
    df["template"] = [d.template(c) for c in df["template_id"]]
    return df


def natural_sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Stratified random sample at natural prevalence, returned in time order."""
    if len(df) <= n:
        return df.sort_values("ts", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    pos, neg = df[df.label == 1], df[df.label == 0]
    k_pos = max(1, int(round(n * len(pos) / len(df)))) if len(pos) else 0
    take = pd.concat([pos.sample(min(k_pos, len(pos)), random_state=int(rng.integers(1 << 31))),
                      neg.sample(min(n - k_pos, len(neg)), random_state=int(rng.integers(1 << 31)))])
    return take.sort_values("ts", kind="stable").reset_index(drop=True)


def balanced_sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    pos, neg = df[df.label == 1], df[df.label == 0]
    k = min(n // 2, len(pos), len(neg))
    take = pd.concat([pos.sample(k, random_state=seed), neg.sample(k, random_state=seed + 1)])
    return take.sort_values("ts", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, n_dev: int = 300, min_pos_dev: int = 5):
    """First ``n_dev`` events (time order) form the dev slice used for threshold tuning
    and LR fitting; everything after is test. If the dev slice has too few positives we
    extend it until it has ``min_pos_dev`` of them (still time-ordered, never shuffled)."""
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    cut = n_dev
    need = min(min_pos_dev, int(df.label.sum()) // 3)
    if need > 0:
        cum = df.label.cumsum().values
        while cut < len(df) // 2 and cum[cut - 1] < need:
            cut += 50
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def dedup_by_template(df: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse to one row per (template, label) using the mean score."""
    g = pd.DataFrame({"t": df["template_id"].values, "y": df["label"].values, "s": scores})
    agg = g.groupby(["t", "y"], as_index=False)["s"].mean()
    return agg["y"].values, agg["s"].values
