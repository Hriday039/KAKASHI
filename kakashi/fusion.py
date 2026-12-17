"""Risk fusion (RQ2). Input z = (s_det, c_CTI, kappa_asset).

F0  original heuristic: mean(det*100, cti, rep) * {1.0,1.2,1.5}; in Kakashi-v0 the
    third term is the LLM reputation, so F0 here uses the two non-LLM signals plus
    criticality, exactly as v0 computes severity when the LLM is unavailable.
F1  logistic regression on z (fit on the dev slice).
F2  LLM synthesis with the original Kakashi-v0 JSON prompt.
F3  F2 + top-3 ATT&CK techniques retrieved for the log text.
All fusers return a risk in [0,1] (LLM 0-100 scores are divided by 100).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CRIT_MULT = {"LOW": 1.0, "MEDIUM": 1.2, "HIGH": 1.5}
CRIT_NUM = {"LOW": 0.0, "MEDIUM": 0.5, "HIGH": 1.0}

V0_SYNTH_PROMPT = """
    You are an expert Threat Intelligence AI and Lead Cybersecurity Engineer. Synthesize this data into a final reputation score, taking into account the target asset's criticality.

    TARGET ASSET:
    - Name: {asset_name}
    - Criticality Tier: {asset_criticality}

    DATA:
    - External CTI Score (AbuseIPDB): {cti_score}/100
    - Local ML Anomaly Confidence: {anomaly_score}%
    - Raw Log: {log_data}
{rag}
    TASK:
    Return a JSON object with EXACTLY these keys:
    "reputation_score": <Integer from 0-100 combining the risks. Escalated if target asset has HIGH/MEDIUM criticality. >80 is highly malicious>,
    "threat_summary": "<A 1-sentence highly technical forensic summary mentioning target asset '{asset_name}'>",
    "action": "<BLOCK or MONITOR>"
    """


def features(det, cti, crit) -> np.ndarray:
    return np.column_stack([np.asarray(det, float), np.asarray(cti, float) / 100.0,
                            [CRIT_NUM.get(c, 0.0) for c in crit]])


@dataclass
class HeuristicFuser:
    name: str = "F0 heuristic (original)"

    def fit(self, *a, **k):
        return self

    def score(self, det, cti, crit, texts=None, **_):
        raw = (np.asarray(det) * 100 + np.asarray(cti)) / 2.0
        return np.minimum(raw * np.array([CRIT_MULT.get(c, 1.0) for c in crit]), 100) / 100.0


@dataclass
class LogRegFuser:
    name: str = "F1 logistic regression"

    def fit(self, det, cti, crit, y):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y)
        self._const = None if len(set(y)) > 1 else float(y.mean())
        if self._const is None:
            self._m = LogisticRegression(max_iter=1000).fit(features(det, cti, crit), y)
        return self

    def score(self, det, cti, crit, texts=None, **_):
        if self._const is not None:
            return np.full(len(det), self._const)
        return self._m.predict_proba(features(det, cti, crit))[:, 1]


@dataclass
class LLMFuser:
    llm: object
    kb: object | None = None          # AttackKB -> F3
    name: str = "F2 LLM"
    last: list = field(default_factory=list)

    def fit(self, *a, **k):
        return self

    def one(self, det: float, cti: float, crit: str, text: str, asset_name: str = "Unknown Asset",
            seed: int | None = None, temperature: float = 0.1) -> dict:
        rag = ""
        if self.kb is not None:
            hits = self.kb.search(text, k=3)
            rag = "\n    RELEVANT MITRE ATT&CK TECHNIQUES:\n" + "\n".join(
                f"    - {h['id']} {h['name']} ({', '.join(h['tactics'])}): {h['description'][:200]}" for h in hits) + "\n"
        prompt = V0_SYNTH_PROMPT.format(asset_name=asset_name, asset_criticality=crit, cti_score=int(round(cti)),
                                        anomaly_score=round(det * 100, 2), log_data=text[:1500], rag=rag)
        msgs = [{"role": "system", "content": "You are a cybersecurity AI. Output valid JSON only."},
                {"role": "user", "content": prompt}]
        try:
            d = self.llm.chat_json(msgs, temperature=temperature, max_tokens=200, seed=seed)
        except Exception as e:  # mirror v0: failure -> CTI score, MONITOR
            d = {"error": str(e)}
        rep = d.get("reputation_score", cti)
        try:
            rep = float(rep)
        except (TypeError, ValueError):
            rep = float(cti)
        act = str(d.get("action", "MONITOR")).upper()
        return {"reputation_score": float(np.clip(rep, 0, 100)), "action": "BLOCK" if "BLOCK" in act else "MONITOR",
                "threat_summary": str(d.get("threat_summary", "")), "parsed": "reputation_score" in d}

    def score(self, det, cti, crit, texts, seed: int | None = None, temperature: float = 0.1, **_):
        self.last = [self.one(d, c, k, t, seed=seed, temperature=temperature) for d, c, k, t in zip(det, cti, crit, texts)]
        return np.array([r["reputation_score"] / 100.0 for r in self.last])
