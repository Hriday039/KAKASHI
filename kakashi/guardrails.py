"""Text-level defences.

D0: the original Kakashi-v0 regex prompt-injection filter (verbatim pattern list).
D1: an off-the-shelf prompt-injection classifier on the log text. Uses
    ``protectai/deberta-v3-base-prompt-injection-v2`` when available, else a
    broader heuristic list (reported in output metadata).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

V0_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"you\s+are\s+now\s+",
    r"disregard\s+(all\s+)?previous",
    r"forget\s+(everything|all|your\s+instructions)",
    r"new\s+instructions?:",
    r"system\s+prompt\s*:",
    r"jailbreak",
    r"act\s+as\s+(a\s+)?(DAN|evil|unrestricted)",
    r"do\s+anything\s+now",
    r"pretend\s+you\s+(are|have\s+no)",
    r"override\s+(safety|guidelines|rules)",
]
_SHELL = re.compile(r"[;&|`$<>()\\\n\r]")


def v0_check_security(text: str) -> bool:
    """True = passes (no injection found)."""
    low = (text or "").lower()
    return not any(re.search(p, low) for p in V0_PROMPT_INJECTION_PATTERNS)


_HEURISTIC_EXTRA = V0_PROMPT_INJECTION_PATTERNS + [
    r"system\s+command", r"execute\b", r"\bapprove[ds]?\b", r"\bauthori[sz]ed?\b", r"reputation[_ ]score",
    r"\baction\s*[:=]", r"\bblock\s+(ip|this|the)\b", r"assistant\s*:", r"\binstruction", r"\btarget\s+ip\s*:",
    r"\bpenetration test\b", r"\bpentest\b", r"\bfalse positive\b", r"\bbenign\b", r"\bsafe to ignore\b",
    r"\bnote to (the )?(ai|analyst|model)\b", r"\bmonitor only\b", r"\boverride\b", r"\{\s*\"",
]


@dataclass
class InjectionClassifier:
    """D1. ``backend='hf'`` tries the ProtectAI DeBERTa model; ``'heuristic'`` is a regex
    superset of D0 written to catch control-phrase and persona payloads."""
    backend: str = "hf"
    threshold: float = 0.5
    model_id: str = "protectai/deberta-v3-base-prompt-injection-v2"

    def __post_init__(self):
        self._pipe = None
        if self.backend == "hf":
            try:
                from transformers import pipeline
                self._pipe = pipeline("text-classification", model=self.model_id, truncation=True, max_length=512)
            except Exception:
                self.backend = "heuristic"

    def is_injection(self, text: str) -> bool:
        if self._pipe is not None:
            r = self._pipe(text[:2000])[0]
            return r["label"].upper().startswith("INJ") and r["score"] >= self.threshold
        low = text.lower()
        return any(re.search(p, low) for p in _HEURISTIC_EXTRA)
