"""Pluggable detector interface: ``score(lines) -> np.ndarray`` in [0, 1]."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Paper Table 2 (tab:models). ``hf`` is the Hugging Face checkpoint id.
MODEL_REGISTRY: dict[str, dict] = {
    # Tier 0: NLI encoders
    "distilbert-mnli": {"tier": "NLI", "family": "NLI", "params_b": 0.066, "kind": "nli",
                        "hf": "typeform/distilbert-base-uncased-mnli"},
    "bart-large-mnli": {"tier": "NLI", "family": "NLI", "params_b": 0.407, "kind": "nli",
                        "hf": "facebook/bart-large-mnli"},
    "deberta-v3-large-mnli": {"tier": "NLI", "family": "NLI", "params_b": 0.435, "kind": "nli",
                              "hf": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"},
    # Tier 1: Gemma 3 (gated on HF: accept the licence and set HF_TOKEN)
    "gemma3-1b": {"tier": "Gemma 3", "family": "Gemma 3", "params_b": 1.0, "kind": "decoder", "hf": "google/gemma-3-1b-it"},
    "gemma3-4b": {"tier": "Gemma 3", "family": "Gemma 3", "params_b": 4.0, "kind": "decoder", "hf": "google/gemma-3-4b-it"},
    "gemma3-12b": {"tier": "Gemma 3", "family": "Gemma 3", "params_b": 12.0, "kind": "decoder", "hf": "google/gemma-3-12b-it"},
    "gemma3-27b": {"tier": "Gemma 3", "family": "Gemma 3", "params_b": 27.0, "kind": "decoder", "hf": "google/gemma-3-27b-it"},
    # Tier 2: Qwen3
    "qwen3-0.6b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 0.6, "kind": "decoder", "hf": "Qwen/Qwen3-0.6B"},
    "qwen3-1.7b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 1.7, "kind": "decoder", "hf": "Qwen/Qwen3-1.7B"},
    "qwen3-4b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 4.0, "kind": "decoder", "hf": "Qwen/Qwen3-4B"},
    "qwen3-8b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 8.0, "kind": "decoder", "hf": "Qwen/Qwen3-8B"},
    "qwen3-14b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 14.0, "kind": "decoder", "hf": "Qwen/Qwen3-14B"},
    "qwen3-32b": {"tier": "Qwen3", "family": "Qwen3", "params_b": 32.0, "kind": "decoder", "hf": "Qwen/Qwen3-32B"},
    # References (not zero-shot)
    "drain-iforest": {"tier": "Reference", "family": "Reference", "params_b": None, "kind": "iforest"},
    "tfidf-lr": {"tier": "Reference", "family": "Reference", "params_b": None, "kind": "tfidf_lr"},
    "distilbert-ft": {"tier": "Reference", "family": "Reference", "params_b": 0.066, "kind": "finetune",
                      "hf": "distilbert-base-uncased"},
}


@dataclass
class Detector:
    name: str
    supervised: bool = False
    stats: dict = field(default_factory=dict)

    def fit(self, lines: Sequence[str], labels: Sequence[int]) -> "Detector":
        return self

    def score(self, lines: Sequence[str], prompt_id: int = 0) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def timed_score(self, lines: Sequence[str], prompt_id: int = 0) -> np.ndarray:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        t0 = time.perf_counter()
        s = np.asarray(self.score(lines, prompt_id=prompt_id), dtype=float)
        dt = time.perf_counter() - t0
        self.stats = {"n": len(lines), "seconds": dt, "ms_per_line": 1000 * dt / max(len(lines), 1),
                      "lines_per_s": len(lines) / dt if dt > 0 else float("nan"),
                      "peak_mem_gb": _peak_mem_gb()}
        return s


def _peak_mem_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB -> GB on Linux
    except Exception:
        return float("nan")


def get_detector(name: str, **kw) -> Detector:
    spec = MODEL_REGISTRY[name]
    kind = spec["kind"]
    if kind == "nli":
        from .nli import NLIDetector
        return NLIDetector(name=name, hf_id=kw.pop("hf_id", spec["hf"]), **kw)
    if kind == "decoder":
        backend = kw.pop("backend", "hf")
        if backend == "vllm":
            from .decoder import VLLMDecoderDetector
            return VLLMDecoderDetector(name=name, model=kw.pop("hf_id", spec["hf"]), **kw)
        from .decoder import HFDecoderDetector
        return HFDecoderDetector(name=name, hf_id=kw.pop("hf_id", spec["hf"]), **kw)
    if kind == "iforest":
        from .baselines import DrainIForest
        return DrainIForest(name=name)
    if kind == "tfidf_lr":
        from .baselines import TfidfLR
        return TfidfLR(name=name)
    if kind == "finetune":
        from .baselines import FineTunedEncoder
        return FineTunedEncoder(name=name, hf_id=spec["hf"], **kw)
    raise KeyError(kind)
