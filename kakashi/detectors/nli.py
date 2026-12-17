"""Tier 0: zero-shot NLI encoders (entailment formulation)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .base import Detector
from .prompts import NLI_HYPOTHESIS, NLI_LABELS


@dataclass
class NLIDetector(Detector):
    hf_id: str = "typeform/distilbert-base-uncased-mnli"
    batch_size: int = 32
    device: str | None = None
    _model = None
    _tok = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.hf_id)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.hf_id)
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(self.device).eval()
            l2i = {k.lower(): v for k, v in self._model.config.label2id.items()}
            self._ent = next(v for k, v in l2i.items() if k.startswith("entail"))
            self._con = next(v for k, v in l2i.items() if k.startswith("contra"))

    def score(self, lines: Sequence[str], prompt_id: int = 0) -> np.ndarray:
        """Normalised entailment probability of the positive hypothesis, computed
        exactly like the HF zero-shot pipeline (softmax over the label set of the
        entailment logits)."""
        import torch
        self._load()
        pos, neg = NLI_LABELS[prompt_id]
        order = np.argsort([len(str(l)) for l in lines], kind="stable")   # length-bucketed batches
        res = np.zeros(len(lines))
        lines = [lines[j] for j in order]
        out = np.zeros(len(lines))
        for i in range(0, len(lines), self.batch_size):
            batch = [str(l)[:1000] for l in lines[i:i + self.batch_size]]
            prem = batch + batch
            hyp = [NLI_HYPOTHESIS.format(pos)] * len(batch) + [NLI_HYPOTHESIS.format(neg)] * len(batch)
            enc = self._tok(prem, hyp, return_tensors="pt", padding=True, truncation="only_first",
                            max_length=160).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits
            e = logits[:, self._ent].view(2, -1).T          # [batch, 2] (pos, neg)
            out[i:i + len(batch)] = torch.softmax(e, dim=1)[:, 0].cpu().numpy()
        res[order] = out
        return res
