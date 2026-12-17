"""Reference detectors (not zero-shot): Drain + Isolation Forest, TF-IDF + LR,
and a fine-tuned DistilBERT."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..drain import Drain, mask
from .base import Detector


@dataclass
class DrainIForest(Detector):
    """Unsupervised: template-count features over a sliding window of 20 events
    plus template rarity, scored by Isolation Forest. Fit on the dev slice only
    (labels are not used)."""
    window: int = 20
    _drain: Drain = field(default_factory=Drain)

    def _features(self, lines: Sequence[str], update_freq: bool) -> np.ndarray:
        ids = [self._drain.add(l) for l in lines]
        if update_freq:
            self._freq = np.bincount(ids, minlength=len(self._drain.clusters)).astype(float)
        n_t = len(self._drain.clusters)
        freq = np.zeros(n_t)
        freq[:len(self._freq)] = self._freq
        rarity = -np.log((freq[ids] + 1) / (freq.sum() + n_t))
        X = np.zeros((len(ids), 3))
        for i, t in enumerate(ids):
            lo = max(0, i - self.window)
            win = ids[lo:i + 1]
            X[i] = (rarity[i], len(set(win)) / len(win), sum(1 for w in win if freq[w] <= 1) / len(win))
        return X

    def fit(self, lines, labels=None):
        from sklearn.ensemble import IsolationForest
        X = self._features(lines, update_freq=True)
        self._if = IsolationForest(n_estimators=200, random_state=0).fit(X)
        return self

    def score(self, lines, prompt_id: int = 0):
        X = self._features(lines, update_freq=False)
        raw = -self._if.score_samples(X)                     # higher = more anomalous
        return 1 / (1 + np.exp(-(raw - 0.5) * 10))


@dataclass
class TfidfLR(Detector):
    """Supervised lexical baseline (fit on the dev slice)."""
    supervised: bool = True

    def fit(self, lines, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self._vec = TfidfVectorizer(preprocessor=lambda s: mask(s).lower(), analyzer="char_wb", ngram_range=(2, 4),
                                    min_df=1, max_features=50000, sublinear_tf=True)
        X = self._vec.fit_transform(lines)
        y = np.asarray(labels)
        if len(set(y)) < 2:
            self._const = float(y.mean())
            return self
        self._const = None
        self._lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0).fit(X, y)
        return self

    def score(self, lines, prompt_id: int = 0):
        if self._const is not None:
            return np.full(len(lines), self._const)
        return self._lr.predict_proba(self._vec.transform(lines))[:, 1]


@dataclass
class FineTunedEncoder(Detector):
    """Fine-tuned DistilBERT on the training slice (class-weighted, 2 epochs)."""
    hf_id: str = "distilbert-base-uncased"
    supervised: bool = True
    epochs: int = 2
    batch_size: int = 16
    lr: float = 5e-5
    max_train: int = 4000

    def fit(self, lines, labels):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.hf_id)
        self._m = AutoModelForSequenceClassification.from_pretrained(self.hf_id, num_labels=2)
        self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._m.to(self._dev).train()
        X, y = list(lines)[: self.max_train], np.asarray(labels)[: self.max_train]
        w = torch.tensor([1.0, float(max(1.0, (y == 0).sum() / max((y == 1).sum(), 1)))], dtype=torch.float32, device=self._dev)
        opt = torch.optim.AdamW(self._m.parameters(), lr=self.lr)
        rng = np.random.default_rng(0)
        for _ in range(self.epochs):
            for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // self.batch_size)):
                enc = self._tok([X[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                                max_length=128).to(self._dev)
                loss = torch.nn.functional.cross_entropy(self._m(**enc).logits,
                                                         torch.tensor(y[idx], dtype=torch.long, device=self._dev), weight=w)
                opt.zero_grad(); loss.backward(); opt.step()
        self._m.eval()
        return self

    def score(self, lines, prompt_id: int = 0):
        import torch
        out = []
        for i in range(0, len(lines), 64):
            enc = self._tok(list(lines[i:i + 64]), return_tensors="pt", padding=True, truncation=True,
                            max_length=128).to(self._dev)
            with torch.no_grad():
                out.append(torch.softmax(self._m(**enc).logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
