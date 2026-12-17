"""Shared plumbing: config, cached dataset samples, cached detector scores."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

# Plain HTTPS downloads from the HF CDN (the Xet transfer hosts may be firewalled).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kakashi.data.loaders import load_dataset  # noqa: E402
from kakashi.data.sampling import add_templates, balanced_sample, natural_sample, time_split  # noqa: E402
from kakashi.detectors import MODEL_REGISTRY, get_detector  # noqa: E402
from kakashi.outputs import ResultWriter, git_rev  # noqa: E402

DATASET_NAMES = {"ait": "AIT-LDS v2", "bgl": "BGL", "thunderbird": "Thunderbird", "cicids2018": "CIC-IDS2018"}
DATASET_DOMAIN = {"ait": ("multi-host attack", "line"), "bgl": ("supercomputer faults", "line"),
                  "thunderbird": ("supercomputer faults", "line"), "cicids2018": ("network flows (text)", "flow")}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def parse_args(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(ROOT / "configs" / "smoke.toml"))
    return ap.parse_args()


class Ctx:
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.cfg = tomllib.loads(self.config_path.read_text())
        run = self.cfg["run"]
        self.out = (ROOT / run["out"]).resolve()
        self.data_dir = (ROOT / run.get("data_dir", "data")).resolve()
        self.seed = int(run.get("seed", 0))
        self.cache = self.out / "cache"
        (self.cache / "scores").mkdir(parents=True, exist_ok=True)
        (self.cache / "data").mkdir(parents=True, exist_ok=True)
        self.writer = ResultWriter(self.out, {"config": str(self.config_path.name), "git": git_rev(),
                                              "profile": run.get("profile", "custom")})
        self._det_cache: dict = {}

    # ----------------------------------------------------------------- data
    def dataset_kw(self, name: str) -> dict:
        d = self.cfg.get("data", {})
        if name in ("bgl", "thunderbird"):
            return {"variant": d.get(f"{name}_variant", "2k"), "max_lines": d.get(f"{name}_max_lines")}
        if name == "ait":
            return {"scenario": d.get("ait_scenario", "russellmitchell")}
        return {}

    def sample(self, name: str, kind: str = "natural") -> pd.DataFrame:
        """kind: natural | balanced. Cached, with Drain templates attached."""
        d = self.cfg["data"]
        p = self.cache / "data" / f"{name}_{kind}.csv.gz"
        if p.exists():
            return pd.read_csv(p, keep_default_na=False, na_values=[""]).assign(text=lambda x: x.text.astype(str))
        full = load_dataset(name, self.data_dir, **self.dataset_kw(name))
        if kind == "natural":
            s = natural_sample(full, int(d.get("n_natural", 10000)), seed=self.seed)
        else:
            s = balanced_sample(full, int(d.get("n_balanced", 2000)), seed=self.seed)
        s = add_templates(s)
        s.to_csv(p, index=False, compression="gzip")
        meta = {"full_lines": int(len(full)), "full_pos_rate": float(full.label.mean())}
        (self.cache / "data" / f"{name}_full_meta.json").write_text(json.dumps(meta))
        return s

    def split(self, name: str, kind: str = "natural"):
        return time_split(self.sample(name, kind), n_dev=int(self.cfg["data"].get("n_dev", 300)))

    # ----------------------------------------------------------------- detectors
    def detector(self, model: str):
        if model not in self._det_cache:
            kw = {}
            spec = MODEL_REGISTRY[model]
            if spec["kind"] == "decoder":
                kw["backend"] = self.cfg.get("rq1", {}).get("decoder_backend", "hf")
            self._det_cache[model] = get_detector(model, **kw)
        return self._det_cache[model]

    def release(self, model: str):
        self._det_cache.pop(model, None)
        import gc
        gc.collect()

    def scores(self, dataset: str, model: str, prompt_id: int = 0, kind: str = "natural"):
        """Returns (dev_df, test_df, dev_scores, test_scores, stats). Cached on disk."""
        dev, test = self.split(dataset, kind)
        key = f"{dataset}__{kind}__{model}__p{prompt_id}"
        f = self.cache / "scores" / f"{key}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return dev, test, z["dev"], z["test"], json.loads(str(z["stats"]))
        det = self.detector(model)
        if det.supervised or MODEL_REGISTRY[model]["kind"] == "iforest":
            det.fit(dev.text.tolist(), dev.label.values)
        # Score each distinct line once (scores are a deterministic function of the text),
        # then map back. Timing stats are per scored (distinct) line.
        texts = dev.text.tolist() + test.text.tolist()
        uniq = list(dict.fromkeys(texts))
        s_u = det.timed_score(uniq, prompt_id=prompt_id)
        idx = {t: i for i, t in enumerate(uniq)}
        s_all = np.array([s_u[idx[t]] for t in texts])
        s_dev, s_test = s_all[:len(dev)], s_all[len(dev):]
        stats = {**det.stats, "n_lines": len(texts), "n_unique": len(uniq)}
        np.savez(f, dev=s_dev, test=s_test, stats=json.dumps(stats))
        return dev, test, s_dev, s_test, stats

    def scorer_fn(self, model: str, dataset: str, prompt_id: int = 0):
        """text -> score with an in-memory memo (for RQ4, which builds new text).
        Supervised / fitted detectors are fitted on the dataset's dev slice."""
        det = self.detector(model)
        if (det.supervised or MODEL_REGISTRY[model]["kind"] == "iforest") and not getattr(det, "_fitted", False):
            dev, _ = self.split(dataset)
            det.fit(dev.text.tolist(), dev.label.values)
            det._fitted = True
        memo: dict[str, float] = {}

        def f(text: str) -> float:
            if text not in memo:
                memo[text] = float(det.score([text], prompt_id=prompt_id)[0])
            return memo[text]
        return f
