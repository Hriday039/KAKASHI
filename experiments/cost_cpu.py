"""tab:cost on CPU: each detector scores the same 1,000 distinct AIT-LDS v2 test lines with
no other job running (the RQ1 timings were taken while other stages ran in parallel).

    python experiments/cost_cpu.py --config configs/paper_cpu.toml
"""
import os
import platform
import time

import numpy as np
import pandas as pd

from common import Ctx, log, parse_args
from kakashi.detectors import MODEL_REGISTRY, get_detector


def main(ctx: Ctx):
    import torch
    dev, test = ctx.split("ait")
    lines = list(dict.fromkeys(test.text.tolist()))[:1000]
    rows = []
    for m in ["distilbert-mnli", "deberta-v3-large-mnli", "drain-iforest", "tfidf-lr", "distilbert-ft"]:
        det = get_detector(m)
        if det.supervised or MODEL_REGISTRY[m]["kind"] == "iforest":
            det.fit(dev.text.tolist(), dev.label.values)
        det.score(lines[:16])
        t = time.perf_counter()
        det.score(lines)
        dt = time.perf_counter() - t
        import resource
        rows.append({"Model": m, "Latency/line (ms)": 1000 * dt / len(lines), "Lines/s": len(lines) / dt,
                     "Peak RSS (GB)": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6})
        log(rows[-1])
    hw = f"{platform.processor() or platform.machine()}, {os.cpu_count()} cores, torch {torch.__version__}, {torch.get_num_threads()} threads"
    ctx.writer.table("rq1", "tab_cost_cpu", pd.DataFrame(rows), float_fmt="{:.2f}", paper_label="tab:cost",
                     caption="Detector cost on CPU (1,000 distinct AIT-LDS v2 lines, nothing else running)", note=hw)


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
