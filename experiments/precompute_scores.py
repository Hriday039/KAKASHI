"""Fill the detector-score cache in a chosen priority order (useful on slow hardware),
so that rq1-rq4 then only read cached scores.

    python experiments/precompute_scores.py --config configs/paper_cpu.toml JOB [JOB ...]
JOB = model:dataset:prompt:kind, e.g. deberta-v3-large-mnli:ait:0:natural
"""
import argparse
import time

from common import Ctx, log

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    ctx = Ctx(a.config)
    last = None
    for j in a.jobs:
        m, ds, p, kind = j.split(":")
        if last and last != m:
            ctx.release(last)
        t = time.time()
        log(f"scoring {j}")
        _, _, _, _, st = ctx.scores(ds, m, int(p), kind)
        log(f"done {j} in {time.time() - t:.0f}s  stats={st}")
        last = m
