"""Run the whole pipeline: datasets -> RQ1 -> RQ2 -> RQ3 -> RQ4, then the CPU cost
benchmark (``cost``) and the paper figures (``figures``, into results/<profile>/paper_figures).

    python experiments/run_all.py --config configs/paper_cpu.toml [--only rq1,rq3]
"""
import argparse
import importlib
import time

from common import Ctx, log

STAGES = [("datasets", "prepare_data"), ("rq1", "rq1_detection"), ("rq2", "rq2_fusion"),
          ("rq3", "rq3_autonomy"), ("rq4", "rq4_hijack"), ("cost", "cost_cpu"), ("figures", None)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/smoke.toml")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    for name, mod in STAGES:
        if only and name not in only:
            continue
        t = time.time()
        log(f"=== {name} ===")
        ctx = Ctx(a.config)
        if mod is None:   # paper figures read only the result CSVs
            import subprocess, sys
            from pathlib import Path
            subprocess.run([sys.executable, str(Path(__file__).with_name("make_paper_figures.py")),
                            str(ctx.writer.root), str(ctx.writer.root / "paper_figures")], check=True)
        else:
            importlib.import_module(mod).main(ctx)
        log(f"=== {name} done in {time.time() - t:.0f}s ===")
