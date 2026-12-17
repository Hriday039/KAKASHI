"""Table 1 (tab:datasets): sampled lines, % positive, unique Drain templates."""
from __future__ import annotations

import json

import pandas as pd

from common import DATASET_DOMAIN, DATASET_NAMES, Ctx, log, parse_args


def main(ctx: Ctx):
    rows = []
    for ds in ctx.cfg["data"]["datasets"]:
        log("sampling", ds)
        s = ctx.sample(ds, "natural")
        dev, test = ctx.split(ds, "natural")
        meta = json.loads((ctx.cache / "data" / f"{ds}_full_meta.json").read_text())
        dom, gran = DATASET_DOMAIN[ds]
        rows.append({"Dataset": DATASET_NAMES[ds], "Domain": dom, "Label granularity": gran,
                     "Sampled lines": len(s), "% positive": 100 * s.label.mean(),
                     "Unique templates": int(s.template_id.nunique()) if ds != "cicids2018" else "n/a",
                     "Dev / test": f"{len(dev)} / {len(test)}", "Dev positives": int(dev.label.sum()),
                     "Source lines loaded": meta["full_lines"], "Source % positive": 100 * meta["full_pos_rate"]})
        if ctx.cfg.get("rq1", {}).get("balanced", True):
            ctx.sample(ds, "balanced")
    ctx.writer.table("datasets", "tab_datasets", pd.DataFrame(rows), paper_label="tab:datasets",
                     caption="Benchmark datasets after sampling", float_fmt="{:.2f}")


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
