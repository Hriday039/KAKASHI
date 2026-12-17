"""Reads the filled annotation_sheet.csv and writes tab_rq2_kappa (Cohen's kappa)."""
import pandas as pd

from common import Ctx, parse_args
from kakashi import metrics as M


def main(ctx: Ctx):
    p = ctx.out / "rq2" / "annotation_sheet.csv"
    d = pd.read_csv(p)
    rows = []
    for k in ("grounded(0/1)", "ip_asset_correct(0/1)"):
        a, b = d[f"annotator1_{k}"], d[f"annotator2_{k}"]
        m = a.notna() & b.notna()
        if m.sum() == 0:
            continue
        rows.append({"criterion": k.split("(")[0], "n": int(m.sum()), "annotator1 rate": a[m].mean(),
                     "annotator2 rate": b[m].mean(), "Cohen κ": M.cohen_kappa(a[m].astype(int), b[m].astype(int))})
    ctx.writer.table("rq2", "tab_rq2_kappa", pd.DataFrame(rows), caption="Summary quality and inter-annotator agreement")


if __name__ == "__main__":
    main(Ctx(parse_args(__doc__).config))
