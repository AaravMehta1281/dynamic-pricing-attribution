"""CLI: python -m solver --data pilot_data --out predictions/predictions.csv [--studios S01,S02] [--setting dev]"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

from .load import studios_table  # noqa: E402
from .pool import tag_indices  # noqa: E402
from .workers import _fit, _prep  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver")
    ap.add_argument("--data", default="pilot_data")
    ap.add_argument("--out", default="predictions/predictions.csv")
    ap.add_argument("--studios", default=None, help="e.g. S01,S02 (pooling then uses only these studios)")
    ap.add_argument("--setting", default="final", choices=["final", "dev"],
                    help="final = 4 chains x 2000 draws (1500 tune); dev = 2 x 500 (500 tune)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    from .report import diagnostics_row, prediction_row
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        preps = pool.map(_prep, [(a.data, s) for s in sids])
        for p in [p for p in preps if "error" in p]:
            print(f"{p['sid']} skipped in preparation: {p['error']}\n{p['tb']}", file=sys.stderr)
        preps = [p for p in preps if "error" not in p]
        print(f"prepared {len(preps)} studios in {time.time() - t0:.0f}s", file=sys.stderr)
        fam, typ, cmean = tag_indices(preps)
        pooled = len(preps) >= 3
        jobs = [(p, [o for o in preps if o["sid"] != p["sid"]] if pooled else None, fam, typ, cmean, a.setting)
                for p in preps]
        t1 = time.time()
        results = pool.map(_fit, jobs, chunksize=1)
        print(f"fitted {len(results)} studios in {time.time() - t1:.0f}s", file=sys.stderr)
    P, PP, D = [], [], []
    for p, r in zip(preps, results):
        if "error" in r:
            print(f"{p['sid']} fit failed: {r['error']}\n{r['tb']}", file=sys.stderr)
            continue
        main_ = "pooled" if "pooled" in r else "pilot"
        P.append(prediction_row(p, r[main_][0]))
        PP.append(prediction_row(p, r["pilot"][0]))
        D.append(diagnostics_row(p, r))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    base, ext = os.path.splitext(a.out)
    outdir = os.path.dirname(a.out) or "."
    pd.DataFrame(P).to_csv(a.out, index=False)
    pd.DataFrame(PP).to_csv(f"{base}_pilot_only{ext}", index=False)
    diag = os.path.join(outdir, "diagnostics.csv" if os.path.basename(base) == "predictions"
                        else os.path.basename(base) + "_diagnostics.csv")
    pd.DataFrame(D).to_csv(diag, index=False)
    print(f"wrote {a.out}, {base}_pilot_only{ext}, {diag}", file=sys.stderr)


if __name__ == "__main__":
    main()
