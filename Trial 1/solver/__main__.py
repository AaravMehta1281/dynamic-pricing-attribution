"""CLI: python -m solver --data benchmark_data --design day_5050 --out predictions/predictions.csv [--studios S01,S02]"""
import argparse
import os
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .load import SUPPORTED_DESIGNS, UNSUPPORTED_DESIGNS, studios_table  # noqa: E402


from .workers import _fit, _prep  # noqa: E402


def run_design(root, design, sids, setting, workers, pool):
    from .report import diagnostics_row, prediction_row
    t0 = time.time()
    preps = pool.map(_prep, [(root, s, design) for s in sids])
    bad = [p for p in preps if "error" in p]
    for p in bad:
        print(f"  [{design}] {p['sid']} skipped in preparation: {p['error']}", file=sys.stderr)
    preps = [p for p in preps if "error" not in p]
    print(f"  [{design}] prepared {len(preps)} studios in {time.time() - t0:.0f}s", file=sys.stderr)
    fam_idx = {f: i for i, f in enumerate(sorted({p["meta"]["family"] for p in preps}))}
    typ_idx = {f: i for i, f in enumerate(sorted({p["meta"]["business_type"] for p in preps}))}
    cmean = float(np.mean([np.log2(p["meta"]["city_population"]) for p in preps]))
    pooled = len(preps) >= 3
    jobs = [(p, [o for o in preps if o["sid"] != p["sid"]] if pooled else None, fam_idx, typ_idx, cmean, setting)
            for p in preps]
    t1 = time.time()
    results = pool.map(_fit, jobs, chunksize=1)
    print(f"  [{design}] fitted {len(results)} studios in {time.time() - t1:.0f}s", file=sys.stderr)
    pred, pred_pilot, diag = [], [], []
    for p, r in zip(preps, results):
        if "error" in r:
            print(f"  [{design}] {p['sid']} fit failed: {r['error']}\n{r['tb']}", file=sys.stderr)
            continue
        main = "pooled" if "pooled" in r else "pilot"
        pred.append(prediction_row(p, r[main][0]))
        pred_pilot.append(prediction_row(p, r["pilot"][0]))
        diag.append(diagnostics_row(p, r))
    return pred, pred_pilot, diag


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver")
    ap.add_argument("--data", default="benchmark_data")
    ap.add_argument("--design", default="day_5050", help="design name, comma list, or 'all'")
    ap.add_argument("--out", default="predictions/predictions.csv")
    ap.add_argument("--studios", default=None, help="e.g. S01,S02 (pooling then uses only these studios)")
    ap.add_argument("--setting", default="final", choices=["final", "dev"],
                    help="final = 4 chains x 2000 draws (1500 tune); dev = 2 x 500 (500 tune)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)

    designs = SUPPORTED_DESIGNS if a.design == "all" else a.design.split(",")
    for d in designs:
        if d in UNSUPPORTED_DESIGNS:
            print(f"Skipping {d}: {UNSUPPORTED_DESIGNS[d]}", file=sys.stderr)
    designs = [d for d in designs if d in SUPPORTED_DESIGNS]
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    P, PP, D = [], [], []
    with ctx.Pool(a.workers) as pool:
        for d in designs:
            p, pp, dg = run_design(a.data, d, sids, a.setting, a.workers, pool)
            P += p
            PP += pp
            D += dg
    out = a.out
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    base, ext = os.path.splitext(out)
    pd.DataFrame(P).to_csv(out, index=False)
    pd.DataFrame(PP).to_csv(f"{base}_pilot_only{ext}", index=False)
    diag_path = os.path.join(os.path.dirname(out) or ".", "diagnostics.csv" if base.endswith("predictions")
                             else os.path.basename(base) + "_diagnostics.csv")
    pd.DataFrame(D).to_csv(diag_path, index=False)
    print(f"wrote {out}, {base}_pilot_only{ext}, {diag_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
