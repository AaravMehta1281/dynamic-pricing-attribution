"""Self-checks that need no truth (brief section 7).

  python -m solver.selfcheck fake --data benchmark_data --design day_5050 --windows 20 --out checks/fake_day_5050.csv
  python -m solver.selfcheck arith --data benchmark_data

Fake pilots use ONLY each studio's shared history files (no design folder): 42-day windows of pre-pricer history,
the design's assignment logic with made-up labels, and the full pilot-only method (Steps 1-6). The offer half uses
a stand-in for the pricer's targeting model (reachable, non-member, non-ClassPass customers who booked in the 90 days
before the window but not in the last 21), split at the design's ratio.
"""
import argparse
import io
import os
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .daily import LEVEL_DAYS, PILOT_DAYS, daily_frame, window_table  # noqa: E402
from .load import load_studio, studios_table  # noqa: E402

OFFER_SPLIT = {"day_5050": 0.6, "day_2of3": 0.8, "week_pairs": 0.8, "aa_day_5050": None}
DAY = pd.Timedelta(days=1)


def fake_assignment(dates, design, rng):
    dates = pd.DatetimeIndex(dates)
    B = pd.Series(0, index=dates)
    if design in ("day_5050", "aa_day_5050"):
        for wd in range(7):
            ds = list(dates[dates.dayofweek == wd])
            for i in range(0, len(ds) - 1, 2):
                pick = rng.integers(2)
                B[ds[i + pick]] = 1
            if len(ds) % 2:
                B[ds[-1]] = rng.integers(2)
    elif design == "day_2of3":
        for wd in range(7):
            ds = list(dates[dates.dayofweek == wd])
            for d in rng.choice(ds, size=round(len(ds) * 2 / 3), replace=False):
                B[d] = 1
    elif design == "week_pairs":
        wk = (dates - dates[0]).days // 7
        for p in range(3):
            on = 2 * p + rng.integers(2)
            B[dates[wk == on]] = 1
    else:
        raise ValueError(design)
    return B


def fake_offers(S, origin, split, rng):
    from .offers import group_stats, offer_alpha, customer_outcomes
    if split is None:
        return None
    h = S["bookings_history"]
    h = h.assign(sd=pd.to_datetime(h["service_date"]))
    c = S["customers"]
    elig = set(c.loc[((c.email_ok == 1) | (c.sms_ok == 1)) & c.plan.isin(["drop_in", "pack"]), "customer_id"])
    act = h[h["status"] != "cancelled"]
    recent = set(act.loc[(act.sd >= origin - 21 * DAY) & (act.sd < origin), "customer_id"])
    before = set(act.loc[(act.sd >= origin - 90 * DAY) & (act.sd < origin - 21 * DAY), "customer_id"])
    cust = np.array(sorted((before - recent) & elig))
    if len(cust) < 6:
        return None
    G = (rng.random(len(cust)) < split).astype(int)
    win = h[(h.sd >= origin) & (h.sd < origin + PILOT_DAYS * DAY)]
    z, att = customer_outcomes(win, cust)
    st = group_stats(z, G)
    alpha, se = offer_alpha(st)
    return dict(stats=st, alpha=alpha, se=se, n_targeted=len(cust))


def fake_origins(df, pilot_start, n, rng):
    first = df.index.min()
    lo = first + LEVEL_DAYS * DAY
    hi = pd.Timestamp(pilot_start) - PILOT_DAYS * DAY
    if hi < lo:
        return []
    # Mondays, like the real pilots; evenly spread, then jittered by whole weeks
    cands = pd.date_range(lo, hi, freq="W-MON")
    if len(cands) <= n:
        return list(cands)
    idx = np.unique(np.linspace(0, len(cands) - 1, n).round().astype(int))
    return list(cands[idx])


def run_fake_studio(job):
    root, sid, design, n, setting = job
    import logging
    logging.getLogger("pymc").setLevel(logging.ERROR)
    from . import bayes
    from .pipeline import bayes_arrays, dollars, run_fit, seed_for, summarize, MONTH
    from .pricing import pricing_estimates
    S = load_studio(root, sid, None)
    df = daily_frame(S, with_pilot=False)
    rng = np.random.default_rng(seed_for("fake", sid, design))
    rows = []
    cache = bayes.ModelCache()
    for o in fake_origins(df, S["meta"]["pilot_start"], n, rng):
        try:
            w, info = window_table(df, o)
            w["B"] = fake_assignment(w["date"], design, rng).values
            pr = pricing_estimates(w, design)
            of = fake_offers(S, o, OFFER_SPLIT[design], rng)
            arrays = bayes_arrays(w, of, info, design)
            prep = dict(arrays=arrays, w=w, offers=of)
            fr = run_fit(cache, "pilot", prep, dict(arrays, mu_sd=bayes.PRIORS["mu_sd"]), setting,
                         seed_for("fake", sid, design, str(o.date())))
            s = summarize(dollars(fr, prep))
            base_m = w["base_hat"].sum() * MONTH
            rows.append(dict(studio_id=sid, design=design, origin=str(o.date()), method=info["method"],
                             est=s["estimate_monthly"], lo90=s["lo90"], hi90=s["hi90"], p_positive=s["p_positive"],
                             base_month=base_m, theta_mean=float(np.mean(fr["theta"])),
                             ols_alpha=pr["alpha"], ols_se=pr["alpha_se"],
                             offer_alpha=of["alpha"] if of else np.nan, offer_se=of["se"] if of else np.nan,
                             n_targeted=of["n_targeted"] if of else 0, rhat=fr["rhat_max"],
                             divergences=fr["divergences"]))
        except Exception as e:
            rows.append(dict(studio_id=sid, design=design, origin=str(o.date()), error=str(e)))
    return rows


def summarize_fake(df):
    ok = df[df["est"].notna()].copy()
    ok["covers0"] = (ok.lo90 <= 0) & (ok.hi90 >= 0)
    ok["false_claim"] = ok.p_positive > 0.95
    ok["false_neg_claim"] = ok.p_positive < 0.05
    ok["ols_covers0"] = (ok.ols_alpha - 1.645 * ok.ols_se <= 0) & (ok.ols_alpha + 1.645 * ok.ols_se >= 0)
    ok["est_pct"] = ok.est / ok.base_month
    per = ok.groupby("studio_id").agg(windows=("est", "size"), mean_est=("est", "mean"),
                                      mean_est_pct=("est_pct", "mean"), coverage=("covers0", "mean"),
                                      false_claim=("false_claim", "mean"), ols_coverage=("ols_covers0", "mean"))
    tot = dict(windows=len(ok), mean_est=ok.est.mean(), median_est=ok.est.median(),
               mean_est_pct=ok.est_pct.mean(), coverage=ok.covers0.mean(),
               false_claim=ok.false_claim.mean(), false_neg_claim=ok.false_neg_claim.mean(),
               ols_coverage=ok.ols_covers0.mean(), divergent_fits=int((ok.divergences > 0).sum()))
    return per, tot


def arith_check(root):
    from .load import load_studio as ls
    rows = []
    for sid in studios_table(root)["studio_id"]:
        for design in ("day_5050",):
            S = ls(root, sid, design)
            mine = daily_frame(S)
            out = subprocess.run([sys.executable, os.path.join(root, "compute_daily_revenue.py"),
                                  os.path.join(root, "studios", sid), design], capture_output=True, text=True).stdout
            ref = pd.read_csv(io.StringIO(out)).set_index("service_date")
            ref.index = pd.to_datetime(ref.index)
            j = mine[["rev", "att"]].join(ref[["earned_net", "attended"]], how="outer").fillna(0)
            rows.append(dict(studio_id=sid, design=design, days=len(j),
                             max_abs_diff_earned=float((j.rev.round(2) - j.earned_net).abs().max()),
                             max_abs_diff_attended=float((j.att - j.attended).abs().max())))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver.selfcheck")
    ap.add_argument("check", choices=["fake", "arith"])
    ap.add_argument("--data", default="benchmark_data")
    ap.add_argument("--design", default="day_5050")
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--studios", default=None)
    ap.add_argument("--setting", default="fake")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.check == "arith":
        r = arith_check(a.data)
        r.to_csv(a.out or "checks/arith_check.csv", index=False)
        print(r.describe().to_string())
        return
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        from solver import selfcheck as sc  # importable reference for spawned workers
        res = pool.map(sc.run_fake_studio, [(a.data, s, d, a.windows, a.setting)
                                         for d in a.design.split(",") for s in sids], chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    out = a.out or f"checks/fake_{a.design.replace(',', '_')}.csv"
    df.to_csv(out, index=False)
    for d, g in df.groupby("design"):
        per, tot = summarize_fake(g)
        print(d, {k: round(v, 3) if isinstance(v, float) else v for k, v in tot.items()})


if __name__ == "__main__":
    main()
