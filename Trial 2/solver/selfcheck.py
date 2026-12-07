"""Self-checks that need no truth (brief section 7).

  python -m solver.selfcheck fake  --data pilot_data --windows 20      -> checks/fake_pilots.csv
  python -m solver.selfcheck arith --data pilot_data                   -> checks/arith_check.csv

Fake pilots: 42-day windows of pre-pilot history, the same 3 + 3 per weekday labelling randomized within
consecutive pairs, a fake 60/40 offer split over a stand-in for the targeting model (reachable drop-in / pack
customers who booked 21-90 days before the window but not in the last 21), and the full pilot-only method.
"""
import argparse
import io
import os
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .daily import LEVEL_DAYS, PILOT_DAYS, daily_frame  # noqa: E402
from .load import load_studio, studios_table  # noqa: E402

DAY = pd.Timedelta(days=1)


def fake_assignment(dates, rng):
    """3 + 3 per weekday: pair same-weekday dates in order, one of each pair is the pricer."""
    dates = pd.DatetimeIndex(dates)
    B = pd.Series(0, index=dates)
    for wd in range(7):
        ds = list(dates[dates.dayofweek == wd])
        for i in range(0, len(ds) - 1, 2):
            B[ds[i + rng.integers(2)]] = 1
        if len(ds) % 2:
            B[ds[-1]] = rng.integers(2)
    return B


def fake_offers(S, origin, w, rng):
    from .estimate import offer_data
    h = S["bookings_history"]
    sd = pd.to_datetime(h["service_date"])
    c = S["customers"]
    elig = set(c.loc[((c.email_ok == 1) | (c.sms_ok == 1)) & c.plan.isin(["drop_in", "pack"]), "customer_id"])
    act = h[h["status"] != "cancelled"]
    asd = pd.to_datetime(act["service_date"])
    recent = set(act.loc[(asd >= origin - 21 * DAY) & (asd < origin), "customer_id"])
    before = set(act.loc[(asd >= origin - 90 * DAY) & (asd < origin - 21 * DAY), "customer_id"])
    cust = np.array(sorted((before - recent) & elig))
    if len(cust) < 6:
        return None
    G = rng.random(len(cust)) < 0.6
    inc = pd.DataFrame({"customer_id": cust, "sent": G.astype(int)})
    ca = pd.DataFrame({"customer_id": cust, "offer_arm": np.where(G, "treatment", "holdout")})
    win = h[(sd >= origin) & (sd < origin + PILOT_DAYS * DAY)]
    open_ = ~w["closed"]
    return offer_data(S, win, set(w.loc[open_ & (w.B == 0), "date"]), set(w.loc[open_ & (w.B == 1), "date"]),
                      inc=inc, ca=ca)


def fake_origins(df, pilot_start, n):
    lo = df.index.min() + LEVEL_DAYS * DAY
    hi = pd.Timestamp(pilot_start) - PILOT_DAYS * DAY
    if hi < lo:
        return []
    cands = pd.date_range(lo, hi, freq="W-MON")
    if len(cands) <= n:
        return list(cands)
    return list(cands[np.unique(np.linspace(0, len(cands) - 1, n).round().astype(int))])


def run_fake_studio(job):
    root, sid, n, setting = job
    import logging
    logging.getLogger("pymc").setLevel(logging.ERROR)
    from . import bayes
    from .pipeline import assemble, dollars, run_fit, seed_for, summarize
    from .predict import window_table
    S = load_studio(root, sid, with_pilot=False)
    df = daily_frame(S, with_pilot=False)
    rng = np.random.default_rng(seed_for("fake", sid))
    cache = bayes.ModelCache()
    rows = []
    for o in fake_origins(df, S["meta"]["pilot_start"], n):
        try:
            w, info = window_table(df, o)
            w["B"] = fake_assignment(w["date"], rng).values
            of = fake_offers(S, o, w, rng)
            prep = assemble(S, w, info, of, [])
            prep.update(sid=sid, offers=of)
            fr = run_fit(cache, "pilot", prep, dict(prep["arrays"], mu_sd=bayes.PRIORS["mu_sd"]), setting,
                         seed_for("fake", sid, str(o.date())))
            up, tot = dollars(fr, prep)
            s = summarize(up)
            rows.append(dict(studio_id=sid, origin=str(o.date()), method=info["method"], est=s["est"],
                             lo90=s["lo90"], hi90=s["hi90"], p_positive=s["p_positive"],
                             pricer_day_revenue=float(prep["scale"]["pricer_rev"].sum()),
                             theta_mean=float(np.mean(fr["theta"])), ols_alpha=prep["contrast"]["alpha"],
                             ols_se=prep["contrast"]["alpha_se"], quick_uplift=prep["quick_uplift"],
                             n_targeted=of["n_targeted"] if of else 0, rhat=fr["rhat_max"],
                             divergences=fr["divergences"]))
        except Exception as e:
            rows.append(dict(studio_id=sid, origin=str(o.date()), error=f"{type(e).__name__}: {e}"))
    return rows


def summarize_fake(df):
    ok = df[df["est"].notna()].copy()
    ok["covers0"] = (ok.lo90 <= 0) & (ok.hi90 >= 0)
    ok["est_pct"] = ok.est / ok.pricer_day_revenue
    ok["ols_covers0"] = (ok.ols_alpha - 1.645 * ok.ols_se <= 0) & (ok.ols_alpha + 1.645 * ok.ols_se >= 0)
    per = ok.groupby("studio_id").agg(windows=("est", "size"), mean_est=("est", "mean"),
                                      mean_est_pct=("est_pct", "mean"), coverage=("covers0", "mean"),
                                      false_claim=("p_positive", lambda p: (p > 0.95).mean()))
    tot = dict(windows=len(ok), studios=ok.studio_id.nunique(), mean_est=ok.est.mean(), median_est=ok.est.median(),
               mean_est_pct_of_pricer_rev=ok.est_pct.mean(), coverage=ok.covers0.mean(),
               false_claim=(ok.p_positive > 0.95).mean(), false_neg_claim=(ok.p_positive < 0.05).mean(),
               ols_coverage=ok.ols_covers0.mean(), divergent_fits=int((ok.divergences > 0).sum()),
               errors=int(df["est"].isna().sum()))
    return per, tot


def arith_check(root):
    rows = []
    for sid in studios_table(root)["studio_id"]:
        S = load_studio(root, sid)
        mine = daily_frame(S)
        out = subprocess.run([sys.executable, os.path.join(root, "compute_daily_revenue.py"),
                              os.path.join(root, "studios", sid)], capture_output=True, text=True).stdout
        ref = pd.read_csv(io.StringIO(out)).set_index("service_date")
        ref.index = pd.to_datetime(ref.index)
        j = mine[["rev", "att"]].join(ref[["earned_net", "attended"]], how="outer").fillna(0)
        rows.append(dict(studio_id=sid, days=len(j),
                         max_abs_diff_earned=float((j.rev.round(2) - j.earned_net).abs().max()),
                         max_abs_diff_attended=float((j.att - j.attended).abs().max())))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver.selfcheck")
    ap.add_argument("check", choices=["fake", "arith"])
    ap.add_argument("--data", default="pilot_data")
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--studios", default=None)
    ap.add_argument("--setting", default="fake")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    os.makedirs("checks", exist_ok=True)
    if a.check == "arith":
        r = arith_check(a.data)
        r.to_csv(a.out or "checks/arith_check.csv", index=False)
        print(r[["max_abs_diff_earned", "max_abs_diff_attended"]].max().to_string())
        return
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])
    import multiprocessing as mp
    from solver import selfcheck as sc
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(sc.run_fake_studio, [(a.data, s, a.windows, a.setting) for s in sids], chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(a.out or "checks/fake_pilots.csv", index=False)
    per, tot = summarize_fake(df)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in tot.items()})


if __name__ == "__main__":
    main()
