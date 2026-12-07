"""The pricer's EXISTING production measurement (slot-level holdout) applied to the pilot benchmark.

Mapping (fixed from the production spec and the data, not tuned):
  * Experiment set = at-risk slots (price_decisions.at_risk == 1): the slots the pricer's model says will underfill.
  * Treatment = at-risk slots on pricer days (badge shown). Holdout = at-risk slots on normal days (badge recorded but
    not shown). This is the benchmark's equivalent of the 80/20 slot split; here it is about 50/50 by day.
  * The production number = realised net uplift on the treated slots over the pilot. Treated slots are all on the pricer
    days, so it is reported directly as the pricer's pricer-day uplift (no scaling).
  * Studios with no at-risk slot in either arm are not estimable (production would have nothing to report).

  python -m solver.production run  --data pilot_data --out predictions/predictions_production.csv
  python -m solver.production fake --data pilot_data --windows 20
"""
import argparse
import os

import numpy as np
import pandas as pd

from .daily import LEVEL_DAYS, PILOT_DAYS
from .load import load_studio, studios_table
from .production_core import _seed, booking_columns, run_slot

DAY = pd.Timedelta(days=1)


def assignment(S):
    pdc = S["price_decisions"]
    da = S["day_assignments"]
    ar = pdc[pdc["at_risk"] == 1][["slot_id", "service_date"]].merge(da, on="service_date")
    ar["arm"] = np.where(ar["arm"] == "pricer", "treatment", "holdout")
    return ar[["slot_id", "service_date", "arm"]]


def row(sid, u):
    lo, hi = u["gross_lo"] - u["disc"], u["gross_hi"] - u["disc"]
    return dict(studio_id=sid, uplift_estimate=round(u["net"], 2), lo90=round(min(lo, hi), 2),
                hi90=round(max(lo, hi), 2), p_positive=round(u["p_net_pos"], 4))


def run_studio(job):
    root, sid, n_boot = job
    S = load_studio(root, sid)
    a = assignment(S)
    counts = a["arm"].value_counts().to_dict()
    r = run_slot(S["pilot"], a, S["schedule"][["slot_id", "capacity"]], n_boot, _seed("prod2", sid))
    u, cohort = (r.get("PP"), "PP") if r.get("PP") else (r.get("ITT"), "ITT")
    if u is None:
        return None, dict(studio_id=sid, status="not estimable", reason=f"at-risk slots by arm: {counts or 'none'}")
    diag = dict(studio_id=sid, status="ok", headline_cohort=cohort, net=u["net"], gross=u["gross"],
                discount_cost=u["disc"], fill_T=u["fill_T"], fill_C=u["fill_C"], lift_pp=u["lift_pp"],
                lift_lo=u["lift_lo"], lift_hi=u["lift_hi"], relative_lift=u["relative"],
                return_on_spend=u["gross"] / u["disc"] if u["disc"] > 0 else np.nan,
                n_slots_T=u["n_T"], n_slots_C=u["n_C"], seats_T=u["seats_T"], seats_C=u["seats_C"])
    return row(sid, u), diag


def fake_studio(job):
    """Fake pilots in history: pseudo at-risk = slot patterns in the bottom 15% of recent web fill; fake 3 + 3 day
    labels within pairs; treatment = pseudo at-risk slots on fake pricer days. The right answer is $0."""
    from .selfcheck import fake_assignment
    root, sid, n_windows, n_boot = job
    S = load_studio(root, sid, with_pilot=False)
    hist = S["bookings_history"]
    sd = pd.to_datetime(hist["service_date"])
    sch = S["schedule"].assign(d=lambda x: pd.to_datetime(x["service_date"]))
    ps = pd.Timestamp(S["meta"]["pilot_start"])
    starts = pd.date_range(sd.min() + LEVEL_DAYS * DAY, ps - PILOT_DAYS * DAY, freq="W-MON")
    if len(starts) > n_windows:
        starts = starts[np.unique(np.linspace(0, len(starts) - 1, n_windows).round().astype(int))]
    rng = np.random.default_rng(_seed("fakeprod2", sid))
    bc = booking_columns(hist)
    rows = []
    for o in starts:
        pre = sch[(sch.d >= o - LEVEL_DAYS * DAY) & (sch.d < o)].copy()
        pb = bc[(sd >= o - LEVEL_DAYS * DAY) & (sd < o) & bc.web & bc.booked].groupby("slot_id").size()
        pre["fill"] = pre["slot_id"].map(pb).fillna(0) / pre["capacity"]
        pre["pat"] = list(zip(pre.d.dt.dayofweek, pre.start_hour))
        pf = pre.groupby("pat")["fill"].mean()
        low = set(pf[pf <= pf.quantile(0.15)].index)
        win = sch[(sch.d >= o) & (sch.d < o + PILOT_DAYS * DAY)].copy()
        win["pat"] = list(zip(win.d.dt.dayofweek, win.start_hour))
        B = fake_assignment(pd.date_range(o, periods=PILOT_DAYS), rng)
        ex = win[win["pat"].isin(low)].copy()
        ex["arm"] = np.where(ex["d"].map(B) == 1, "treatment", "holdout")
        r = run_slot(hist[(sd >= o) & (sd < o + PILOT_DAYS * DAY)], ex[["slot_id", "service_date", "arm"]],
                     sch[["slot_id", "capacity"]], n_boot, _seed(sid, str(o)))
        u = r.get("PP") or r.get("ITT")
        if u is not None:
            rows.append(dict(row(sid, u), origin=str(o.date())))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver.production")
    ap.add_argument("mode", choices=["run", "fake"])
    ap.add_argument("--data", default="pilot_data")
    ap.add_argument("--studios", default=None)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])
    import multiprocessing as mp
    from solver import production as P
    with mp.get_context("spawn").Pool(a.workers) as pool:
        if a.mode == "run":
            res = pool.map(P.run_studio, [(a.data, s, a.boot) for s in sids], chunksize=1)
            out = a.out or "predictions/predictions_production.csv"
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            pd.DataFrame([r for r, _ in res if r is not None]).to_csv(out, index=False)
            diag = pd.DataFrame([d for _, d in res])
            diag.to_csv(out.replace(".csv", "_diagnostics.csv"), index=False)
            print(diag.status.value_counts().to_string())
        else:
            res = pool.map(P.fake_studio, [(a.data, s, a.windows, a.boot) for s in sids], chunksize=1)
            df = pd.DataFrame([r for rr in res for r in rr])
            out = a.out or "checks/fake_production.csv"
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            df.to_csv(out, index=False)
            cov = ((df.lo90 <= 0) & (df.hi90 >= 0))
            print(dict(windows=len(df), studios=df.studio_id.nunique(), mean_est=round(df.uplift_estimate.mean(), 1),
                       coverage=round(cov.mean(), 3), false_pos=round((df.p_positive > 0.95).mean(), 3),
                       false_neg=round((df.p_positive < 0.05).mean(), 3)))


if __name__ == "__main__":
    main()
