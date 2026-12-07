"""The pricer's EXISTING production measurement ("Production Measurement Spec: Experiments, Holdouts, and What We Report").

  Section 2  slot-level 80/20 holdout      -> benchmark design `slot_8020`
  Section 3  visitor-level split           -> benchmark design `customer_5050` (run 50/50 in the benchmark)

Implemented as the doc describes: web-gated numerator (web + app), capacity-weighted seat fill (v1.4), counterfactual
revenue = control fill x treatment seat exposure x per-seat value, net = gross - redeemed incentive cost, cluster
bootstrap CIs (slots, or visitors) with the net CI = gross CI shifted by the observed discount cost.

The production number is the realised net uplift on treated units over the pilot. To answer the benchmark's
"the pricer fully on" question it is scaled to all eligible units (treatment + holdout) and to 30 days; the unscaled
production number is kept in the diagnostics.

  python -m solver.production run  --design slot_8020,customer_5050 --out predictions/predictions_production.csv
  python -m solver.production fake --design slot_8020,customer_5050 --windows 20
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd

from .load import load_studio, studios_table

WEB = ("web", "app")          # the badge / adjusted price is visible on web and app only
PILOT_DAYS = 42
MONTH = 30.0 / PILOT_DAYS
Z90 = 1.645


def _seed(*p):
    return zlib.crc32("|".join(map(str, p)).encode()) % (2 ** 31)


def booking_columns(b):
    """Adds web flag, booked flag, discount cost and gross (pre-incentive) earned revenue per booking."""
    b = b.copy()
    b["web"] = b["channel"].isin(WEB)
    b["booked"] = b["status"] != "cancelled"
    drop_disc = np.where((b["payment_type"] == "drop_in") & (b["incentive_shown"] > 0),
                         np.clip(b["list_price"] - b["price_shown"], 0, None), 0.0)
    pack_disc = np.where(b["payment_type"] == "pack", b["incentive_credit_redeemed"], 0.0)
    # redeemed incentive value: only bookings that were not cancelled (cancelled rows earn and redeem nothing)
    b["disc"] = np.where(b["booked"], drop_disc + pack_disc, 0.0)
    b["gross"] = b["earned_net"] + b["disc"]
    return b


# ---------------------------------------------------------------------------------------------------------------
# Section 2: slot-level 80/20
# ---------------------------------------------------------------------------------------------------------------
def slot_table(b, assign, cap):
    """One row per experiment slot: arm, seat exposure, web bookings, web gross revenue, web discount cost."""
    b = booking_columns(b)
    w = b[b["web"] & b["booked"]]
    g = w.groupby("slot_id").agg(web_bk=("booking_id", "size"), web_gross=("gross", "sum"),
                                 web_disc=("disc", "sum"), web_net=("earned_net", "sum"))
    anyb = b[b["booked"]].groupby("slot_id").size().rename("any_bk")
    t = assign.merge(cap, on="slot_id", how="left").set_index("slot_id").join(g).join(anyb).fillna(
        {"web_bk": 0, "web_gross": 0.0, "web_disc": 0.0, "web_net": 0.0, "any_bk": 0})
    t["treat"] = (t["arm"] == "treatment").astype(int)
    t["wd"] = pd.to_datetime(t["service_date"]).dt.dayofweek
    # per-protocol: drop slots whose only booking evidence is non-web
    t["pp"] = ~((t["any_bk"] > 0) & (t["web_bk"] == 0))
    return t.reset_index()


def slot_uplift(t):
    """Gross and net uplift on treatment slots (doc section 5). Returns dict; NaN if an arm is empty."""
    T, C = t[t["treat"] == 1], t[t["treat"] == 0]
    if len(T) == 0 or len(C) == 0 or C["capacity"].sum() == 0:
        return None
    fill_T = T["web_bk"].sum() / T["capacity"].sum()
    fill_C = C["web_bk"].sum() / C["capacity"].sum()
    pooled_acv = t["web_gross"].sum() / t["web_bk"].sum() if t["web_bk"].sum() > 0 else 0.0
    acv = np.where(T["web_bk"] > 0, T["web_gross"] / T["web_bk"].clip(lower=1), pooled_acv)
    counterfactual = float((fill_C * T["capacity"].values * acv).sum())
    gross = float(T["web_gross"].sum() - counterfactual)
    disc = float(T["web_disc"].sum())
    return dict(fill_T=fill_T, fill_C=fill_C, gross=gross, disc=disc, net=gross - disc,
                seats_T=float(T["capacity"].sum()), seats_C=float(C["capacity"].sum()),
                n_T=len(T), n_C=len(C), acv=pooled_acv)


def mh_risk_difference(t):
    """Mantel-Haenszel pooled risk difference in web seat fill across weekday strata + Newcombe hybrid score CI."""
    num = den = 0.0
    for _, s in t.groupby("wd"):
        a, n1 = s.loc[s.treat == 1, "web_bk"].sum(), s.loc[s.treat == 1, "capacity"].sum()
        c, n0 = s.loc[s.treat == 0, "web_bk"].sum(), s.loc[s.treat == 0, "capacity"].sum()
        if n1 == 0 or n0 == 0:
            continue
        wgt = n1 * n0 / (n1 + n0)
        num += wgt * (a / n1 - c / n0)
        den += wgt
    rd = num / den if den else np.nan

    def wilson(x, n):
        if n == 0:
            return np.nan, np.nan
        p = x / n
        z2 = Z90 ** 2
        c0 = (p + z2 / (2 * n)) / (1 + z2 / n)
        h = Z90 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
        return c0 - h, c0 + h
    x1, n1 = t.loc[t.treat == 1, "web_bk"].sum(), t.loc[t.treat == 1, "capacity"].sum()
    x0, n0 = t.loc[t.treat == 0, "web_bk"].sum(), t.loc[t.treat == 0, "capacity"].sum()
    l1, u1 = wilson(min(x1, n1), n1)
    l0, u0 = wilson(min(x0, n0), n0)
    p1, p0 = x1 / n1, x0 / n0
    lo = rd - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    hi = rd + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return rd, lo, hi


def cluster_bootstrap(t, stat, n_boot, seed, strata=("treat",)):
    """Resample whole units with replacement within strata; returns array of stat values."""
    rng = np.random.default_rng(seed)
    groups = [g.index.values for _, g in t.groupby(list(strata))]
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        r = stat(t.loc[idx])
        out[i] = np.nan if r is None else r
    return out


def run_slot(b, assign, cap, n_boot, seed):
    t = slot_table(b, assign, cap)
    res = {}
    for cohort in ("PP", "ITT"):
        tt = t[t["pp"]] if cohort == "PP" else t
        tt = tt.reset_index(drop=True)
        u = slot_uplift(tt)
        if u is None:
            res[cohort] = None
            continue
        boots = cluster_bootstrap(tt, lambda x: (lambda r: None if r is None else r["gross"])(slot_uplift(x)),
                                  n_boot, seed)
        boots = boots[np.isfinite(boots)]
        rd, rlo, rhi = mh_risk_difference(tt)
        u.update(gross_lo=float(np.quantile(boots, 0.05)), gross_hi=float(np.quantile(boots, 0.95)),
                 p_net_pos=float(((boots - u["disc"]) > 0).mean()), lift_pp=rd, lift_lo=rlo, lift_hi=rhi,
                 relative=rd / u["fill_C"] if u["fill_C"] > 0 else np.nan)
        res[cohort] = u
    return res


# ---------------------------------------------------------------------------------------------------------------
# Section 3: visitor-level split
# ---------------------------------------------------------------------------------------------------------------
def visitor_table(b, ca, customers, hist, origin):
    """One row per exposed visitor (proxy: active in the 90 days before go-live or first seen in the window;
    ClassPass customers never see the pricer). Arm from customer_assignments.price_arm."""
    b = booking_columns(b)
    origin = pd.Timestamp(origin)
    h = hist[pd.to_datetime(hist["service_date"]) >= origin - pd.Timedelta(days=90)]
    active = set(h["customer_id"])
    fs = pd.to_datetime(customers["first_seen"])
    new = set(customers.loc[(fs >= origin) & (fs < origin + pd.Timedelta(days=PILOT_DAYS)), "customer_id"])
    cp = set(customers.loc[customers["plan"] == "classpass", "customer_id"])
    v = ca[ca["customer_id"].isin((active | new) - cp)][["customer_id", "price_arm"]].copy()
    w = b[b["web"] & b["booked"]]
    g = w.groupby("customer_id").agg(web_bk=("booking_id", "size"), web_gross=("gross", "sum"),
                                     web_disc=("disc", "sum"))
    v = v.set_index("customer_id").join(g).fillna({"web_bk": 0, "web_gross": 0.0, "web_disc": 0.0}).reset_index()
    v["treat"] = (v["price_arm"] == "pricer").astype(int)
    return v


def visitor_uplift(v):
    T, C = v[v["treat"] == 1], v[v["treat"] == 0]
    if len(T) == 0 or len(C) == 0:
        return None
    conv_T, conv_C = (T["web_bk"] > 0).mean(), (C["web_bk"] > 0).mean()
    rpv_T, rpv_C = T["web_gross"].sum() / len(T), C["web_gross"].sum() / len(C)
    gross = float(T["web_gross"].sum() - rpv_C * len(T))
    disc = float(T["web_disc"].sum())
    return dict(conv_T=conv_T, conv_C=conv_C, lift_pp=conv_T - conv_C, rpv_T=rpv_T, rpv_C=rpv_C,
                gross=gross, disc=disc, net=gross - disc, n_T=len(T), n_C=len(C))


def run_visitor(b, ca, customers, hist, origin, n_boot, seed):
    v = visitor_table(b, ca, customers, hist, origin)
    u = visitor_uplift(v)
    if u is None:
        return None
    boots = cluster_bootstrap(v, lambda x: (lambda r: None if r is None else r["gross"])(visitor_uplift(x)),
                              n_boot, seed)
    u.update(gross_lo=float(np.quantile(boots, 0.05)), gross_hi=float(np.quantile(boots, 0.95)),
             p_net_pos=float(((boots - u["disc"]) > 0).mean()))
    return u


# ---------------------------------------------------------------------------------------------------------------
# Scaling to the benchmark estimand and output rows
# ---------------------------------------------------------------------------------------------------------------
def to_row(sid, design, u, scale, headline_cohort=None):
    """Scale realised net uplift on treated units to all eligible units, per 30 days."""
    k = scale * MONTH
    est = u["net"] * k
    lo, hi = (u["gross_lo"] - u["disc"]) * k, (u["gross_hi"] - u["disc"]) * k
    return dict(studio_id=sid, design=design, estimate_monthly=round(est, 2), lo90=round(min(lo, hi), 2),
                hi90=round(max(lo, hi), 2), p_positive=round(u["p_net_pos"], 4))


def run_studio(job):
    root, sid, design, n_boot = job
    S = load_studio(root, sid, design)
    origin = S["meta"]["pilot_start"]
    seed = _seed("prod", sid, design)
    if design == "slot_8020":
        cap = S["schedule"][["slot_id", "capacity"]]
        r = run_slot(S["pilot"], S["slot_assignments"], cap, n_boot, seed)
        u = r.get("PP") or r.get("ITT")
        cohort = "PP" if r.get("PP") else ("ITT" if r.get("ITT") else None)
        if u is None:
            n = S["slot_assignments"]["arm"].value_counts().to_dict()
            return None, dict(studio_id=sid, design=design, status="not estimable",
                              reason=f"experiment slots by arm: {n or 'none'}")
        scale = (u["seats_T"] + u["seats_C"]) / u["seats_T"]
        diag = dict(studio_id=sid, design=design, status="ok", headline_cohort=cohort,
                    as_reported_net_pilot=u["net"], as_reported_gross_pilot=u["gross"], discount_cost=u["disc"],
                    fill_T=u["fill_T"], fill_C=u["fill_C"], lift_pp=u["lift_pp"], lift_lo=u["lift_lo"],
                    lift_hi=u["lift_hi"], relative_lift=u["relative"],
                    return_on_spend=u["gross"] / u["disc"] if u["disc"] > 0 else np.nan,
                    n_slots_T=u["n_T"], n_slots_C=u["n_C"], seats_T=u["seats_T"], seats_C=u["seats_C"],
                    scale_to_all_eligible=scale,
                    itt_net_pilot=r["ITT"]["net"] if r.get("ITT") else np.nan)
        return to_row(sid, design, u, scale), diag
    if design == "customer_5050":
        u = run_visitor(S["pilot"], S["customer_assignments"], S["customers"], S["bookings_history"], origin,
                        n_boot, seed)
        if u is None:
            return None, dict(studio_id=sid, design=design, status="not estimable", reason="empty arm")
        scale = (u["n_T"] + u["n_C"]) / u["n_T"]
        diag = dict(studio_id=sid, design=design, status="ok", as_reported_net_pilot=u["net"],
                    as_reported_gross_pilot=u["gross"], discount_cost=u["disc"], conv_T=u["conv_T"],
                    conv_C=u["conv_C"], lift_pp=u["lift_pp"], rpv_T=u["rpv_T"], rpv_C=u["rpv_C"],
                    n_visitors_T=u["n_T"], n_visitors_C=u["n_C"], scale_to_all_eligible=scale)
        return to_row(sid, design, u, scale), diag
    raise ValueError(design)


# ---------------------------------------------------------------------------------------------------------------
# Truth-free fake tests in pre-pricer history
# ---------------------------------------------------------------------------------------------------------------
def fake_studio(job):
    """Fake pilots in history. Slot design: pseudo at-risk slots = slot patterns (weekday, hour) whose web fill in
    the 8 weeks before the window is in the bottom 15%; split 80/20 at random. Visitor design: random 50/50
    customers. No treatment exists, so the right answer is $0."""
    root, sid, design, n_windows, n_boot = job
    S = load_studio(root, sid, None)
    hist = S["bookings_history"]
    sd = pd.to_datetime(hist["service_date"])
    sch = S["schedule"].copy()
    sch["d"] = pd.to_datetime(sch["service_date"])
    first, ps = sd.min(), pd.Timestamp(S["meta"]["pilot_start"])
    starts = pd.date_range(first + pd.Timedelta(days=56), ps - pd.Timedelta(days=PILOT_DAYS), freq="W-MON")
    if len(starts) > n_windows:
        starts = starts[np.unique(np.linspace(0, len(starts) - 1, n_windows).round().astype(int))]
    rng = np.random.default_rng(_seed("fakeprod", sid, design))
    rows = []
    bc = booking_columns(hist)
    for o in starts:
        win_b = hist[(sd >= o) & (sd < o + pd.Timedelta(days=PILOT_DAYS))]
        try:
            if design == "slot_8020":
                pre = sch[(sch.d >= o - pd.Timedelta(days=56)) & (sch.d < o)].copy()
                pb = bc[(sd >= o - pd.Timedelta(days=56)) & (sd < o) & bc.web & bc.booked].groupby("slot_id").size()
                pre["fill"] = pre["slot_id"].map(pb).fillna(0) / pre["capacity"]
                pre["pat"] = list(zip(pre.d.dt.dayofweek, pre.start_hour))
                pf = pre.groupby("pat")["fill"].mean()
                low = set(pf[pf <= pf.quantile(0.15)].index)
                win = sch[(sch.d >= o) & (sch.d < o + pd.Timedelta(days=PILOT_DAYS))].copy()
                win["pat"] = list(zip(win.d.dt.dayofweek, win.start_hour))
                ex = win[win["pat"].isin(low)][["slot_id", "service_date"]].copy()
                if len(ex) < 3:
                    continue
                ex["arm"] = np.where(rng.random(len(ex)) < 0.8, "treatment", "holdout")
                r = run_slot(win_b, ex, sch[["slot_id", "capacity"]], n_boot, _seed(sid, str(o)))
                u = r.get("PP") or r.get("ITT")
                if u is None:
                    continue
                scale = (u["seats_T"] + u["seats_C"]) / u["seats_T"]
            else:
                ca = S["customers"][["customer_id"]].copy()
                ca["price_arm"] = np.where(rng.random(len(ca)) < 0.5, "pricer", "baseline")
                u = run_visitor(win_b, ca, S["customers"], hist, o, n_boot, _seed(sid, str(o)))
                if u is None:
                    continue
                scale = (u["n_T"] + u["n_C"]) / u["n_T"]
            row = to_row(sid, design, u, scale)
            row["origin"] = str(o.date())
            rows.append(row)
        except Exception as e:  # keep going; report
            rows.append(dict(studio_id=sid, design=design, origin=str(o.date()), error=str(e)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m solver.production")
    ap.add_argument("mode", choices=["run", "fake"])
    ap.add_argument("--data", default="benchmark_data")
    ap.add_argument("--design", default="slot_8020,customer_5050")
    ap.add_argument("--studios", default=None)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    sids = a.studios.split(",") if a.studios else list(studios_table(a.data)["studio_id"])
    designs = a.design.split(",")
    import multiprocessing as mp
    from solver import production as P   # importable reference for spawned workers
    with mp.get_context("spawn").Pool(a.workers) as pool:
        if a.mode == "run":
            res = pool.map(P.run_studio, [(a.data, s, d, a.boot) for d in designs for s in sids], chunksize=1)
            pred = pd.DataFrame([r for r, _ in res if r is not None])
            diag = pd.DataFrame([dg for _, dg in res])
            out = a.out or "predictions/predictions_production.csv"
            pred.to_csv(out, index=False)
            diag.to_csv(out.replace(".csv", "_diagnostics.csv"), index=False)
            print(diag.groupby(["design", "status"]).size().to_string())
            print(f"wrote {out}")
        else:
            res = pool.map(P.fake_studio, [(a.data, s, d, a.windows, a.boot) for d in designs for s in sids],
                           chunksize=1)
            df = pd.DataFrame([r for rr in res for r in rr])
            out = a.out or "checks/fake_production.csv"
            df.to_csv(out, index=False)
            ok = df[df["estimate_monthly"].notna()]
            ok = ok.assign(cov=(ok.lo90 <= 0) & (ok.hi90 >= 0), fc=ok.p_positive > 0.95, fn=ok.p_positive < 0.05)
            print(ok.groupby("design").agg(windows=("cov", "size"), studios=("studio_id", "nunique"),
                                           mean_est=("estimate_monthly", "mean"),
                                           median_est=("estimate_monthly", "median"),
                                           coverage=("cov", "mean"), false_pos=("fc", "mean"),
                                           false_neg=("fn", "mean")).round(3).to_string())
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
