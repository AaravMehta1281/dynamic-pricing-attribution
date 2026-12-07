"""Slot-level holdout measurement from the pricer's existing production spec (copied unchanged from Trial 1's
solver/production.py, section 2 and 4-6 only): web-gated numerator, capacity-weighted seat fill (v1.4),
counterfactual = control fill x treatment seat exposure x per-seat value, net = gross - redeemed incentive cost,
cluster bootstrap over slots within arm."""
import zlib

import numpy as np
import pandas as pd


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
