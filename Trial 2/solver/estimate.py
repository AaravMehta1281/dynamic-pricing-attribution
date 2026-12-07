"""Studio-only estimates (spec Steps 2-4, adapted to this benchmark).

* Day contrast (Step 2): r_d = actual / forecast - 1 regressed on a pricer-day indicator + one constant per week.
  Here offers are redeemable on pricer days only, so this contrast measures pricing AND offers together.
* Customer holdout (Step 4, re-purposed): offers can only be redeemed on pricer days, so their pricer-day effect is
  already inside the day contrast. The holdout is used for what the day contrast cannot see: how offers changed
  targeted customers' spend on NORMAL days (leakage: visits pulled toward pricer days, or won-back customers
  visiting on normal days too). It also gives a descriptive split of pricer-day uplift into offers vs pricing.
"""
import numpy as np
import pandas as pd


def ols_effect(y, B, block):
    """OLS of y on the pricer indicator + one constant per block. Returns (alpha, se, n)."""
    y, B, block = map(np.asarray, (y, B, block))
    keep = np.isfinite(y)
    y, B, block = y[keep], B[keep], block[keep]
    good = [b for b in np.unique(block) if 0 < B[block == b].mean() < 1]
    m = np.isin(block, good)
    y, B, block = y[m], B[m], block[m]
    n = len(y)
    if n < 4 or len(good) == 0:
        return np.nan, np.nan, n
    X = np.column_stack([B] + [(block == b).astype(float) for b in good])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    if dof < 1:
        return float(beta[0]), np.nan, n
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    return float(beta[0]), float(np.sqrt(cov[0, 0])), n


def day_contrast(w):
    """w: window table with columns B, rev, yhat, att, att_hat, excluded, week, date."""
    a = w[~w["excluded"]].copy()
    r = a["rev"] / a["yhat"] - 1
    alpha, se, n = ols_effect(r, a["B"], a["week"])
    dollar, dollar_se, _ = ols_effect(a["rev"] - a["yhat"], a["B"], a["week"])
    att_alpha, att_se, _ = ols_effect(a["att"] / a["att_hat"] - 1, a["B"], a["week"])
    out = dict(alpha=alpha, alpha_se=se, n_days=n, n_pricer=int(a["B"].sum()), n_normal=int((1 - a["B"]).sum()),
               dollar_per_day=dollar, dollar_per_day_se=dollar_se, att_alpha=att_alpha, att_alpha_se=att_se)
    sb, sn = a.loc[a.B == 1, "att"].mean(), a.loc[a.B == 0, "att"].mean()
    rb, rn = a.loc[a.B == 1, "rev"].mean(), a.loc[a.B == 0, "rev"].mean()
    pb, pn = (rb / sb if sb else np.nan), (rn / sn if sn else np.nan)
    out.update(gap_more_people=(sb - sn) * (pb + pn) / 2, gap_higher_price=(sb + sn) / 2 * (pb - pn))
    out["balance_pred_ratio"] = a.loc[a.B == 1, "yhat"].mean() / a.loc[a.B == 0, "yhat"].mean()
    allB = set(w.loc[w["B"] == 1, "date"])
    adj = a["date"].apply(lambda d: (d - pd.Timedelta(days=1)) in allB or (d + pd.Timedelta(days=1)) in allB)
    ra = r[a.B == 0]
    near, far = ra[adj[a.B == 0]], ra[~adj[a.B == 0]]
    out["spill_near_minus_far"] = float(near.mean() - far.mean()) if len(near) and len(far) else np.nan
    return out


def flagged_days(S, w):
    """Days with an owner promotion (logged, or visible as list_price below the schedule's regular price)."""
    flags = set()
    pl = S.get("promo_log")
    if pl is not None and len(pl):
        for _, p in pl.iterrows():
            for d in pd.date_range(p["start_date"], p["end_date"]):
                flags.add(d)
    if "pilot" in S:
        b = S["pilot"].merge(S["schedule"][["slot_id", "list_price"]].rename(columns={"list_price": "reg"}),
                             on="slot_id", how="left")
        promo = b[b["list_price"] < b["reg"] - 0.01]
        flags |= set(pd.to_datetime(promo["service_date"].unique()))
    return w["date"].isin(flags).values


# ---------------------------------------------------------------------------------------------------------------
# Customer holdout
# ---------------------------------------------------------------------------------------------------------------
def group_stats(z, G):
    z, G = np.asarray(z, float), np.asarray(G, int)
    st = {}
    for name, m in (("T", G == 1), ("H", G == 0)):
        x = z[m]
        n = len(x)
        mean = float(x.mean()) if n else 0.0
        st[f"n{name}"] = n
        st[f"mean{name}"] = mean
        st[f"ss{name}"] = float(((x - mean) ** 2).sum()) if n else 0.0
        st[f"sd{name}"] = float(x.std(ddof=1)) if n > 1 else 0.0
    return st


def rel_effect(st):
    """(zT - zH) / zH with the spec's standard error; NaN when not estimable."""
    nT, nH, mT, mH = st["nT"], st["nH"], st["meanT"], st["meanH"]
    if nT < 3 or nH < 3 or mH <= 0:
        return np.nan, np.nan
    return (mT - mH) / mH, float(np.sqrt(st["sdT"] ** 2 / nT + st["sdH"] ** 2 / nH) / mH)


def diff_effect(st):
    """Absolute difference in means (per targeted customer, $ over the pilot) and its standard error."""
    if st["nT"] < 2 or st["nH"] < 2:
        return np.nan, np.nan
    return st["meanT"] - st["meanH"], float(np.sqrt(st["sdT"] ** 2 / st["nT"] + st["sdH"] ** 2 / st["nH"]))


def offer_data(S, bookings, normal_dates, pricer_dates, inc=None, ca=None):
    """Targeted (real + ghost) customers, intent-to-treat arm, and their spend split by day type (totals over
    the pilot window, not per month)."""
    inc = S["incentive_decisions"] if inc is None else inc
    ca = S["customer_assignments"] if ca is None else ca
    if inc is None or len(inc) == 0:
        return None
    cust = np.sort(inc["customer_id"].unique())
    arm = ca.set_index("customer_id")["offer_arm"].reindex(cust)
    sent_any = inc.groupby("customer_id")["sent"].max().reindex(cust)
    G = np.where(arm.notna(), (arm == "treatment").astype(int), sent_any.values).astype(int)
    b = bookings.assign(sd=pd.to_datetime(bookings["service_date"]))

    def spend(dates):
        x = b[b["sd"].isin(dates)].groupby("customer_id")["earned_net"].sum()
        return x.reindex(cust).fillna(0.0).values
    zN, zB = spend(normal_dates), spend(pricer_dates)
    stN, stB = group_stats(zN, G), group_stats(zB, G)
    psi, psi_se = rel_effect(stN)
    dN, dN_se = diff_effect(stN)
    dB, dB_se = diff_effect(stB)
    nT = int((G == 1).sum())
    return dict(n_targeted=len(cust), n_treated=nT, n_holdout=int((G == 0).sum()), stats=stN, alpha=psi, se=psi_se,
                normal_diff_per_cust=dN, normal_diff_se=dN_se, normal_change_total=dN * nT if np.isfinite(dN) else 0.0,
                pricer_diff_per_cust=dB, pricer_diff_se=dB_se,
                offers_pricer_day_total=dB * nT if np.isfinite(dB) else np.nan,
                n_sent_customers=int(inc.loc[inc.sent == 1, "customer_id"].nunique()))
