"""Spec Steps 2-3: pricing effect from randomized days, plus the spec's validation checks."""
import numpy as np
import pandas as pd


def block_of(week, design):
    """Fixed-effect block. Week designs randomize whole weeks, so a week constant would absorb the
    treatment; there the comparison is made within each pair of weeks (1-2, 3-4, 5-6) instead."""
    week = np.asarray(week)
    return week // 2 if design == "week_pairs" else week


def ols_effect(y, B, block):
    """OLS of y on the pricer indicator + one constant per block. Returns (alpha, se, n)."""
    y, B, block = map(np.asarray, (y, B, block))
    keep = np.isfinite(y)
    y, B, block = y[keep], B[keep], block[keep]
    # keep only blocks that contain both arms (others carry no information on alpha)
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


def pricing_estimates(w, design):
    """w: window table with columns B (0/1), rev, yhat, att, att_hat, excluded, week."""
    a = w[~w["excluded"]].copy()
    blk = block_of(a["week"], design)
    r = a["rev"] / a["yhat"] - 1
    alpha, se, n = ols_effect(r, a["B"], blk)
    dollar, dollar_se, _ = ols_effect(a["rev"] - a["yhat"], a["B"], blk)
    att_alpha, att_se, _ = ols_effect(a["att"] / a["att_hat"] - 1, a["B"], blk)
    out = dict(alpha=alpha, alpha_se=se, n_days=n, n_pricer=int(a["B"].sum()), n_normal=int((1 - a["B"]).sum()),
               dollar_per_day=dollar, dollar_per_day_se=dollar_se, att_alpha=att_alpha, att_alpha_se=att_se)
    # Step 3: where the gain came from (raw gap, seats x price)
    sb, sn = a.loc[a.B == 1, "att"].mean(), a.loc[a.B == 0, "att"].mean()
    rb, rn = a.loc[a.B == 1, "rev"].mean(), a.loc[a.B == 0, "rev"].mean()
    pb, pn = (rb / sb if sb else np.nan), (rn / sn if sn else np.nan)
    out.update(gap_more_people=(sb - sn) * (pb + pn) / 2, gap_higher_price=(sb + sn) / 2 * (pb - pn))
    # balance: predicted revenue by arm
    out["balance_pred_ratio"] = a.loc[a.B == 1, "yhat"].mean() / a.loc[a.B == 0, "yhat"].mean()
    # spillover: surprise on normal days adjacent to a pricer day vs other normal days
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
