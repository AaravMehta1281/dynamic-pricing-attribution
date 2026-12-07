"""Spec Step 4: personal-offer effect from the customer holdout (real vs. ghost-targeted customers)."""
import numpy as np
import pandas as pd

PILOT_DAYS = 42


def customer_outcomes(bookings, customers, scale=30.0 / PILOT_DAYS):
    """Per-customer net spend (earned_net) and attended visits over the window, per 30 days."""
    g = bookings.groupby("customer_id").agg(z=("earned_net", "sum"),
                                            att=("status", lambda s: (s == "attended").sum()))
    g = g.reindex(customers).fillna(0.0)
    return g["z"].values * scale, g["att"].values * scale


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


def offer_alpha(st):
    """Offer alpha = (zT - zH) / zH with the spec's standard error. NaN when not estimable."""
    nT, nH, mT, mH = st["nT"], st["nH"], st["meanT"], st["meanH"]
    if nT < 3 or nH < 3 or mH <= 0:
        return np.nan, np.nan
    se = np.sqrt(st["sdT"] ** 2 / nT + st["sdH"] ** 2 / nH) / mH
    return (mT - mH) / mH, float(se)


def offer_data(S, design_pilot_bookings=None):
    """Targeted (real + ghost) customers, their arm, net spend and attendance. None if no offer experiment."""
    inc = S.get("incentive_decisions")
    ca = S.get("customer_assignments")
    if inc is None or ca is None or len(inc) == 0:
        return None
    cust = np.sort(inc["customer_id"].unique())
    arm = ca.set_index("customer_id")["offer_arm"].reindex(cust)
    # intent-to-treat: arm from the randomization record; fall back to the decision's sent flag
    sent_any = inc.groupby("customer_id")["sent"].max().reindex(cust)
    G = np.where(arm.notna(), (arm == "treatment").astype(int), sent_any.values).astype(int)
    bk = S["pilot"] if design_pilot_bookings is None else design_pilot_bookings
    z, att = customer_outcomes(bk, cust)
    st = group_stats(z, G)
    alpha, se = offer_alpha(st)
    sta = group_stats(att, G)
    # pre-period spend balance (90 days before go-live)
    h = S["bookings_history"]
    ps = pd.Timestamp(S["meta"]["pilot_start"])
    pre = h[pd.to_datetime(h["service_date"]) >= ps - pd.Timedelta(days=90)]
    zpre, _ = customer_outcomes(pre, cust, scale=30.0 / 90)
    return dict(customers=cust, G=G, z=z, att=att, stats=st, alpha=alpha, se=se, n_targeted=len(cust),
                att_diff=sta["meanT"] - sta["meanH"],
                pre_spend_T=float(zpre[G == 1].mean()) if (G == 1).any() else np.nan,
                pre_spend_H=float(zpre[G == 0].mean()) if (G == 0).any() else np.nan,
                n_sent_customers=int(inc.loc[inc.sent == 1, "customer_id"].nunique()))
