"""Daily outcomes by service date (earned_net, attended, capacity, exclusion flags)."""
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
LEVEL_DAYS = 56          # 8 weeks before go-live
YEAR = 364               # 52 weeks, keeps weekdays aligned
PILOT_DAYS = 42
MIN_HISTORY_FOR_SEASONAL = 700   # "< 2 years of history -> level only" (2 years = 730 days; allow a little slack)
N_BACKTEST = 10


def daily_frame(S, with_pilot=True):
    """One row per calendar date: earned_net (rev), attended (att), capacity (cap), exclusion flags."""
    cal = S["calendar"].copy()
    cal["date"] = pd.to_datetime(cal["date"])
    parts = [S["bookings_history"]]
    if with_pilot and "pilot" in S:
        parts.append(S["pilot"])
    b = pd.concat(parts, ignore_index=True)
    g = b.groupby("service_date").agg(rev=("earned_net", "sum"),
                                      att=("status", lambda s: (s == "attended").sum()))
    g.index = pd.to_datetime(g.index)
    cap = S["schedule"].groupby("service_date")["capacity"].sum()
    cap.index = pd.to_datetime(cap.index)
    df = cal.set_index("date")[["weekday", "holiday", "closed"]].join(g).join(cap.rename("cap"))
    df[["rev", "att", "cap"]] = df[["rev", "att", "cap"]].fillna(0.0)
    df["wd"] = df.index.dayofweek
    df["closed"] = (df["closed"].astype(int) == 1) | (df["cap"] <= 0)
    df["is_holiday"] = df["holiday"].notna()
    df["excluded"] = df["closed"] | df["is_holiday"]
    if not with_pilot:
        df = df[df.index < pd.Timestamp(S["meta"]["pilot_start"])]
    return df
