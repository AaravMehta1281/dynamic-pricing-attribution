"""Spec Step 1: daily outcomes and the historical prediction of each day.

Prediction = level x seasonal factor x seat ratio (or level only / last year's same day,
whichever has the smallest average miss in a backtest using only data before the origin).
"""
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


class Predictor:
    """Builds Step-1 predictions for `col` using only rows strictly before `origin`."""

    def __init__(self, df, col, origin):
        self.col = col
        self.origin = pd.Timestamp(origin)
        self.full = df
        self.h = df[df.index < self.origin]
        self.first = self.h.index.min()
        ok = self.h[~self.h["excluded"]]
        self.ok = ok
        base = ok[ok.index >= self.origin - LEVEL_DAYS * DAY]
        self.level = base.groupby("wd")[col].mean()
        self.seats = base.groupby("wd")["cap"].mean()
        self.floor = max(0.05 * float(base[col].mean()) if len(base) else 0.0, 1e-6)
        self.history_days = (self.origin - self.first).days

    # ---- availability -------------------------------------------------------------
    def available(self, method, origin=None):
        o = self.origin if origin is None else origin
        if method == "level":
            return True
        if method == "seasonal":
            return o - (YEAR + LEVEL_DAYS) * DAY >= self.first
        if method == "lastyear":
            return o - YEAR * DAY >= self.first
        raise ValueError(method)

    # ---- pieces ----------------------------------------------------------------------
    def _level_at(self, origin):
        base = self.ok[(self.ok.index >= origin - LEVEL_DAYS * DAY) & (self.ok.index < origin)]
        return base.groupby("wd")[self.col].mean(), base.groupby("wd")["cap"].mean()

    def _seasonal_factor(self, origin, d):
        wi = (d - origin).days // 7
        ratios = []
        for k in (1, 2):
            b0 = origin - k * YEAR * DAY
            if b0 - LEVEL_DAYS * DAY < self.first:
                continue
            lv_k, _ = self._level_at(b0)
            ws = b0 + 7 * wi * DAY
            wk = self.ok[(self.ok.index >= ws) & (self.ok.index < ws + 7 * DAY) & (self.ok.index < origin)]
            vals = [r[self.col] / lv_k[r["wd"]] for _, r in wk.iterrows()
                    if r["wd"] in lv_k.index and lv_k[r["wd"]] > 0]
            if vals:
                ratios.append(float(np.mean(vals)))
        return float(np.mean(ratios)) if ratios else 1.0

    def predict(self, dates, method, origin=None):
        """Prediction for each date (ignores exclusion: closed/holiday handling is the caller's job)."""
        o = self.origin if origin is None else pd.Timestamp(origin)
        lv, seats = (self.level, self.seats) if origin is None else self._level_at(o)
        allmean = float(lv.mean()) if len(lv) else 0.0
        out = []
        for d in dates:
            wd = d.dayofweek
            L = lv.get(wd, np.nan)
            if not np.isfinite(L):
                L = allmean
            cap_d = self.full.at[d, "cap"] if d in self.full.index else 0.0
            sr = cap_d / seats[wd] if wd in seats.index and seats[wd] > 0 else 1.0
            yhat = L * sr
            if method == "seasonal":
                yhat *= self._seasonal_factor(o, d)
            elif method == "lastyear":
                p = d - YEAR * DAY
                if p in self.ok.index and self.ok.at[p, "cap"] > 0:
                    yhat = self.ok.at[p, self.col] * cap_d / self.ok.at[p, "cap"]
            out.append(max(yhat, self.floor))
        return pd.Series(out, index=pd.DatetimeIndex(dates))

    # ---- backtest / method choice ----------------------------------------------------------
    def backtest(self):
        """Rolling 42-day windows inside the last year before origin.

        Returns (chosen method, residuals r of chosen method, table of average misses)."""
        cands = ["level"]
        if self.history_days >= MIN_HISTORY_FOR_SEASONAL:
            cands += [m for m in ("lastyear", "seasonal") if self.available(m)]
        windows = []
        for j in range(N_BACKTEST):
            ob = self.origin - (PILOT_DAYS + 28 * j) * DAY
            if ob - LEVEL_DAYS * DAY < self.first:
                break
            if all(self.available(m, ob) for m in cands):
                windows.append(ob)
        miss, resid = {}, {}
        for m in cands:
            rs = []
            for ob in windows:
                days = self.ok[(self.ok.index >= ob) & (self.ok.index < ob + PILOT_DAYS * DAY)].index
                if len(days) == 0:
                    continue
                yh = self.predict(days, m, origin=ob)
                rs.append(self.ok.loc[days, self.col].values / yh.values - 1)
            if rs:
                r = np.concatenate(rs)
                resid[m] = r
                miss[m] = float(np.mean(np.abs(r)))
        if not miss:
            return "level", np.array([]), miss
        best = min(miss, key=miss.get)
        return best, resid[best], miss

    def holiday_factors(self):
        """Holiday-to-holiday matching: average (actual / same-weekday nearby normal level) per holiday name."""
        hol = self.h[self.h["is_holiday"] & ~self.h["closed"]]
        fac = {}
        for name, grp in hol.groupby("holiday"):
            rs = []
            for d, r in grp.iterrows():
                near = self.ok[(self.ok["wd"] == r["wd"]) & (abs((self.ok.index - d).days) <= 28)]
                if len(near) and near[self.col].mean() > 0:
                    rs.append(r[self.col] / near[self.col].mean())
            if rs:
                fac[name] = float(np.clip(np.mean(rs), 0.2, 2.0))
        return fac


def window_table(df, origin, col="rev", method=None, att=True):
    """Prediction table for the 42-day window starting at `origin` (pilot or fake pilot).

    Returns (table, info). Table columns: date, wd, week, rev, att, yhat, att_hat, excluded, closed, holiday,
    base_hat (pricer-off expectation for every open day, holiday-adjusted, used for dollar scaling)."""
    origin = pd.Timestamp(origin)
    P = Predictor(df, col, origin)
    if method is None:
        chosen, resid, miss = P.backtest()
    else:
        chosen, resid, miss = method, np.array([]), {}
    dates = pd.date_range(origin, periods=PILOT_DAYS, freq="D")
    w = df.loc[dates].copy()
    w["yhat"] = P.predict(dates, chosen).values
    hf = P.holiday_factors()
    w["hol_factor"] = [hf.get(h, 1.0) if isinstance(h, str) else 1.0 for h in w["holiday"]]
    w["base_hat"] = np.where(w["closed"], 0.0, w["yhat"] * w["hol_factor"])
    if att:
        Pa = Predictor(df, "att", origin)
        ch_a = chosen if Pa.available(chosen) else "level"
        w["att_hat"] = Pa.predict(dates, ch_a).values
        w["att_base_hat"] = np.where(w["closed"], 0.0, w["att_hat"] * w["hol_factor"])
    w["week"] = ((w.index - origin).days // 7).astype(int)
    sigma_bt = float(np.std(resid, ddof=1)) if len(resid) > 5 else np.nan
    info = dict(method=chosen, backtest_miss=miss, sigma_bt=sigma_bt, history_days=P.history_days,
                n_backtest_days=len(resid))
    return w.reset_index(names="date"), info
