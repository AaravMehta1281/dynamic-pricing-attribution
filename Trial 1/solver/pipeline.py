"""Orchestration: per-studio preparation (Steps 1-4), leave-one-out pooling, Bayesian fits (Step 5),
dollars (Step 6)."""
import zlib

import numpy as np
import pandas as pd

from . import bayes
from .daily import PILOT_DAYS, daily_frame, window_table
from .load import load_studio
from .offers import offer_data
from .pricing import flagged_days, pricing_estimates

MONTH = 30.0 / PILOT_DAYS

SETTINGS = {
    # spec: 4 chains x 2,000 draws after 1,500 tuning steps, target acceptance 0.95
    "final": dict(draws=2000, tune=1500, chains=4, target_accept=0.95),
    "dev": dict(draws=500, tune=500, chains=2, target_accept=0.95),
    "fake": dict(draws=400, tune=400, chains=2, target_accept=0.95),
}


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


# --------------------------------------------------------------------------------------------------------------
# Stage A: per-studio preparation
# --------------------------------------------------------------------------------------------------------------
def prepare_window(S, df, origin, B_by_date, offers, design, method=None):
    """Everything layer 2 needs for one (real or fake) pilot window."""
    w, info = window_table(df, origin, method=method)
    w["B"] = w["date"].map(B_by_date).fillna(0).astype(int)
    pr = pricing_estimates(w, design)
    return w, info, pr


def bayes_arrays(w, offers, info, design):
    from .pricing import block_of
    a = dict(y=w["rev"].values.astype(float), yhat=w["yhat"].values.astype(float),
             B=w["B"].values.astype(float), wk=block_of(w["week"].values, design).astype("int64"),
             mask=(~w["excluded"]).values.astype(float), pilot_on=1.0,
             sday_scale=float(max(bayes.PRIORS["day_min"], 2 * np.nan_to_num(info["sigma_bt"]))))
    if offers is not None:
        st = offers["stats"]
        a.update(nT=float(st["nT"]), mT=st["meanT"], ssT=st["ssT"], nH=float(st["nH"]), mH=st["meanH"],
                 ssH=st["ssH"], h0=st["meanH"], h_sd=float(max(20.0, 0.5 * abs(st["meanH"]))),
                 scust_scale=float(2 * max(st["sdH"], st["sdT"], 1.0)))
    return a


def prepare(root, sid, design):
    S = load_studio(root, sid, design)
    meta = S["meta"]
    df = daily_frame(S)
    origin = pd.Timestamp(meta["pilot_start"])
    da = S["day_assignments"]
    B_by_date = dict(zip(pd.to_datetime(da["service_date"]), (da["arm"] == "pricer").astype(int)))
    offers = offer_data(S)
    w, info, pr = prepare_window(S, df, origin, B_by_date, offers, design)
    warn = []
    flags = flagged_days(S, w)
    w["flagged"] = flags
    nflag = int((flags & ~w["excluded"].values).sum())
    if nflag:
        from .pricing import ols_effect, block_of
        a = w[~w["excluded"] & ~w["flagged"]]
        pr["alpha_unflagged"], pr["alpha_unflagged_se"], _ = ols_effect(
            a["rev"] / a["yhat"] - 1, a["B"], block_of(a["week"], design))
        warn.append(f"{nflag} analysed day(s) with an owner promotion")
    # offer-leakage check: pricing effect using only offer-holdout customers' revenue
    if offers is not None:
        hold = set(S["customer_assignments"].loc[lambda x: x.offer_arm == "holdout", "customer_id"])
        S2 = dict(S)
        S2["bookings_history"] = S["bookings_history"][S["bookings_history"].customer_id.isin(hold)]
        S2["pilot"] = S["pilot"][S["pilot"].customer_id.isin(hold)]
        w2, _ = window_table(daily_frame(S2), origin, method="level", att=False)
        w2["B"] = w["B"].values
        pr["alpha_holdout_only"] = pricing_estimates(w2.assign(att=1.0, att_hat=1.0), design)["alpha"]
    # pre-booked seats (booked before go-live at baseline prices)
    p = S["pilot"]
    pre = (pd.to_datetime(p["booked_at"]) < origin) & (p["status"] != "cancelled")
    pr["prebooked_share"] = float(pre.mean())
    # warnings
    if info["history_days"] < 700:
        warn.append(f"short history ({info['history_days']} days): level-only prediction")
    if pr["n_days"] < 30:
        warn.append(f"only {pr['n_days']} analysable days")
    if offers is not None:
        if offers["n_targeted"] < 40:
            warn.append(f"few targeted customers ({offers['n_targeted']})")
        if not np.isfinite(offers["alpha"]):
            warn.append("offer alpha not estimable (holdout spend <= 0 or tiny groups)")
    sig = info["sigma_bt"] if np.isfinite(info["sigma_bt"]) else 0.15
    pr["precision90"] = 1.645 * sig * np.sqrt(1 / max(pr["n_pricer"], 1) + 1 / max(pr["n_normal"], 1))
    if pr["precision90"] > 0.05:
        warn.append(f"pilot-alone precision +/-{100 * pr['precision90']:.1f} pts (> 5)")
    if abs(pr["balance_pred_ratio"] - 1) > 0.10:
        warn.append(f"arm imbalance in predicted revenue (ratio {pr['balance_pred_ratio']:.2f})")
    base_month = float(w["base_hat"].sum() * MONTH)
    att_base_month = float(w["att_base_hat"].sum() * MONTH)
    est_book = pr["att_alpha"] * att_base_month
    if offers is not None:
        est_book += offers["att_diff"] * offers["n_targeted"]
    pilot_only_dollars = pr["alpha"] * base_month + (
        (offers["stats"]["meanT"] - offers["stats"]["meanH"]) * offers["n_targeted"] if offers else 0.0)
    return dict(sid=sid, design=design, meta=meta, w=w[["date", "week", "B", "rev", "yhat", "base_hat",
                                                        "excluded", "flagged"]],
                info=info, pricing=pr, offers=None if offers is None else
                {k: v for k, v in offers.items() if k not in ("customers", "z", "att", "G")},
                warnings=warn, base_month=base_month, est_bookings_monthly=float(est_book),
                quick_dollars=float(pilot_only_dollars), arrays=bayes_arrays(w, offers, info, design))


# --------------------------------------------------------------------------------------------------------------
# Stage C: Bayesian fits + dollars
# --------------------------------------------------------------------------------------------------------------
def dollars(fitres, prep, use_w=True):
    th = fitres["theta"]
    wk = prep["arrays"]["wk"]
    base = prep["w"]["base_hat"].values
    if use_w:
        W = fitres["w"][..., wk]                       # (chains, draws, 42)
        lam = fitres["lam"][..., None]
        base_m = (base * (1 + lam) * (1 + W)).sum(-1) * MONTH
    else:
        base_m = np.full(th.shape, base.sum() * MONTH)
    D = th * base_m
    if prep["offers"] is not None and "phi" in fitres:
        D = D + fitres["phi"] * fitres["h"] * prep["offers"]["n_targeted"]
    return D


def summarize(D):
    import arviz as az
    flat = D.ravel()
    return dict(estimate_monthly=float(np.median(flat)), lo90=float(np.quantile(flat, 0.05)),
                hi90=float(np.quantile(flat, 0.95)), p_positive=float((flat > 0).mean()),
                rhat_D=float(az.rhat(D)) if D.shape[0] > 1 else np.nan, ess_D=float(az.ess(D)))


def pooled_inputs(prep, others, fam_idx, typ_idx, cmean):
    J = len(others)
    yth = np.array([o["pricing"]["alpha"] for o in others], float)
    sth = np.array([o["pricing"]["alpha_se"] for o in others], float)
    wth = (np.isfinite(yth) & np.isfinite(sth) & (sth > 0)).astype(float)
    a = dict(yth=np.where(wth > 0, yth, 0.0), sth=np.where(wth > 0, sth, 1.0), wth=wth,
             fam=np.array([fam_idx[o["meta"]["family"]] for o in others], "int64"),
             typ=np.array([typ_idx[o["meta"]["business_type"]] for o in others], "int64"),
             c=np.array([np.log2(o["meta"]["city_population"]) - cmean for o in others]),
             famX=np.array([fam_idx[prep["meta"]["family"]]], "int64"),
             typX=np.array([typ_idx[prep["meta"]["business_type"]]], "int64"),
             cX=np.array([np.log2(prep["meta"]["city_population"]) - cmean]))
    if prep["offers"] is not None:
        yph = np.array([o["offers"]["alpha"] if o["offers"] else np.nan for o in others], float)
        sph = np.array([o["offers"]["se"] if o["offers"] else np.nan for o in others], float)
        wph = (np.isfinite(yph) & np.isfinite(sph) & (sph > 0)).astype(float)
        a.update(yph=np.where(wph > 0, yph, 0.0), sph=np.where(wph > 0, sph, 1.0), wph=wph)
    return a, J


def converged(fr, n_draws_total, strict):
    rh = max(fr["rhat"].values()) if fr["rhat"] else np.nan
    es = min(fr["ess"].values()) if fr["ess"] else np.nan
    div_ok = fr["divergences"] <= 0.001 * n_draws_total
    ok = (rh < 1.01) and div_ok and (es > 400 or not strict)
    return ok, rh, es


def run_fit(cache, kind, prep, data, setting, seed, nfam=1, ntype=1, J=1):
    offers = prep["offers"] is not None
    model = cache.get(kind, offers, nfam, ntype, J)
    cfg = dict(SETTINGS[setting])
    strict = setting == "final"
    fr = bayes.fit(model, data, seed=seed, **cfg)
    ok, rh, es = converged(fr, cfg["draws"] * cfg["chains"], strict)
    refit = False
    if not ok:
        cfg["target_accept"] = 0.99
        fr = bayes.fit(model, data, seed=seed + 1, **cfg)
        ok, rh, es = converged(fr, cfg["draws"] * cfg["chains"], strict)
        refit = True
    fr.update(ok=ok, rhat_max=rh, ess_min=es, refit=refit)
    return fr


_CACHE = None


def _cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = bayes.ModelCache()
    return _CACHE


def fit_studio(job):
    """job = (prep, others, fam_idx, typ_idx, cmean, setting). Returns result dict."""
    prep, others, fam_idx, typ_idx, cmean, setting = job
    cache = _cache()
    base = prep["arrays"]
    sid, design = prep["sid"], prep["design"]
    res = dict(sid=sid, design=design)
    # pilot-only (skeptical prior only) and its harsher-prior refit
    fr = run_fit(cache, "pilot", prep, dict(base, mu_sd=bayes.PRIORS["mu_sd"]), setting, seed_for(sid, design, "pilot"))
    res["pilot"] = (summarize(dollars(fr, prep)), fr)
    frh = run_fit(cache, "pilot", prep, dict(base, mu_sd=bayes.HARSH_MU_SD), setting, seed_for(sid, design, "pilot_h"))
    res["pilot_harsh"] = (summarize(dollars(frh, prep)), frh)
    if others is not None:
        pin, J = pooled_inputs(prep, others, fam_idx, typ_idx, cmean)
        kw = dict(nfam=len(fam_idx), ntype=len(typ_idx), J=J)
        d = dict(base, **pin, mu_sd=bayes.PRIORS["mu_sd"])
        fp = run_fit(cache, "pooled", prep, d, setting, seed_for(sid, design, "pooled"), **kw)
        res["pooled"] = (summarize(dollars(fp, prep)), fp)
        fph = run_fit(cache, "pooled", prep, dict(d, mu_sd=bayes.HARSH_MU_SD), setting,
                      seed_for(sid, design, "pooled_h"), **kw)
        res["pooled_harsh"] = (summarize(dollars(fph, prep)), fph)
        fpo = run_fit(cache, "pooled", prep, dict(d, pilot_on=0.0), setting, seed_for(sid, design, "prior"), **kw)
        res["prior_only"] = (summarize(dollars(fpo, prep, use_w=False)), fpo)
    # drop heavy arrays except what the report needs
    for k in list(res):
        if isinstance(res[k], tuple):
            s, f = res[k]
            keep = {kk: f[kk] for kk in ("divergences", "n_draws", "rhat", "ess", "ok", "rhat_max", "ess_min", "refit")}
            for kk in ("theta", "phi", "th_prior_mean"):
                if kk in f:
                    keep[kk + "_mean"] = float(np.mean(f[kk]))
                    keep[kk + "_sd"] = float(np.std(f[kk]))
            res[k] = (s, keep)
    return res
