"""Orchestration: preparation (forecast, studio-only estimates), Bayesian fits (pilot-only and leave-one-out
pooled), and conversion of posterior draws into the pilot's pricer-day uplift in dollars."""
import zlib

import numpy as np
import pandas as pd

from . import bayes
from .daily import daily_frame
from .estimate import day_contrast, flagged_days, offer_data
from .load import load_studio
from .pool import pooled_inputs
from .predict import window_table

SETTINGS = {
    # spec: 4 chains x 2,000 draws after 1,500 tuning steps, target acceptance 0.95
    "final": dict(draws=2000, tune=1500, chains=4, target_accept=0.95),
    "dev": dict(draws=500, tune=500, chains=2, target_accept=0.95),
    "fake": dict(draws=400, tune=400, chains=2, target_accept=0.95),
}


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


# --------------------------------------------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------------------------------------------
def bayes_arrays(w, offers, info):
    a = dict(y=w["rev"].values.astype(float), yhat=w["yhat"].values.astype(float),
             B=w["B"].values.astype(float), wk=w["week"].values.astype("int64"),
             mask=(~w["excluded"]).values.astype(float), pilot_on=1.0,
             sday_scale=float(max(bayes.PRIORS["day_min"], 2 * np.nan_to_num(info["sigma_bt"]))))
    if offers is not None:
        st = offers["stats"]
        a.update(nT=float(st["nT"]), mT=st["meanT"], ssT=st["ssT"], nH=float(st["nH"]), mH=st["meanH"],
                 ssH=st["ssH"], h0=st["meanH"], h_sd=float(max(20.0, 0.5 * abs(st["meanH"]))),
                 scust_scale=float(2 * max(st["sdH"], st["sdT"], 1.0)))
    return a


def scaling(w, offers):
    """Quantities that turn theta / psi draws into dollars."""
    openB = (w["B"] == 1) & ~w["closed"]
    openN = (w["B"] == 0) & ~w["closed"]
    ratio = float(w.loc[openB, "base_hat"].sum() / w.loc[openN, "base_hat"].sum()) if openN.any() else 1.0
    return dict(pricer_rev=w.loc[openB, "rev"].values.astype(float), ratio_BN=ratio,
                n_treated=offers["n_treated"] if offers else 0)


def assemble(S, w, info, offers, warn):
    """Studio-only estimates, warnings and arrays for one (real or fake) pilot window."""
    con = day_contrast(w)
    sc = scaling(w, offers)
    if info["history_days"] < 700:
        warn.append(f"short history ({info['history_days']} days): level-only forecast")
    if con["n_days"] < 30:
        warn.append(f"only {con['n_days']} analysable days")
    sig = info["sigma_bt"] if np.isfinite(info["sigma_bt"]) else 0.15
    con["precision90"] = 1.645 * sig * np.sqrt(1 / max(con["n_pricer"], 1) + 1 / max(con["n_normal"], 1))
    if con["precision90"] > 0.05:
        warn.append(f"pilot-alone precision +/-{100 * con['precision90']:.1f} pts (> 5)")
    if abs(con["balance_pred_ratio"] - 1) > 0.10:
        warn.append(f"arm imbalance in predicted revenue (ratio {con['balance_pred_ratio']:.2f})")
    if offers is not None:
        if offers["n_targeted"] < 40:
            warn.append(f"few targeted customers ({offers['n_targeted']})")
        if not np.isfinite(offers["alpha"]):
            warn.append("normal-day offer leakage not estimable (holdout spend <= 0 or tiny groups)")
    # studio-only point estimate of the uplift (no Bayes): contrast on pricer-day revenue + leakage correction
    a = con["alpha"]
    leak = offers["normal_change_total"] if offers else 0.0
    quick = float(np.nansum(sc["pricer_rev"] * a / (1 + a))) + leak * sc["ratio_BN"] if np.isfinite(a) else np.nan
    return dict(contrast=con, scale=sc, warnings=warn, quick_uplift=quick, quick_leak=leak,
                arrays=bayes_arrays(w, offers, info),
                w=w[["date", "week", "B", "rev", "yhat", "base_hat", "excluded", "closed"]])


def prepare(root, sid):
    S = load_studio(root, sid)
    meta = S["meta"]
    df = daily_frame(S)
    origin = pd.Timestamp(meta["pilot_start"])
    w, info = window_table(df, origin)
    da = S["day_assignments"]
    arm = dict(zip(pd.to_datetime(da["service_date"]), (da["arm"] == "pricer").astype(int)))
    w["B"] = w["date"].map(arm).fillna(0).astype(int)
    open_ = ~w["closed"]
    offers = offer_data(S, S["pilot"], set(w.loc[open_ & (w.B == 0), "date"]), set(w.loc[open_ & (w.B == 1), "date"]))
    warn = []
    flags = flagged_days(S, w)
    nflag = int((flags & ~w["excluded"].values).sum())
    out = assemble(S, w, info, offers, warn)
    con = out["contrast"]
    if nflag:
        from .estimate import ols_effect
        a = w[~w["excluded"] & ~flags]
        con["alpha_unflagged"], con["alpha_unflagged_se"], _ = ols_effect(a["rev"] / a["yhat"] - 1, a["B"], a["week"])
        warn.append(f"{nflag} analysed day(s) with an owner promotion")
    p = S["pilot"]
    con["prebooked_share"] = float(((pd.to_datetime(p["booked_at"]) < origin) & (p["status"] != "cancelled")).mean())
    out.update(sid=sid, meta=meta, info=info,
               offers=None if offers is None else {k: v for k, v in offers.items()})
    return out


# --------------------------------------------------------------------------------------------------------------
# Posterior draws -> dollars
# --------------------------------------------------------------------------------------------------------------
def dollars(fr, prep):
    """Returns (uplift, total) draw arrays, shape (chains, draws).

    uplift = sum over open pricer days of actual * theta / (1 + theta)       [pricer-day revenue minus counterfactual]
             + normal-day offer change * (pricer-day base / normal-day base)  [the contrast subtracted normal days that
                                                                              the pricer itself moved; add it back]
    total  = uplift + normal-day offer change                                 [all pilot days]
    """
    th = fr["theta"]
    sc = prep["scale"]
    up = (sc["pricer_rev"][None, None, :] * (th / (1 + th))[..., None]).sum(-1)
    if prep["offers"] is not None and "phi" in fr:
        normal_change = fr["phi"] * fr["h"] * sc["n_treated"]
    else:
        normal_change = np.zeros_like(th)
    uplift = up + normal_change * sc["ratio_BN"]
    return uplift, uplift + normal_change


def summarize(D):
    import arviz as az
    flat = D.ravel()
    return dict(est=float(np.median(flat)), lo90=float(np.quantile(flat, 0.05)), hi90=float(np.quantile(flat, 0.95)),
                p_positive=float((flat > 0).mean()), ess=float(az.ess(D)) if D.shape[0] > 1 else np.nan)


def converged(fr, n_draws_total, strict):
    rh = max(fr["rhat"].values()) if fr["rhat"] else np.nan
    es = min(fr["ess"].values()) if fr["ess"] else np.nan
    ok = (rh < 1.01) and (fr["divergences"] <= 0.001 * n_draws_total) and (es > 400 or not strict)
    return ok, rh, es


def run_fit(cache, kind, prep, data, setting, seed, nfam=1, ntype=1, J=1):
    model = cache.get(kind, prep["offers"] is not None, nfam, ntype, J)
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


def _summ(fr, prep):
    up, tot = dollars(fr, prep)
    s = summarize(up)
    t = summarize(tot)
    s.update(total_est=t["est"], total_lo90=t["lo90"], total_hi90=t["hi90"])
    keep = {k: fr[k] for k in ("divergences", "n_draws", "rhat", "ess", "ok", "rhat_max", "ess_min", "refit")}
    for k in ("theta", "phi"):
        if k in fr:
            keep[k + "_mean"], keep[k + "_sd"] = float(np.mean(fr[k])), float(np.std(fr[k]))
    return s, keep


def fit_studio(job):
    """job = (prep, others, fam_idx, typ_idx, cmean, setting)."""
    prep, others, fam_idx, typ_idx, cmean, setting = job
    cache = _cache()
    base = prep["arrays"]
    sid = prep["sid"]
    res = dict(sid=sid)
    fr = run_fit(cache, "pilot", prep, dict(base, mu_sd=bayes.PRIORS["mu_sd"]), setting, seed_for(sid, "pilot"))
    res["pilot"] = _summ(fr, prep)
    fr = run_fit(cache, "pilot", prep, dict(base, mu_sd=bayes.HARSH_MU_SD), setting, seed_for(sid, "pilot_h"))
    res["pilot_harsh"] = _summ(fr, prep)
    if others is not None:
        pin, J = pooled_inputs(prep, others, fam_idx, typ_idx, cmean)
        kw = dict(nfam=len(fam_idx), ntype=len(typ_idx), J=J)
        d = dict(base, **pin, mu_sd=bayes.PRIORS["mu_sd"])
        fr = run_fit(cache, "pooled", prep, d, setting, seed_for(sid, "pooled"), **kw)
        res["pooled"] = _summ(fr, prep)
        fr = run_fit(cache, "pooled", prep, dict(d, mu_sd=bayes.HARSH_MU_SD), setting, seed_for(sid, "pooled_h"), **kw)
        res["pooled_harsh"] = _summ(fr, prep)
        fr = run_fit(cache, "pooled", prep, dict(d, pilot_on=0.0), setting, seed_for(sid, "prior"), **kw)
        res["prior_only"] = _summ(fr, prep)
    return res
