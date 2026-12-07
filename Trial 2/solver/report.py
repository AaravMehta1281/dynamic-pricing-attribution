"""Output rows: predictions (pooled), predictions_pilot_only, diagnostics."""
import numpy as np


def prediction_row(prep, s):
    r = lambda v: round(float(v), 2)  # noqa: E731
    return dict(studio_id=prep["sid"], uplift_estimate=r(s["est"]), lo90=r(s["lo90"]), hi90=r(s["hi90"]),
                p_positive=round(s["p_positive"], 4), total_estimate=r(s["total_est"]),
                total_lo90=r(s["total_lo90"]), total_hi90=r(s["total_hi90"]))


def diagnostics_row(prep, res):
    con, info, of = prep["contrast"], prep["info"], prep["offers"]
    fits = {k: v for k, v in res.items() if isinstance(v, tuple)}
    row = dict(studio_id=prep["sid"], business_type=prep["meta"]["business_type"], family=prep["meta"]["family"],
               history_days=info["history_days"], forecast_method=info["method"], backtest_sigma=info["sigma_bt"],
               n_days_analysed=con["n_days"], n_pricer_days=con["n_pricer"], n_normal_days=con["n_normal"],
               pricer_day_revenue=float(prep["scale"]["pricer_rev"].sum()), ratio_pricer_to_normal=prep["scale"]["ratio_BN"],
               pilot_alpha=con["alpha"], pilot_alpha_se=con["alpha_se"], pilot_precision90=con["precision90"],
               quick_uplift=prep["quick_uplift"], quick_leakage_normal_days=prep["quick_leak"],
               n_targeted=of["n_targeted"] if of else 0, n_offer_treated=of["n_treated"] if of else 0,
               n_offer_holdout=of["n_holdout"] if of else 0,
               psi_normal_day=of["alpha"] if of else np.nan, psi_se=of["se"] if of else np.nan,
               offers_pricer_day_total=of["offers_pricer_day_total"] if of else np.nan)
    for k, (s, f) in fits.items():
        row[f"{k}_est"], row[f"{k}_lo90"], row[f"{k}_hi90"] = s["est"], s["lo90"], s["hi90"]
        row[f"{k}_p_positive"] = s["p_positive"]
        row[f"{k}_theta_mean"], row[f"{k}_theta_sd"] = f.get("theta_mean"), f.get("theta_sd")
        if "phi_mean" in f:
            row[f"{k}_psi_mean"] = f["phi_mean"]
    warn = list(prep["warnings"])
    if "prior_only" in fits:
        f = fits["prior_only"][1]
        pm_, psd = f["theta_mean"], f["theta_sd"]
        row["prior_theta_mean"], row["prior_theta_sd"] = pm_, psd
        se = con["alpha_se"]
        if np.isfinite(se) and se > 0:
            row["prior_share_theta"] = (1 / psd ** 2) / (1 / psd ** 2 + 1 / se ** 2)
            z = (con["alpha"] - pm_) / np.sqrt(psd ** 2 + se ** 2)
            row["loo_prior_check_z"], row["loo_in_prior90"] = z, bool(abs(z) < 1.645)
    if "pooled" in fits:
        sp, sq = fits["pilot"][0], fits["pooled"][0]
        dis = not (sq["lo90"] <= sp["est"] <= sq["hi90"]) or not (sp["lo90"] <= sq["est"] <= sp["hi90"])
        row["pooled_vs_pilot_disagree"] = dis
        if dis:
            warn.append("pooled and pilot-only estimates disagree strongly")
    for main in ("pooled", "pilot"):
        if main in fits and f"{main}_harsh" in fits:
            dp = fits[f"{main}_harsh"][0]["p_positive"] - fits[main][0]["p_positive"]
            row[f"{main}_harsh_delta_p"] = dp
            if abs(dp) > 0.10:
                warn.append(f"{main}: pilot alone not conclusive (P>0 moves {100 * dp:+.0f} pts under harsh prior)")
    main = "pooled" if "pooled" in fits else "pilot"
    qd = con["dollar_per_day"]
    row["quick_read_agrees"] = bool(np.sign(qd) == np.sign(fits[main][1]["theta_mean"])) if np.isfinite(qd) else None
    row["rhat_max"] = max(f["rhat_max"] for _, f in fits.values())
    row["ess_min"] = min(f["ess_min"] for _, f in fits.values())
    row["divergences"] = sum(f["divergences"] for _, f in fits.values())
    row["draws_per_fit"] = fits["pilot"][1]["n_draws"]
    row["refit_any"] = any(f["refit"] for _, f in fits.values())
    row["converged_all"] = all(f["ok"] for _, f in fits.values())
    if not row["converged_all"]:
        warn.append("sampler thresholds not met in at least one fit")
    for k in ("balance_pred_ratio", "spill_near_minus_far", "alpha_unflagged", "prebooked_share",
              "gap_more_people", "gap_higher_price", "att_alpha"):
        row[k] = con.get(k, np.nan)
    row["warnings"] = "; ".join(warn)
    return row
