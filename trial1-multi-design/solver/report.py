"""Turn fit results into predictions.csv, predictions_pilot_only.csv and diagnostics.csv rows."""
import numpy as np


def _fits(res):
    return {k: v for k, v in res.items() if isinstance(v, tuple)}


def prediction_row(prep, summ):
    return dict(studio_id=prep["sid"], design=prep["design"], estimate_monthly=round(summ["estimate_monthly"], 2),
                lo90=round(summ["lo90"], 2), hi90=round(summ["hi90"], 2), p_positive=round(summ["p_positive"], 4),
                est_bookings_monthly=round(prep["est_bookings_monthly"], 2))


def diagnostics_row(prep, res):
    pr, info, of = prep["pricing"], prep["info"], prep["offers"]
    fits = _fits(res)
    row = dict(studio_id=prep["sid"], design=prep["design"], business_type=prep["meta"]["business_type"],
               family=prep["meta"]["family"], history_days=info["history_days"], prediction_method=info["method"],
               backtest_sigma=info["sigma_bt"], n_days_analysed=pr["n_days"], n_pricer_days=pr["n_pricer"],
               n_normal_days=pr["n_normal"], normal_monthly_revenue=prep["base_month"],
               pilot_alpha=pr["alpha"], pilot_alpha_se=pr["alpha_se"], pilot_precision90=pr["precision90"],
               quick_dollars_monthly=prep["quick_dollars"],
               offer_alpha=of["alpha"] if of else np.nan, offer_alpha_se=of["se"] if of else np.nan,
               n_targeted=of["n_targeted"] if of else 0,
               n_offer_treat=of["stats"]["nT"] if of else 0, n_offer_holdout=of["stats"]["nH"] if of else 0)
    for k, (s, f) in fits.items():
        row[f"{k}_est"] = s["estimate_monthly"]
        row[f"{k}_lo90"] = s["lo90"]
        row[f"{k}_hi90"] = s["hi90"]
        row[f"{k}_p_positive"] = s["p_positive"]
        row[f"{k}_theta_mean"] = f.get("theta_mean")
        row[f"{k}_theta_sd"] = f.get("theta_sd")
        if "phi_mean" in f:
            row[f"{k}_phi_mean"] = f["phi_mean"]
    warn = list(prep["warnings"])
    # prior (from the leave-one-out tag model, fitted without this studio's pilot)
    if "prior_only" in fits:
        _, fpo = fits["prior_only"]
        pm_, psd = fpo["theta_mean"], fpo["theta_sd"]
        row["prior_theta_mean"], row["prior_theta_sd"] = pm_, psd
        se = pr["alpha_se"]
        if np.isfinite(se) and se > 0:
            row["prior_share_theta"] = (1 / psd ** 2) / (1 / psd ** 2 + 1 / se ** 2)
            z = (pr["alpha"] - pm_) / np.sqrt(psd ** 2 + se ** 2)
            row["loo_prior_check_z"] = z
            row["loo_in_prior90"] = bool(abs(z) < 1.645)
    # pilot-only vs pooled disagreement
    if "pooled" in fits:
        sp, _ = fits["pilot"]
        sq, _ = fits["pooled"]
        dis = not (sq["lo90"] <= sp["estimate_monthly"] <= sq["hi90"]) or not (sp["lo90"] <= sq["estimate_monthly"] <= sp["hi90"])
        row["pooled_vs_pilot_disagree"] = dis
        if dis:
            warn.append("pooled and pilot-only estimates disagree strongly")
    # sensitivity rule
    for main in ("pooled", "pilot"):
        if main in fits and f"{main}_harsh" in fits:
            dp = fits[f"{main}_harsh"][0]["p_positive"] - fits[main][0]["p_positive"]
            row[f"{main}_harsh_delta_p"] = dp
            if abs(dp) > 0.10:
                warn.append(f"{main}: pilot alone not conclusive (P>0 moves {100 * dp:+.0f} pts under harsh prior)")
    # quick read agrees (Step 2 dollar version vs model)
    main = "pooled" if "pooled" in fits else "pilot"
    qd = pr["dollar_per_day"]
    row["quick_read_agrees"] = bool(np.sign(qd) == np.sign(fits[main][1]["theta_mean"])) if np.isfinite(qd) else None
    # sampler diagnostics across every fit
    row["rhat_max"] = max(f["rhat_max"] for _, f in fits.values())
    row["ess_min"] = min(f["ess_min"] for _, f in fits.values())
    row["divergences"] = sum(f["divergences"] for _, f in fits.values())
    row["draws_per_fit"] = fits["pilot"][1]["n_draws"]
    row["refit_any"] = any(f["refit"] for _, f in fits.values())
    row["converged_all"] = all(f["ok"] for _, f in fits.values())
    if not row["converged_all"]:
        warn.append("sampler thresholds not met in at least one fit")
    for k in ("balance_pred_ratio", "spill_near_minus_far", "alpha_holdout_only", "alpha_unflagged",
              "prebooked_share", "gap_more_people", "gap_higher_price", "att_alpha"):
        row[k] = pr.get(k, np.nan)
    if of:
        row["pre_spend_treat"], row["pre_spend_holdout"] = of["pre_spend_T"], of["pre_spend_H"]
    row["warnings"] = "; ".join(warn)
    return row
