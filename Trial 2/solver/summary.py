"""Numeric tables for SELF_CHECK.md / RESULTS.md (no truth used).

python -m solver.summary --pred predictions/predictions.csv --diag predictions/diagnostics.csv --fake checks/fake_pilots.csv
"""
import argparse

import pandas as pd

from .selfcheck import summarize_fake


def md(df, nd=2):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{nd}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(r[c]) for c in df.columns) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions/predictions.csv")
    ap.add_argument("--diag", default="predictions/diagnostics.csv")
    ap.add_argument("--fake", default="checks/fake_pilots.csv")
    a = ap.parse_args(argv)
    P = pd.read_csv(a.pred)
    Q = pd.read_csv(a.pred.replace(".csv", "_pilot_only.csv"))
    D = pd.read_csv(a.diag)
    out = ["## Fake pilots\n"]
    F = pd.read_csv(a.fake)
    per, tot = summarize_fake(F)
    out.append(md(pd.DataFrame([tot]), 3))
    out.append("\nLowest-coverage studios:\n")
    out.append(md(per.reset_index().sort_values("coverage").head(6), 3))

    out.append("\n## Estimates\n")
    rows = []
    for name, X in (("pooled", P), ("pilot-only", Q)):
        rows.append(dict(version=name, mean=X.uplift_estimate.mean(), median=X.uplift_estimate.median(),
                         sum_all_studios=X.uplift_estimate.sum(), n_p_gt_95=int((X.p_positive > 0.95).sum()),
                         n_p_lt_05=int((X.p_positive < 0.05).sum()), n_positive=int((X.uplift_estimate > 0).sum()),
                         median_width=(X.hi90 - X.lo90).median(), mean_total=X.total_estimate.mean()))
    out.append(md(pd.DataFrame(rows)))

    out.append("\n## Pooling sanity check\n")
    out.append(md(pd.DataFrame([dict(mean_prior_share=D.prior_share_theta.mean(),
                                     median_prior_share=D.prior_share_theta.median(),
                                     loo_in_prior90=D.loo_in_prior90.mean(),
                                     disagree=int(D.pooled_vs_pilot_disagree.sum()),
                                     quick_read_agrees=D.quick_read_agrees.mean())]), 3))
    dis = D[D.pooled_vs_pilot_disagree == True]  # noqa: E712
    if len(dis):
        out.append("\nStrong disagreements:\n")
        out.append(md(dis[["studio_id", "business_type", "pilot_est", "pooled_est", "pilot_alpha", "pilot_alpha_se",
                           "prior_theta_mean"]]))

    out.append("\n## Sampler\n")
    out.append(md(pd.DataFrame([dict(rhat_max=D.rhat_max.max(), ess_min=D.ess_min.min(),
                                     divergences=int(D.divergences.sum()), refits=int(D.refit_any.sum()),
                                     not_converged=int((~D.converged_all).sum()),
                                     draws_per_fit=int(D.draws_per_fit.iloc[0]))]), 3))

    out.append("\n## Spec checks\n")
    out.append(md(pd.DataFrame([dict(balance_ratio_median=D.balance_pred_ratio.median(),
                                     spill_near_minus_far_mean=D.spill_near_minus_far.mean(),
                                     alpha_mean=D.pilot_alpha.mean(), precision90_median=D.pilot_precision90.median(),
                                     leakage_quick_mean=D.quick_leakage_normal_days.mean(),
                                     offers_pricer_day_mean=D.offers_pricer_day_total.mean(),
                                     harsh_moves_pooled=(D.pooled_harsh_delta_p.abs() > 0.10).mean(),
                                     harsh_moves_pilot=(D.pilot_harsh_delta_p.abs() > 0.10).mean())]), 3))
    print("\n".join(out))


if __name__ == "__main__":
    main()
