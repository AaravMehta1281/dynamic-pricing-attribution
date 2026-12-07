"""Build the numeric tables for SELF_CHECK.md / RESULTS.md from run outputs.

python -m solver.summary --pred predictions/predictions.csv --diag predictions/diagnostics.csv --fake checks/fake_*.csv --arith checks/arith_check.csv
"""
import argparse
import glob

import numpy as np
import pandas as pd

from .selfcheck import summarize_fake


def md(df, floatfmt=2):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:,.{floatfmt}f}")
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def interval_stats(p, label):
    p = p.copy()
    cov = ((p.lo90 <= 0) & (p.hi90 >= 0)).mean()
    return dict(version=label, studios=len(p), mean_est=p.estimate_monthly.mean(),
                median_est=p.estimate_monthly.median(), covers_0=cov,
                p_pos_gt_95=(p.p_positive > 0.95).mean(), p_pos_lt_05=(p.p_positive < 0.05).mean(),
                median_width=(p.hi90 - p.lo90).median())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions/predictions.csv")
    ap.add_argument("--diag", default="predictions/diagnostics.csv")
    ap.add_argument("--fake", default="checks/fake_*.csv")
    ap.add_argument("--arith", default="checks/arith_check.csv")
    a = ap.parse_args(argv)
    pooled = pd.read_csv(a.pred)
    pilot = pd.read_csv(a.pred.replace(".csv", "_pilot_only.csv"))
    diag = pd.read_csv(a.diag)
    out = []

    out.append("## A/A design (truth = $0)\n")
    aa = [interval_stats(pooled[pooled.design == "aa_day_5050"], "pooled"),
          interval_stats(pilot[pilot.design == "aa_day_5050"], "pilot-only")]
    out.append(md(pd.DataFrame(aa)))
    dA = diag[diag.design == "aa_day_5050"]
    if len(dA):
        out.append(f"\nA/A mean estimate as % of pricer-off monthly revenue: pooled "
                   f"{100 * (pooled[pooled.design == 'aa_day_5050'].set_index('studio_id').estimate_monthly / dA.set_index('studio_id').normal_monthly_revenue).mean():.2f}%")

    out.append("\n## Fake pilots in history (pilot-only method)\n")
    fakes = [pd.read_csv(f) for f in sorted(glob.glob(a.fake))]
    if fakes:
        F = pd.concat(fakes, ignore_index=True)
        F = F[F.get("est").notna()] if "est" in F else F
        rows, worst = [], []
        for d, g in F.groupby("design"):
            per, tot = summarize_fake(g)
            rows.append(dict(design=d, studios=per.shape[0], **tot))
            per = per.reset_index()
            per["design"] = d
            worst.append(per.sort_values("coverage").head(5))
        out.append(md(pd.DataFrame(rows), 3))
        out.append("\nLowest-coverage studios per design:\n")
        out.append(md(pd.concat(worst)[["design", "studio_id", "windows", "mean_est", "mean_est_pct", "coverage",
                                         "false_claim", "ols_coverage"]], 3))

    out.append("\n## Pooling sanity check\n")
    rows = []
    for d, g in diag.groupby("design"):
        pq = pooled[pooled.design == d]
        pp = pilot[pilot.design == d]
        rows.append(dict(design=d, studios=len(g), mean_prior_share=g.prior_share_theta.mean(),
                         loo_in_prior90=g.loo_in_prior90.mean(),
                         disagree=int(g.pooled_vs_pilot_disagree.sum()),
                         median_width_pilot=(pp.hi90 - pp.lo90).median(),
                         median_width_pooled=(pq.hi90 - pq.lo90).median(),
                         quick_read_agrees=g.quick_read_agrees.mean()))
    out.append(md(pd.DataFrame(rows), 3))
    dis = diag[diag.pooled_vs_pilot_disagree == True]  # noqa: E712
    if len(dis):
        out.append("\nStudios where pooled and pilot-only disagree strongly:\n")
        out.append(md(dis[["design", "studio_id", "pilot_est", "pooled_est", "prior_theta_mean", "pilot_alpha",
                           "pilot_alpha_se"]]))

    out.append("\n## Sampler diagnostics\n")
    rows = []
    for d, g in diag.groupby("design"):
        rows.append(dict(design=d, rhat_max=g.rhat_max.max(), ess_min=g.ess_min.min(),
                         divergences=int(g.divergences.sum()), refits=int(g.refit_any.sum()),
                         not_converged=int((~g.converged_all).sum()), draws_per_fit=int(g.draws_per_fit.iloc[0])))
    out.append(md(pd.DataFrame(rows), 3))

    out.append("\n## Spec validation checks\n")
    rows = []
    for d, g in diag.groupby("design"):
        rows.append(dict(design=d, balance_ratio_median=g.balance_pred_ratio.median(),
                         spill_near_minus_far_mean=g.spill_near_minus_far.mean(),
                         alpha_all_mean=g.pilot_alpha.mean(),
                         alpha_holdout_only_mean=g.alpha_holdout_only.mean() if "alpha_holdout_only" in g else np.nan,
                         harsh_moves_p_gt10_pooled=(g.get("pooled_harsh_delta_p", pd.Series(dtype=float)).abs() > 0.10).mean(),
                         precision90_median=g.pilot_precision90.median()))
    out.append(md(pd.DataFrame(rows), 3))

    try:
        ar = pd.read_csv(a.arith)
        out.append(f"\n## Arithmetic check\n\n{len(ar)} studios; max |difference| in daily earned_net = "
                   f"{ar.max_abs_diff_earned.max():.2f}, attended = {ar.max_abs_diff_attended.max():.0f}.")
    except FileNotFoundError:
        pass
    print("\n".join(out))


if __name__ == "__main__":
    main()
