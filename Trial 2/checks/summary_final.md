## Fake pilots

| windows | studios | mean_est | median_est | mean_est_pct_of_pricer_rev | coverage | false_claim | false_neg_claim | ols_coverage | divergent_fits | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| 800 | 40 | -68.388 | -62.738 | -0.001 | 0.953 | 0.020 | 0.028 | 0.919 | 0 | 0 |

Lowest-coverage studios:

| studio_id | windows | mean_est | mean_est_pct | coverage | false_claim |
|---|---|---|---|---|---|
| S03 | 20 | 413.102 | 0.002 | 0.800 | 0.100 |
| S36 | 20 | -273.505 | -0.004 | 0.800 | 0.100 |
| S04 | 20 | -592.365 | -0.007 | 0.850 | 0.000 |
| S39 | 20 | 150.625 | -0.001 | 0.850 | 0.050 |
| S01 | 20 | -1,022.534 | -0.010 | 0.900 | 0.050 |
| S22 | 20 | -249.458 | -0.006 | 0.900 | 0.000 |

## Estimates

| version | mean | median | sum_all_studios | n_p_gt_95 | n_p_lt_05 | n_positive | median_width | mean_total |
|---|---|---|---|---|---|---|---|---|
| pooled | 2,664.97 | 1,609.59 | 106,598.62 | 8 | 0 | 39 | 5,113.06 | 2,237.51 |
| pilot-only | 2,584.60 | 1,689.69 | 103,383.84 | 7 | 0 | 30 | 7,191.23 | 2,297.18 |

## Pooling sanity check

| mean_prior_share | median_prior_share | loo_in_prior90 | disagree | quick_read_agrees |
|---|---|---|---|---|
| 0.551 | 0.568 | 0.925 | 3 | 0.825 |

Strong disagreements:

| studio_id | business_type | pilot_est | pooled_est | pilot_alpha | pilot_alpha_se | prior_theta_mean |
|---|---|---|---|---|---|---|
| S06 | pilates_reformer | 3,452.05 | 1,481.87 | 0.09 | 0.04 | 0.02 |
| S32 | pilates_reformer | -1,489.47 | 85.06 | -0.01 | 0.05 | 0.03 |
| S35 | iv_therapy | 25,154.12 | 14,649.68 | 0.25 | 0.05 | 0.04 |

## Sampler

| rhat_max | ess_min | divergences | refits | not_converged | draws_per_fit |
|---|---|---|---|---|---|
| 1.002 | 4,022.635 | 162 | 3 | 0 | 8000 |

## Spec checks

| balance_ratio_median | spill_near_minus_far_mean | alpha_mean | precision90_median | leakage_quick_mean | offers_pricer_day_mean | harsh_moves_pooled | harsh_moves_pilot |
|---|---|---|---|---|---|---|---|
| 1.000 | -0.009 | 0.042 | 0.069 | -306.269 | 3,007.769 | 0.000 | 0.700 |
