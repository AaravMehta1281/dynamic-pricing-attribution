# Self-checks (no truth used)

**Run.** Final settings: 4 chains × 2,000 draws after 1,500 tuning steps, target acceptance 0.95, so 8,000 draws per fit, 5 fits per studio. All 40 studios took 6.5 minutes on a 10-core laptop. Full tables are in [`checks/summary_final.md`](../checks/summary_final.md).

## 1. Fake pilots in history

- **Windows:** 20 per studio, each 42 days of pre-pilot history. 800 in total.
- **Labels:** made up with the pilot's own logic, 3 + 3 per weekday randomized within consecutive pairs.
- **Offers:** a fake 60/40 split over a stand-in targeting rule.
- **Method:** the full pilot-only method (2 chains × 400 draws per fit). The pricer didn't exist, so the right answer is $0.

| Windows | Mean estimate | Median | As % of pricer-day revenue | 90% range contains $0 | P(> $0) > 0.95 | P(> $0) < 0.05 | Regression's 90% interval contains 0 |
|---|---|---|---|---|---|---|---|
| 800 | −$68 | −$63 | −0.1% | **95.3%** | **2.0%** | 2.8% | 91.9% |

**Pass.** Estimates centre on $0. False "the pricer made money" claims occur in 2.0% of windows, under the brief's 5% limit. Intervals are slightly conservative (95% rather than 90%).

The lowest-coverage studios are S03 and S36 (80% over 20 windows each); no studio is systematically off.

## 2. Pooling sanity check (leave-one-out)

| Weight on prior (mean / median) | Studio's own estimate inside its 90% leave-one-out prior range | Strong pooled vs. pilot-only disagreements | Quick read agrees with model |
|---|---|---|---|
| 55% / 57% | **92.5%** | 3 | 82.5% |

- **The leave-one-out prior is honest:** 92.5% of studios fall inside it, against a 90% target.
- **Less weight on the prior than in Trial 1.** Pilots here are sharper (median 90% precision ±6.9 points, vs. ±10.4 in Trial 1), so each studio's own data carries more weight.
- **Flagged disagreements.** Read both numbers for these studios:

  | Studio | Pilot-only | Pooled |
  |---|---|---|
  | **S06** pilates | +$3,452 | +$1,482 |
  | **S32** pilates | −$1,489 | +$85 |
  | **S35** IV therapy | +$25,154 | +$14,650 |

## 3. Arithmetic check

Daily `earned_net` and attended counts match `compute_daily_revenue.py` exactly for all 40 studios: maximum difference $0.00 and 0 bookings (`checks/arith_check.csv`).

## 4. Sampler diagnostics (200 fits)

| Max R-hat | Min ESS | Divergences, all fits | Refits at 0.99 | Fits failing thresholds |
|---|---|---|---|---|
| 1.002 | 4,023 | 162 (out of 1.6 million draws) | 3 | **0** |

## 5. Spec validation checks

| Check | Result |
|---|---|
| Balance (forecast revenue, pricer vs. normal days) | Median ratio 1.00 |
| Spillover (normal days next to a pricer day minus other normal days) | −0.9 points on average. Normal days next to pricer days run slightly lower, consistent with a few visits moving onto pricer days (that would overstate the day comparison) |
| Offer leakage onto normal days (customer holdout) | Studio-only average −$306 per studio. Treated customers spend slightly less on normal days, so offers pull some visits onto pricer days. The uplift is corrected for this |
| Pre-pilot precision | Median ±6.9 points (90%). 37 of 40 studios exceed the spec's ±5-point threshold |
| Prior sensitivity (harsh μ ~ N(0, 0.02)) | Pooled: P(> $0) never moves by more than 10 points. Pilot-only: it moves at 28 of 40 studios, so on its own the pilot isn't conclusive there |

## Warnings raised (`predictions/diagnostics.csv`)

| Warning | Studios |
|---|---|
| Pilot-alone precision wider than ±5 points | 37 |
| Pilot alone not conclusive (pilot-only, harsh prior) | 28 |
| Analysed days with an owner promotion | 3 |
| Pooled and pilot-only disagree strongly | 3 |
| Short history, level-only forecast (S16, S30) | 2 |
