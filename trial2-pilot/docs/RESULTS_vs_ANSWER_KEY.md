# Trial 2: scored against the answer key

**How this was scored.** The predictions were built, run and pushed to GitHub **before** the answer key was opened. (The original commit history was later consolidated into a single commit when the repository was cleaned up for publication, so that commit is no longer visible.) They were then scored with the answer key's `score.py`, against `uplift_pricer_days`: actual minus no-pricer revenue on the pricer days, from a re-simulation with identical customers and random draws. Nothing was changed after scoring. The "what if" figures in section 4 are analysis only and are labelled as informed by the truth.

Per-studio scores: [`scores/scored_per_studio_pooled.csv`](../scores/scored_per_studio_pooled.csv), [`scores/scored_per_studio_pilot_only.csv`](../scores/scored_per_studio_pilot_only.csv).

## 1. Scores (primary target: pricer-day uplift, $ over the pilot)

| | **Pooled (hierarchical)** | Pilot-only | Baseline: raw difference | Baseline: surprise by week | Baseline: forecast only |
|---|---|---|---|---|---|
| Average error (MAE) | **$1,468** | $2,514 | $1,992 | $2,358 | $2,809 |
| RMSE | **$2,277** | $3,929 | $3,672 | $4,129 | $4,027 |
| MAE as % of pricer-day revenue | **1.96%** | 3.34% | 2.78% | 3.27% | 4.36% |
| Bias | −$180 | −$260 | +$787 | +$510 | +$519 |
| 90% range contains the truth | **95%** | 90% | 92.5% | 92.5% | 90% |
| Median 90% range width | **$5,113** | $7,191 | $10,621 | $7,124 | $9,313 |
| Direction correct | **97.5%** | 80% | 85% | 90% | 80% |
| Correlation with truth | **0.84** | 0.66 | 0.80 | 0.73 | 0.66 |
| False claims (P > 0.95, truth ≤ 0) | **0** | 0 | 0 | 0 | 0 |
| Confident and right (P > 0.95, truth > 0) | 8 / 38 | 7 / 38 | 4 / 38 | 9 / 38 | 2 / 38 |
| Brier score on P(> $0), lower is better | **0.050** | 0.128 | 0.094 | 0.093 | 0.150 |

**Secondary target (total pilot difference, all days):** pooled MAE $1,769, coverage 95%, correlation 0.77. Pilot-only: MAE $3,404, coverage 87.5%.

**Totals across studios:** the pooled estimate sums to **+$106,600**, against a true **+$113,800** (−6%).

| Family | Estimated | True |
|---|---|---|
| Medical | $57,400 | $59,000 |
| Fitness | $23,200 | $23,400 |
| Recreation | $10,600 | $10,900 |
| Beauty | $9,000 | $11,400 |
| Wellness | $6,300 | $9,100 |

## 2. What the comparison reveals

1. **The hierarchical model is the best estimator here on every accuracy measure.**
   - Its average error is 26% lower than the best simple baseline ($1,468 vs. $1,992), with intervals half as wide ($5,113 vs. $10,621) that still contain the truth 95% of the time.
   - It got the direction right for 39 of 40 studios.
   - It made no false claims. Its probabilities are well calibrated (Brier 0.05, about half the baselines').
2. **Pooling clearly helped, unlike in Trial 1.** Pooling cut the error from $2,514 to $1,468, raised the correlation from 0.66 to 0.84, and raised direction accuracy from 80% to 97.5%. Two reasons:
   - **The tags carried real signal.** Learning only from the *other* studios, the prior put medical studios at +7.0% vs. about +3% for every other family. The truth: medical +8.3%, the others +2.5% to +4.6%. In Trial 1 the tags carried no detectable signal.
   - **Pilots were sharper** (median standard error 4.2 points vs. 7 in Trial 1), so the model could tell real differences from noise. The prior took 55% of the weight, not 80%.
3. **The two over-discounting studios (the only truly negative ones) were handled reasonably, without false claims.**

   | Studio | Truth | Pooled | 90% range | P(made money) | Pilot-only |
   |---|---|---|---|---|---|
   | S28 nail salon | −$2,975 | −$1,564 | −$7,772 to +$3,669 | 0.33 | −$7,101 (overshot) |
   | S25 golf simulator | −$1,279 | **+$348** | −$2,414 to +$2,618 | 0.59 | −$738 (right sign) |

   S25 is the pooled model's **one wrong-direction call in 40**. Pooling toward the positive group average flipped a small negative pilot. It was never stated with confidence, though.
4. **The biggest misses are "conservative pricer" studios where the pilot was noisy:**

   | Studio | Truth | Pooled estimate | Why |
   |---|---|---|---|
   | **S01** med spa | +$1,304 | +$10,896 | Very noisy pilot (pricing effect 6% ± 10 on $147k of pricer-day revenue) plus the medical prior pulling it up |
   | **S39** golf simulator | +$43 | +$4,242 | A lucky pilot (+10.3% ± 4.4) for a studio where the pricer barely did anything |

   Both sit outside the 90% range, the only 2 of 40.
5. **The model under-credits some large winners**: S19 (true +$15.5k, estimated +$10.5k) and S13 (true +$12.3k, estimated +$8.3k). Both were inside the 90% range. Part of this is the leakage correction (next point).

## 3. Did the design choices hold up?

| Choice (made before seeing the truth) | Verdict |
|---|---|
| Measure offers **inside** the pricer-day comparison (they're only redeemable on pricer days) | **Right.** Offers are 86% of the true uplift, and the comparison captured them. The descriptive offer split also tracked the true offers part (correlation 0.92), but overstated it ($3,008 vs. $2,453 average). |
| Use the actual pricer-day revenue × θ/(1+θ) as the uplift | **Right.** Small total bias (−6%). |
| **Correct for normal-day leakage using the customer holdout** | **Wrong in practice.** See section 4. |
| σ_studio ~ HalfNormal(0.10), carried over from Trial 1 | Fine. The leave-one-out prior check was 92.5%, and coverage against the truth was 95%. |
| λ forecast calibration and week effects | Fine. Bias is small, and fake pilots were calibrated at 95% coverage with 2% false claims. |

## 4. The leakage correction (analysis informed by the truth)

The true normal-day changes are small: median −$185 per studio, with individual days within about 3%. The customer holdout's studio-level estimate of them is **pure noise**:
- its correlation with the true normal-day change is **0.01**;
- its average miss is $1,188, while simply assuming $0 would have missed by $419.

The noise comes from comparing a few dozen to a few hundred targeted customers' lopsided spending.

| Version | With the leakage correction (submitted) | Without it (θ only; approximate, from the posterior mean of θ) |
|---|---|---|
| Pooled MAE | $1,468 | about $1,390 |
| Pooled correlation | 0.84 | about 0.86 |
| Pilot-only MAE | $2,514 | about $2,149 |

- **Pooling largely neutralised the damage.** It shrank ψ toward 0, so the average size of the correction was only $459 in the pooled version.
- **Pilot-only was hurt badly.** For example, the S19 correction was −$8,008 in the studio-only read.

**Lesson.** The idea behind the correction is right (the pricer does move normal days), but with 60/40 splits of small targeted groups, the data can't measure it per studio. Next time I'd leave it out of the headline and report it as a diagnostic, or pool it much harder. This lesson comes from the truth and should be checked on a fresh benchmark.

## 5. Bottom line

On this benchmark, the hierarchical model is accurate (MAE about 2% of pricer-day revenue), well calibrated (95% coverage, no false claims) and clearly better than both its own pilot-only version and the answer key's baselines.

- **Remaining weaknesses:**
  - noisy single pilots at studios where the pricer barely did anything (S01, S39);
  - a leakage correction that adds noise rather than removing bias.
- **Compared with Trial 1:** there, pooling mostly shrank everyone toward 0. Here the tags were informative and the pilots sharper, so the hierarchy learned real structure (medical studios gain more) and used it.
