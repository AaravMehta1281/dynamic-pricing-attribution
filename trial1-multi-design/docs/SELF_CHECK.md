# Self-checks (no truth needed)

**Run.** Final settings: 4 chains × 2,000 draws after 1,500 tuning steps, target acceptance 0.95, so 8,000 draws per fit. All 40 studios, 4 supported designs, σ_studio ~ HalfNormal(0.10) (see `DECISIONS.md`). Full tables are in [`checks/summary_final.md`](../checks/summary_final.md).

**Runtime.** On a 10-core laptop, each design took 4.5–6.5 minutes, with 5 fits per studio. The 3,200 fake pilots took about 25 minutes.

## 1. A/A design (truth = $0)

| Version | Mean estimate | Median | 90% range contains $0 | P(> $0) > 0.95 | P(> $0) < 0.05 | Median width |
|---|---|---|---|---|---|---|
| Pooled | −$38 (−0.12% of revenue) | −$129 | **100%** | 0% | 0% | $3,194 |
| Pilot-only | −$134 | −$165 | **92.5%** | 5% | 2.5% | $6,096 |

**Pass.** Both versions centre on $0. Pilot-only coverage is right at the 90% target, and its false-claim rate (2 of 40) is at the 5% limit. The pooled version is conservative: it never claims money, but it covers $0 for all 40 studios rather than about 90%.

## 2. Fake pilots in history (pilot-only, full method)

- **Windows:** 20 per studio, 42 days each, from pre-pricer history. 40 studios × 4 designs = 3,200 fake pilots.
- **Labels:** made up with each design's own assignment logic.
- **Offers:** a stand-in for the targeting model (reachable drop-in or pack customers who booked 21–90 days before the window but not in the last 21), split at the design's ratio.
- **Fits:** 2 chains × 400 draws each.

| Design | Mean estimate | As % of revenue | 90% range contains $0 | False "made money" (P > 0.95) | False "lost money" (P < 0.05) | Regression's 90% interval contains 0 |
|---|---|---|---|---|---|---|
| `day_5050` | −$36 | −0.0% | **95.6%** | 2.6% | 1.6% | 90.1% |
| `day_2of3` | −$128 | −0.2% | **95.5%** | 1.6% | 2.9% | 91.6% |
| `week_pairs` | −$207 | −0.6% | **94.9%** | 1.4% | 3.5% | 92.7% |
| `aa_day_5050` (pricing only) | +$26 | +0.1% | **97.4%** | 1.0% | 1.6% | 93.4% |

**Pass.** Estimates centre on $0 and false claims are rare. The Bayesian intervals are slightly conservative (95–97% instead of 90%), while the regression intervals sit right on 90%.

- **Worst studios:** S19 and S33 in `day_2of3`, at 80% coverage over their 20 windows.
- **`week_pairs`** leans slightly negative (−0.6% of revenue) and has the lowest Bayesian coverage. With only 3 week-pairs, it's the noisiest design.

## 3. Pooling sanity check (leave-one-out)

| Design | Weight on prior (mean) | Studio's own estimate inside its 90% prior range | Strong disagreements | Median width: pilot-only → pooled |
|---|---|---|---|---|
| `day_5050` | 81% | 95% | 6 | $7,241 → $3,881 |
| `day_2of3` | 67% | 88% | 2 | $7,650 → $5,443 |
| `week_pairs` | 62% | 93% | 1 | $7,501 → $5,042 |
| `aa_day_5050` | 81% | 98% | 5 | $6,096 → $3,194 |

- **The leave-one-out prior is honest:** 88–98% of studios fall inside their 90% prior range. Pooling narrows intervals by 30–50%.
- **The prior gets most of the weight** because each pilot is imprecise (median standard error 7 points). The 40 pilot estimates vary by about 8.2 points, but noise alone explains most of that. The model therefore learns a real studio-to-studio spread of about 3–4 points, whatever its prior allows.
  - **Why loosening didn't help:** loosening σ_studio from 0.03 to 0.10 hardly changed the prior width (median 0.030 → 0.030 in `day_5050`).
- **Studios flagged as strong disagreements** (in `day_5050`) are listed in `checks/summary_final.md`:
  - S03, S09 and S24: pilot +$7k to +$9.6k, pooled +$2.6k to +$2.9k.
  - S19: pilot −$8.3k, pooled +$1.4k.
  - S10, S29.
  - For these studios, read both numbers.

## 4. Arithmetic check

Daily `earned_net` and attended counts from `solver/daily.py` match `compute_daily_revenue.py` exactly for all 40 studios: maximum difference $0.00 and 0 bookings.

## 5. Sampler diagnostics (every fit: pilot-only, pilot-only harsh, pooled, pooled harsh, prior-only)

| Design | Max R-hat | Min ESS (θ, φ) | Divergences (all fits) | Refits at 0.99 | Fits failing thresholds |
|---|---|---|---|---|---|
| `day_5050` | 1.002 | 4,488 | 31 | 1 | 0 |
| `day_2of3` | 1.002 | 3,294 | 40 | 1 | 0 |
| `week_pairs` | 1.002 | 3,690 | 148 | 1 | 0 |
| `aa_day_5050` | 1.002 | 4,102 | 29 | 0 | 0 |

All 800 fits meet the spec's acceptance rules: R-hat < 1.01, ESS > 400, and divergences < 0.1% of draws in every fit.

## 6. The spec's validation checks

| Check | Result |
|---|---|
| **Balance** (predicted revenue, pricer vs. normal days) | Median ratio 1.00 in every design |
| **Spillover** (surprise on normal days next to pricer days minus other normal days) | About 0 in the day designs (−0.2 to +0.4 points). **−4.3 points in `week_pairs`**: normal days next to a pricer week run lower, consistent with customers moving into the pricer weeks, which flatters the pricer |
| **Offer leakage** (pricing effect using only holdout customers vs. all) | Holdout-only is lower (−2.5 vs. −0.6 points in `day_5050`). It's computed on a much smaller revenue base with level-only forecasts, so it's noisy; no clear sign of offers inflating the pricing number |
| **Pre-pilot precision** (90%) | Median ±10.4 points. Wider than the spec's ±5-point threshold for **all 160** studio × design pilots, so by the spec's own rule every report leans on similar studios |
| **Prior sensitivity** (harsh prior μ ~ N(0, 0.02)) | Pooled: P(> $0) never moves by more than 10 points. Pilot-only: it moves for 95 of 160, so on its own the pilot is not conclusive |
| **Quick read agrees** (regression vs. model direction) | 65–85% of studios. Disagreements are studios whose effect is shrunk close to 0 |

## Warnings raised

- 160 of 160: pilot-alone precision wider than ±5 points.
- 12 short-history studio × design pairs: S02, S12 and S22 use level-only forecasts.
- 11 with few targeted customers (< 40).
- 28 with analysed days that had an owner promotion (`alpha_unflagged` gives the estimate without them).

Per-studio warnings are in `predictions/diagnostics.csv`.
