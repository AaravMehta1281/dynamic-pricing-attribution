# Results

The method was built and run **without** the answer key. The answer key was opened only afterwards, at the project owner's request, to score the development run. One change was made after that: σ_studio was loosened from HalfNormal(0.03) to HalfNormal(0.10) (see `DECISIONS.md`). This file reports the two runs side by side:

| Run | σ_studio | Sampler | Files |
|---|---|---|---|
| **Dev** (built blind, the spec's prior) | 0.03 | 2 chains × 500 draws | `scores/dev_*.csv` |
| **Final** (truth-informed prior) | 0.10 | 4 chains × 2,000 draws | `predictions/predictions.csv`, `predictions/predictions_pilot_only.csv`, `predictions/diagnostics.csv` |

Scores come from the benchmark's `score.py`. The truth is `truth_monthly_net`, the pricer fully on minus fully off, $ per 30 days, averaged over 6 simulated repeats. For `aa_day_5050` the truth is $0.

---

## Part 1. What the method found (no truth used)

From the final run, `day_5050`, pooled:

- **The pricer's effect is small everywhere.** Every studio's estimate is within ±5% of its revenue. The average across studios is about +$184/month.
- **Most likely winners:** nail salons and one large yoga studio.

  | Studio | Estimate | P(made money) |
  |---|---|---|
  | S03 nail salon | +$2,770/month | 0.96 |
  | S09 yoga | +$2,621/month | 0.92 |
  | S28 nail salon | +$3,313/month | 0.90 |

  By family, beauty averages +$2,040/month, recreation +$620, wellness +$80, fitness −$240 and medical −$300.
- **No studio is confidently losing money** (no P(made money) below 0.10).
- **Least sure** (widest 90% range relative to revenue):

  | Studio | 90% range | Why |
  |---|---|---|
  | S08 lash and brow | −$549 to +$1,725 | about 6 bookings a day |
  | S01 med spa | −$5,784 to +$3,531 | |
  | S34 float spa | −$2,120 to +$928 | |
  | S19 IV therapy | −$5,561 to +$7,151 | pilot-only says −$8,292; pooled says +$1,378 |

- **Every pilot is underpowered by the spec's own test:** the median 90% precision is ±10.4 points, wider than ±5 for all 160 pilots. So the pooled answers lean heavily on similar studios.
- **Self-checks pass.** On A/A and 3,200 fake pilots, estimates centre on $0, intervals contain $0 95–100% of the time, and false claims are ≤ 2.6% (see `SELF_CHECK.md`).

## Part 2. Scored against the answer key

### What the truth looks like

| | Value |
|---|---|
| Median true effect | **+$494/month** (about 1.6% of revenue) |
| Studios with a positive true effect | 35 of 40 |
| Range | −$18,287 (S19, over-discounts) to +$4,565 (S39) |
| Spread across studios | sd 4.2 points of revenue, 2.8 without S19 |
| Offer component | Positive for 37 of 40 studios, average +$546 |
| Pricing component | Mixed (22 of 40 positive), average −$174 |

### Final run scores

| Design | Version | Bias $ | MAE $ | RMSE $ | MAE % rev | Coverage 90% | Median width $ | Sign correct | Corr. with truth | False claims |
|---|---|---|---|---|---|---|---|---|---|---|
| `aa_day_5050` | Pooled | −38 | **587** | **824** | **1.2%** | 100% | 3,194 | n/a | n/a | 0 |
| | Pilot-only | −134 | 1,450 | 2,151 | 3.1% | 92.5% | 6,096 | n/a | n/a | 2 |
| | Baseline | −481 | 2,396 | 3,795 | 5.0% | 97.5% | 10,025 | n/a | n/a | 1 |
| `day_5050` | Pooled | −233 | **2,021** | 3,729 | **3.6%** | 82.5% | 3,881 | 0.43 | −0.15 | 0 |
| | Pilot-only | −141 | 2,054 | **3,096** | 4.4% | 90.0% | 7,241 | 0.55 | 0.53 | 1 |
| | Baseline | −999 | 2,711 | 3,647 | 5.5% | 92.5% | 10,465 | 0.55 | 0.57 | 0 |
| `day_2of3` | Pooled | −764 | **1,841** | **2,873** | **3.6%** | 90.0% | 5,443 | 0.45 | 0.59 | 0 |
| | Pilot-only | −736 | 2,135 | 2,956 | 4.8% | 87.5% | 7,650 | 0.43 | 0.67 | 1 |
| | Baseline | −1,318 | 2,663 | 3,393 | 6.4% | 90.0% | 11,077 | 0.50 | 0.74 | 1 |
| `week_pairs` | Pooled | −668 | **1,830** | **2,914** | **3.6%** | 90.0% | 5,042 | 0.50 | 0.58 | 0 |
| | Pilot-only | −637 | 2,502 | 3,397 | 5.1% | 92.5% | 7,501 | 0.53 | 0.61 | 0 |
| | Baseline | −1,394 | 2,152 | 3,309 | 4.2% | 100% | 10,540 | 0.53 | 0.75 | 0 |

"Baseline" is the answer key's deliberately simple reference estimator for the same design.

### Did loosening σ_studio help? Barely.

Pooled version, dev (0.03) → final (0.10):

| Design | MAE $ | Coverage | Corr. with truth |
|---|---|---|---|
| `day_5050` | 2,026 → 2,021 | 77.5% → 82.5% | −0.20 → −0.15 |
| `day_2of3` | 1,824 → 1,841 | 90.0% → 90.0% | 0.55 → 0.59 |
| `week_pairs` | 1,783 → 1,830 | 87.5% → 90.0% | 0.58 → 0.58 |
| `aa_day_5050` | 581 → 587 | 97.5% → 100% | n/a |

**Why the prior wasn't the bottleneck.** The model learns σ_studio from the other 39 studios, and their pilot estimates vary by about 8.2 points. Most of that is their own noise (median standard error 7 points), which leaves roughly 3–4 points of real studio-to-studio difference. That matches the truth's 2.8 points, outlier excluded. The prior's width barely moved (median 0.029 → 0.030 in `day_5050`), and the prior still gets about 80% of the weight. The pooling is behaving correctly given what the pilots can show.

## Part 3. What the comparison reveals

1. **The method beats the simple baseline on accuracy and stays honest.**
   - The pooled version has lower average error than the baseline in every design (3.6% of revenue vs. 4.2–6.4%).
   - Its intervals are about a third to a half of the baseline's width.
   - Its coverage is 90% in `day_2of3` and `week_pairs`, 100% in A/A (conservative) and 82.5% in `day_5050`.
   - It made zero false "the pricer made money" claims in any design.
   - The A/A test is near-perfect: mean −$38 against a truth of $0.
2. **Offers are measured accurately.** In `day_5050`, the studio-level offer estimate averages +$549/month vs. a true +$546, and correlates 0.53 with the true offer effect.
3. **Pooling trades the outliers for the typical studio.**
   - In `day_5050`, the negative correlation (−0.15) comes almost entirely from **S19**: the truth is −$18,287 (the pricer over-discounts), pooled says +$1,378, pilot-only says −$8,292.
   - Without S19, pooled `day_5050` has MAE $1,569 and coverage 85%, against pilot-only's $1,850 and 90%.
   - S19's own pilot only reads −13% ± 10. That's weak evidence, so any honest pooling pulls it toward the group.
   - **Practical rule:** when pooled and pilot-only disagree strongly, show both. The solver flags these studios (see `SELF_CHECK.md`).
4. **Most true effects are below what a 6-week pilot can detect.**
   - The median true effect is about 1.6% of revenue, against pilot precision of about ±10 points.
   - So every method, the baseline included, gets the direction right only 40–55% of the time, and confident correct "made money" calls are rare (0–14% of truly positive studios).
   - The useful signal is calibration, plus catching large wins and losses. The spec's own pre-pilot precision check predicts this, and it fires for every studio.
5. **Day and week designs bias slightly negative** (−$233 to −$764/month). The baseline is biased the same way and more strongly (−$1,000 to −$1,400), which points to the designs rather than the model:
   - **Pricing:** customers move between nearby days. The spillover check shows normal days next to the pricer weeks running 4.3 points lower in `week_pairs`.
   - **Offers in 80/20 designs:** holdouts are tiny (2–47 customers, median 18), so offer estimates are noisy and come out low on average.
6. **Hidden scenarios.**
   - Unlogged promotions, competitor openings and local events didn't cause systematic misses, which is what randomizing by day buys.
   - The misses that remain are over-discounting studios (S19, S37) and large positive effects (S04, S18, S35, S39), which pooling shrinks.
7. **Bookings (secondary target).** In `day_5050` the estimated effect on attended bookings correlates 0.57 with the truth, but overstates it on average (+31 vs. +19 per month).

## Part 4. Recommendations

1. **Report both pilot-only and pooled, and say how much weight went to the prior.** The spec already asks for this. On this benchmark, pooled wins on average error and pilot-only wins on ranking and on outliers.
2. **Don't expect a 6-week, 50/50 day test to settle a 1–2% effect for a single studio.** Longer pilots, or the spec's permanent 10% holdout, are what would get there.
3. **Treat `week_pairs` and 80/20 offer splits with caution:** spillover in the first, tiny holdouts in the second.
4. **A heavy-tailed (Student-t) studio effect** could let a studio like S19 escape the pooling sooner. Since this idea comes after seeing the truth, it should be tested on a fresh benchmark before adoption.

## Files

| File | Contents |
|---|---|
| `predictions/predictions.csv`, `predictions/predictions_pilot_only.csv`, `predictions/diagnostics.csv` | Final run |
| `scores/final_scored_per_studio_*.csv` | Final run, per-studio error, coverage and hidden scenario |
| `scores/dev_*.csv`, `scores/scored_per_studio_*.csv` | Dev run (spec prior), estimates and per-studio scores |
| `checks/fake_pilots.csv`, `checks/summary_final.md` | Self-check detail |
