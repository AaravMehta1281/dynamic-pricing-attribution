# The pricer's existing production method on the benchmark

This file implements the measurement in **"Production Measurement Spec: Experiments, Holdouts, and What We Report"** (2026-07-16, updated 2026-10-05), runs it on the benchmark, and scores it against the answer key. Code: [`solver/production.py`](../solver/production.py).

**How it was built.** The method was built and checked **without the answer key**. Only once its outputs were final (`predictions/predictions_production.csv`) were they scored. No setting was changed after scoring. (The answer key had been opened earlier in this project to score a *different* method, so its general content wasn't unknown. None of this method's choices were tuned on it.)

## 1. What was implemented

| Doc section | Benchmark design | Implementation |
|---|---|---|
| §2 slot-level 80/20 holdout | `slot_8020` | The experiment set is the at-risk slots; the benchmark's `slot_assignments` give 80% treatment (badge shown) and 20% holdout. Arms are fixed for the whole pilot, so time-weighted exposure is each slot's capacity. |
| §3 visitor-level split | `customer_5050` | Visitors are customers, with the arm from `price_arm` (pricer prices vs. baseline prices). The benchmark runs it 50/50, not 80/20. |
| §4 outcome | both | **Web-gated numerator:** web and app bookings only, since the badge shows only there. The same rule applies to both arms. Cancelled bookings don't count. **Capacity-weighted seat fill (v1.4)** is used for every studio. The benchmark's appointment blocks have 2–6 parallel resources, so the v1.3 binary "did a booking happen" measure would repeat the bug §7 describes. |
| §5 counterfactual | both | **Slot design:** gross uplift = treatment web revenue − holdout fill × treatment seat exposure × value per seat. The value per seat is each slot's own pre-incentive web revenue per booking, falling back to the pooled average. **Visitor design:** treatment web revenue − holdout revenue per visitor × treatment visitors. **Net** = gross − redeemed incentive cost (the drop-in badge discount plus pack holders' badge credit, web only, not cancelled). |
| §6 inference | both | **Cluster bootstrap**, 5,000 draws with a fixed seed, resampling whole slots (or visitors) within arm. Net CI = gross CI shifted by the observed discount cost. The headline is per-protocol (PP), with ITT kept. The Mantel-Haenszel lift and Newcombe interval are in the diagnostics. |
| §9 report | both | Relative lift, gross, net, return on incentive spend: see `predictions/predictions_production_diagnostics.csv`. |

- **Scaling to the benchmark's question.** The doc's number is the realised net uplift on *treated* slots or visitors over the pilot. The benchmark asks for "the pricer fully on, per 30 days", so the number is scaled to all eligible units (treatment + holdout) and × 30/42. The unscaled production figure is kept in the diagnostics.
- **Exposed visitors.** There's no page-view log, so these are customers active in the 90 days before go-live or first seen during the pilot. ClassPass customers are excluded (they never see the pricer).

## 2. Truth-free checks (run before scoring)

These are fake pilots in pre-pricer history, 20 windows per studio, where the right answer is $0.

- **Slot design:** pseudo at-risk slots are the bottom 15% of slot patterns by recent web fill, split 80/20 at random.
- **Visitor design:** customers split 50/50 at random.

| Design | Windows | Mean estimate | 90% CI contains $0 | False "made money" | False "lost money" |
|---|---|---|---|---|---|
| `slot_8020` | 800 | −$44 | **85%** | 7.2% | 7.1% |
| `customer_5050` | 800 | +$113 | **88%** | 6.6% | 5.2% |

**Result.** Neither version invents money on average. The intervals are slightly too narrow, which is typical of a percentile bootstrap with few units. Under-coverage is spread across studios rather than concentrated.

**Coverage on the real pilots:**
- **`slot_8020`:** 10 of 40 studios have no at-risk slot in one arm or both, so they're **not estimable**. 7 of the remaining 30 have 2 or fewer holdout slots. S07 has 1, which makes its bootstrap interval artificially narrow ($8 to $268).
- **`customer_5050`:** all 40 studios are estimable.

## 3. Scores against the answer key

| Method | Design | Studios | Bias $ | MAE $ | MAE % rev | Coverage 90% | Median width $ | Sign correct | Corr. with truth | False claims |
|---|---|---|---|---|---|---|---|---|---|---|
| **Production slot 80/20** | `slot_8020` | 30 | +567 | 2,034 | 3.2% | **60%** | 1,428 | 0.77 | 0.32 | 1 |
| Answer-key baseline | `slot_8020` | 30 | +1,281 | 2,547 | 3.8% | 37% | 1,036 | 0.83 | −0.46 | 3 |
| **Production visitor split** | `customer_5050` | 40 | −873 | 3,093 | 6.4% | 92.5% | 10,823 | 0.58 | 0.37 | 0 |
| Answer-key baseline | `customer_5050` | 40 | −1,938 | 3,418 | 7.3% | 87.5% | 11,937 | 0.45 | 0.46 | 0 |
| *Attribution-spec model, pilot-only* | `day_5050`, same 30 studios | 30 | | 2,074 | | 90% | | | 0.57 | |
| *Attribution-spec model, pooled* | `day_5050`, same 30 studios | 30 | | 2,146 | | 87% | | | −0.16 | |

## 4. What the comparison reveals

### 4.1 The slot 80/20 measures the wrong thing, and confidently

On the 30 estimable studios:

| | Mean, $/month |
|---|---|
| Production estimate | **+$586** |
| True full effect | +$19 |
| True effect of the discount badges alone | **−$912** |
| Effect of premiums + offers (not measured by this design) | +$931 |

1. **It gets the badge's sign wrong on average.** The badges really lose money: they move bookings from full-price slots into discounted ones, and pay discounts to people who would have come anyway. Comparing treatment at-risk slots with holdout at-risk slots can't see that stealing between slots, so it reports a gain. The doc acknowledges this ("No whole-business read... cannibalization of full-price bookings"), but the size is the problem. The typical studio reports a **+36% relative lift and a 2.3× return on incentive spend** for a lever that, across the whole business, loses money on average.
2. **It ignores the levers that actually make money.** Premiums and personal offers aren't randomized in this design, and they account for about +$931/month on average.
3. **Its intervals are far too narrow for the question owners ask.** Coverage is 60% (43% at studios with 2 or fewer holdout slots), with a median width of $1,428, while the true effects swing by thousands. The one false claim is S40: production says +$4,324 with P(made money) ≈ 1.0, but the truth is −$532.
4. **It only scores "sign correct 77%" because the truth is usually positive and so are its estimates.** That's mostly offers making the truth positive, not the badge measurement being right. Its correlation with the badge-only truth is just 0.27.
5. **It can't run at a quarter of studios** (no at-risk slots in an arm).

**Compared with the attribution-spec model on the same 30 studios:** the average error is similar ($2,034 vs. $2,074 pilot-only), but the spec model's intervals contain the truth 90% of the time vs. 60%, and it ranks studios better (correlation 0.57 vs. 0.32). Randomizing whole days measures the whole business: premiums, discounts, offers and switching between slots on the same day.

### 4.2 The visitor split is honest but too noisy to be useful

- **Calibration is fine:** 92.5% coverage, no false claims, and it beats the answer key's baseline on every error measure.
- **But each interval is about $10,800 wide**, and its average error ($3,093) is the worst of any design tested here. Per-customer spend is lopsided (many $0 customers, a few heavy spenders), and only web revenue counts.
- **It leans negative** (bias −$873). That's plausibly because pricer prices change front-desk spending too, which the web-gated numerator excludes, while 50% of the customers who share the same seats compete for them (the doc's failure mode 7).
- **The doc's main argument for it** ("much larger sample") doesn't hold here: the sample is customers, not page views, and spend per customer is far noisier than fill per slot.

### 4.3 Bottom line

| Question | Answer from this benchmark |
|---|---|
| Does the production 80/20 slot holdout measure what the pricer is worth to a studio? | **No.** It measures one lever (the badge), gets that lever's sign wrong on average because of stealing between slots, and reports overconfident intervals. |
| Is it better than nothing? | Yes. It beats the answer key's simple baseline on error, coverage and correlation. |
| Should the visitor-level split replace it? | Not for small studios: calibrated, but each estimate is about ±$5k. |
| What's better? | Day-level randomization (the attribution spec), which measures the whole business with honest uncertainty. A permanent day-level holdout would answer the doc's own limitations 2 and 3 better than a slot holdout does. |

## Files

| File | Contents |
|---|---|
| `predictions/predictions_production.csv` | Production-method estimates (scaled to the benchmark's question) |
| `predictions/predictions_production_diagnostics.csv` | As-reported net and gross, discount cost, fills, lift and Newcombe CI, return on spend, arm sizes, scale factor |
| `checks/fake_production.csv` | 1,600 fake pilots in history |
| `scores/prod_scored_per_studio.csv` | Per-studio scores (`score.py`) |

## Reproduce

```bash
.venv/bin/python -m solver.production fake --windows 20 --boot 1000
.venv/bin/python -m solver.production run --boot 5000
```
