# The pricer's existing production method on the pilot benchmark (Trial 2)

**What this is.** The slot-level holdout from **"Production Measurement Spec: Experiments, Holdouts, and What We Report"**, run on the Trial 2 data and scored against the answer key. Code: [`../solver/production.py`](../solver/production.py), plus [`../solver/production_core.py`](../solver/production_core.py), which is copied unchanged from Trial 1.

**The answer key had already been opened** (to score the hierarchical model) before this method was run. To avoid tuning, every choice below comes straight from the production spec and the Trial 1 implementation; none was changed after scoring.

## How the production spec maps onto this data

Trial 2 has no slot-level 80/20 split. Its natural equivalent:

| Production spec | Trial 2 |
|---|---|
| Experiment set: slots the pricer's model says will underfill | At-risk slots (`price_decisions.at_risk == 1`) |
| Treatment: incentive shown | At-risk slots on **pricer days** (badge live on 100% of them) |
| Holdout: incentive recorded, not shown | At-risk slots on **normal days** (badge live on 0%) |
| The number reported to customers | Realised net uplift on treated slots: web-gated, capacity-weighted seat fill (v1.4), gross − redeemed incentive cost. Treated slots are all on pricer days, so this is reported directly as the pricer-day uplift, with no scaling |
| CI | Cluster bootstrap over slots within arm, 5,000 draws |

**Not estimable:** 24 of 40 studios have no at-risk slots on one kind of day or both, so production would have nothing to report.

## Truth-free check (before scoring)

800 fake pilots in history:
- **Setup:** pseudo at-risk slots (the bottom 15% of slot patterns by recent web fill), fake 3 + 3 day labels.
- **Result:** mean +$27, coverage of $0 **90%**, false "made money" 5.4%, false "lost money" 4.4%.

**The method doesn't invent money when nothing happens.**

## Scores against the answer key (16 estimable studios)

| On the same 16 studios | **Production slot holdout** | Hierarchical (pooled) | Pilot-only |
|---|---|---|---|
| Average error | $3,615 | **$2,210** | $4,213 |
| Bias | **−$2,663** | +$155 | −$245 |
| 90% range contains the truth | **25%** | 88% | 88% |
| Median range width | $1,432 | | |
| Direction correct | 81% | **94%** | 81% |
| Correlation with truth | 0.16 | **0.79** | 0.55 |
| False claims (P > 0.95, truth ≤ 0) | 0 | 0 | 0 |

## What it reveals

1. **It misses almost all of pricer's value.** On these 16 studios:

   | | Average, $ |
   |---|---|
   | True pricer-day uplift | **$3,799** |
   | True pricing part | $77 |
   | True offers part | $3,721 |
   | Production estimate | **$1,136** |

   - **Why it misses offers.** Offers are a separate lever that the slot holdout never measures, and here they're 98% of the effect.
   - **Biggest misses (all offer-driven truths):**

     | Studio | True | Production |
     |---|---|---|
     | S19 | $15,495 | $783 |
     | S35 | $13,908 | $2,753 |
     | S13 | $12,322 | −$38 |

2. **It still gets the badge wrong.** Its estimates correlate only 0.17 with even the *pricing* part of the truth. Both over-discounting studios (the only ones that truly lost money) come out **positive**:

   | Studio | True | Production |
   |---|---|---|
   | S28 | −$2,975 | +$888 |
   | S25 | −$1,279 | +$678 |

   As in Trial 1, comparing badge slots with held-out slots can't see discounts stealing full-price bookings from other slots. The typical studio would be told **+57% relative lift and a 3.6× return on incentive spend**.
3. **Its intervals are falsely precise.** They contain the truth only 25% of the time. With 1–3 holdout slots, the bootstrap can't vary the control arm:
   - S13's "90% range" is the single number −$38;
   - S22's is $106 to $151, against a true $1,262.
4. **It can't run at 60% of studios.**

## Bottom line

On the same 16 studios, the answer key's three simple baselines score:

| | Average error | Coverage | Correlation |
|---|---|---|---|
| Baselines | $3,050–$3,933 | 88% | 0.69–0.78 |
| **Production slot holdout** | $3,615 | 25% | 0.16 |
| Hierarchical model | **$2,210** | 88% | **0.79** |

So the production method's average error is in the baselines' range. But it's by far the **least honest** method tested (25% coverage), and the worst at ranking studios. The hierarchical model beats it on every measure.

Day-level randomization with the hierarchical model measures pricing **and** offers on the same days, and gets the size, the direction and the uncertainty right far more often.

## Files

| File | Contents |
|---|---|
| `predictions/predictions_production.csv` | Estimates (16 studios) |
| `predictions/predictions_production_diagnostics.csv` | Arm sizes, fills, lift, return on spend; the reason for each non-estimable studio |
| `checks/fake_production.csv` | 800 fake pilots |
| `scores/prod_scored_per_studio.csv` | Per-studio score from `score.py` |
