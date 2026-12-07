# Results: what the hierarchical model found (Trial 2, no truth used)

**Estimand:** pricer-day uplift, i.e. realised revenue on the pricer days minus what those same days would have earned with no pricer. It's a **total in $ over the 21 pricer days** of each pilot.

**Files:** pooled estimates in `predictions/predictions.csv`, pilot-only in `predictions/predictions_pilot_only.csv`. The answer key hasn't been opened; these results will be scored separately.

## Headline

| | Pooled (main) | Pilot-only |
|---|---|---|
| Studios with a positive estimate | **39 of 40** | 30 of 40 |
| Confident the pricer made money (P > 0.95) | 8 | 7 |
| Confident the pricer lost money (P < 0.05) | 0 | 0 |
| Median uplift per studio | +$1,610 | +$1,690 |
| Mean uplift per studio | +$2,665 | +$2,585 |
| Sum across all 40 studios | **+$106,600** | +$103,400 |
| Median 90% range width | $5,113 | $7,191 |

- **The pricer most likely helped almost every studio.** pricer days earned about **+2.8%** more than they would have without the pricer (median; mean +3.1%). On average, pricer days ran **4.2%** above normal days in the same week.
- **Total pilot difference** (all days, including the pricer's effect on normal days): about +$89,500 across studios. That's a little below the pricer-day uplift, because offers pulled some visits off normal days.

## Where the money came from

| Family | Studios | Mean uplift, % of pricer-day revenue | Total uplift |
|---|---|---|---|
| **Medical** (med spa, IV therapy) | 5 | **+7.3%** | **+$57,400** |
| Fitness | 20 | +2.3% | +$23,200 |
| Recreation (golf simulators) | 5 | +2.7% | +$10,600 |
| Beauty (nails, lash and brow) | 5 | +2.1% | +$9,000 |
| Wellness (sauna, float) | 5 | +3.0% | +$6,300 |

- **Medical is over half of all uplift.** The five medical studios are the five largest gains:

  | Studio | Uplift | P(made money) |
  |---|---|---|
  | S35 IV therapy | +$14,650 | 1.00 |
  | S37 med spa | +$13,095 | 0.99 |
  | S01 med spa | +$10,896 | 0.97 |
  | S19 IV therapy | +$10,461 | 0.96 |
  | S13 med spa | +$8,331 | 0.97 |

- **Offers look like the main driver.** Treated customers spent more than ghost-targeted holdout customers on pricer days, by an amount roughly equal to the whole estimated uplift (113% of it, summed across studios). On this descriptive split, pricing's net contribution is about zero or slightly negative. That's a rough split, not a separate estimate (see `DECISIONS.md`).
- **Leakage was small and mostly toward pricer days.** Treated customers spent slightly less on normal days (about −$306 per studio). That trims the uplift a little after correction.

## Where the method was least sure

**Widest ranges relative to pricer-day revenue** (all about 11–12 points wide):

| Studio | 90% range |
|---|---|
| S01 med spa | +$1,809 to +$19,131 |
| S19 IV therapy | +$612 to +$19,862 |
| S25 golf simulator | −$2,414 to +$2,618 |
| S35 IV therapy | +$5,741 to +$23,750 |
| S13 med spa | +$1,228 to +$14,688 |

**Closest to zero or negative:**
- S28 nail salon: −$1,564 (P = 0.33). Its pilot-only estimate is −$7,101; pooling pulls it toward the group.
- S09 yoga +$76, S32 pilates +$85, S10 boxing +$220, S29 pilates +$232: all about 50–65% likely positive.

**Pooled and pilot-only disagree strongly** for S06, S32 and S35. S35 is the biggest: pilot-only +$25,154 vs. pooled +$14,650.

**Short history:** S16 and S30 use level-only forecasts. Both still come out positive (+$1,710, +$1,657) but with wide ranges.

**Pilot alone not conclusive:** for 28 of 40 studios, P(made money) from the pilot alone moves by more than 10 points under a harsher prior. Most single-studio results lean on the pooled prior.

## Caveats

1. **Pricing-driven leakage isn't corrected.** Premiums pushing customers to normal days, or badges pulling them onto pricer days, can't be identified separately. The spillover check suggests a small net pull onto pricer days (−0.9 points), which would slightly flatter the uplift.
2. **The offer-leakage correction is noisy for some studios.** S19 is −$8,008 and S01 +$5,771 by the quick read. The Bayesian fit carries this uncertainty into the ranges.
3. **Pooling shrinks the extremes.** In Trial 1 this mattered for outlier studios. Here 92.5% of studios fall inside their leave-one-out prior, so the prior looks reasonable, but S35 and S28 are worth reading in both versions.
