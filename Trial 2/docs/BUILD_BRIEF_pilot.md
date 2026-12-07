# Build brief: a probabilistic pricer attribution solver for the pilot benchmark

You're building a model that estimates **how much money the pricer made each business during its pilot**, with honest uncertainty. You'll develop and test it on the synthetic benchmark in `pilot_data/`. Read this file fully, then read `pilot_data/README.md`, before writing any code.

---

## 0. The method to implement

> **[FILL IN BEFORE HANDING THIS TO CLAUDE CODE]**
> Describe the method: the counterfactual, the model, the priors, how pooling across studios works, and how uncertainty is produced. Pasting the spec's math section works well.

If the method spec conflicts with this brief, the spec wins on **modeling choices**. This brief wins on **data handling, leakage rules and output format**. Where the spec is silent, choose the simplest defensible option, record it in `DECISIONS.md`, and keep going.

---

## 1. The setup

40 businesses (fitness classes, beauty, med spa, IV therapy, sauna, float, golf simulators). Each has:
- **about 2 years of history with the pricer off;**
- **a 6-week pilot.** Each service date is a **pricer day** or a **normal day**: 3 + 3 per weekday, randomized within consecutive pairs (`pilot/day_assignments.csv`).

The pricer's levers during the pilot:

| Lever | Active on | Notes |
|---|---|---|
| Slot pricing | Pricer days only | Premium on busy slots; visible discount badge on at-risk slots. Affects drop-ins; pack holders get half the badge as credit; members and ClassPass unaffected |
| Personal offers | Sent weekly; **redeemable on pricer days only** | Customers split 60/40 (`pilot/customer_assignments.csv.gz`). Holdout decisions are ghost-logged (`incentive_decisions.sent = 0`) |

---

## 2. What you're estimating

> **Pricer uplift = earned net revenue on the pricer days − what those same days would have earned with no pricer at all.**

- **Earned net revenue** = sum of `earned_net` by **service date**. Include pilot-date bookings made before go-live; they're in `bookings_pilot.csv.gz`.
- **Units:** dollars, **total over all pricer days in the pilot.** Not per day, and not per month.
- **"No pricer at all"** = no dynamic pricing on any day and no offers to anyone.
- **Membership fees are excluded.**
- **Optional secondary target:** the total pilot difference (all days), i.e. uplift plus whatever the pricer changed on normal days.

**Normal days are a close but imperfect stand-in for "no pricer."** Leakage is moderate:
- offers pull a few visits toward pricer days;
- premiums push a few away;
- a won-back customer may also visit on normal days.

Decide how your method treats this, and document it.

---

## 3. Rules (hard requirements)

1. **Allowed inputs:** the files in `pilot_data/`. Cross-studio pooling is allowed and encouraged.
2. **Leave-one-out pooling.** When a prior is learned from other studios' results, build studio X's prior from the **other 39** studios, then combine it with X's own pilot. Never let X's own result inform its own prior.
3. **No peeking.** Don't search for or infer from any answer key, truth file or simulator code. None of them are in the data package.
4. **No tuning to the score.** You won't have the truth. The user scores your output separately.

---

## 4. Data map

The full dictionary is in `pilot_data/README.md`.

| Where | What |
|---|---|
| `studios.csv` | One row per studio. Pooling tags: `business_type`, `family` (fitness / beauty / medical / wellness / recreation), `mode` (class / appointment), `city`, `city_population`, `booking_window_days`, prices, pilot dates |
| `studios/X/bookings_history.csv.gz` | All pre-pilot bookings. Key columns: `service_date`, `start_hour`, `slot_id`, `customer_id`, `payment_type`, `channel`, `status`, `earned_net` |
| `studios/X/schedule.csv.gz` | Slots with `capacity` and the regular `list_price`. Appointment businesses use hourly blocks with capacity = parallel providers |
| `studios/X/calendar.csv`, `weather.csv`, `promo_log.csv` (logged promos only), `comparison_studios.csv` (3 untreated nearby businesses, daily revenue) | Covariates and context |
| `studios/X/pilot/bookings_pilot.csv.gz` | Pilot bookings |
| `studios/X/pilot/day_assignments.csv` | Pricer day / normal day |
| `studios/X/pilot/customer_assignments.csv.gz` | Offer treatment / holdout |
| `studios/X/pilot/incentive_decisions.csv.gz` | Real and ghost offer decisions; join to `bookings_pilot.offer_id` for redemptions |
| `studios/X/pilot/price_decisions.csv.gz` | The pricer's per-slot forecast, action, price and incentive, and which price was live |
| `compute_daily_revenue.py` | Daily `earned_net`, attended, booked and capacity, with `period` and `arm` columns |

**Scale.** About 1.9 million historical bookings across 40 studios, about 47 MB compressed. Process one studio at a time.

---

## 5. Things to handle deliberately

1. **Pre-booked seats:** some pilot-date bookings were made at baseline prices before go-live.
2. **Closed days and holidays** (`calendar.csv`): never treat a closed day as a $0 observation.
3. **Seasonality and trend:** pilots start in different months, including November, December, January and June.
4. **Weekly swings:** whole weeks can run hot or cold. The pricer and normal days are paired within weekday, so compare within week where you can.
5. **Payment types:** members earn $0 per visit, packs a fixed credit value, ClassPass a fixed payout. Only drop-ins respond to price directly.
6. **Leakage** between pricer days and normal days, as in section 2.
7. **Offers vs. pricing.** The customer holdout lets you estimate the offer effect separately from the pricing effect. Use it if your method allows.
8. **Small samples:** two studios have about 13–14 months of history, and the smallest do about 25 bookings a day. You must still produce an answer, with appropriately wide uncertainty.
9. **The pricer doesn't always help.** Don't build in a positive effect.

---

## 6. Output

Write `predictions.csv`, one row per studio:

| Column | Meaning |
|---|---|
| studio_id | S01..S40 |
| uplift_estimate | Pricer uplift, $ total over the pilot's pricer days (the posterior median, if Bayesian) |
| lo90, hi90 | 90% interval |
| p_positive | probability the uplift is above $0 |
| total_estimate, total_lo90, total_hi90 | optional: total pilot difference |

Also write `diagnostics.csv`, one row per studio:
- prior mean and sd, if any;
- the pilot-only estimate and its standard error;
- the weight on the prior;
- sampler diagnostics (R-hat, effective sample size, divergences);
- warnings.

---

## 7. Self-checks (no truth needed)

1. **Fake pilots in history.** For each studio, take 42-day windows of pre-pilot history, apply the same 3 + 3 per weekday random labelling, and run the full method. The pricer didn't exist then, so the average estimate should be about $0, the 90% intervals should contain $0 about 90% of the time, and `p_positive` > 0.95 should happen in at most about 5% of windows. Use at least 20 windows per studio where history allows.
2. **Pooling sanity check.** Compare each studio's pilot-only estimate with its pooled estimate, and flag large disagreements.
3. **Arithmetic check.** Your daily totals must match `compute_daily_revenue.py`.

Report the results in `SELF_CHECK.md`.

---

## 8. Engineering expectations

- **Python 3.** pandas, numpy and scipy, plus PyMC or NumPyro if the method is Bayesian.
- **Structure:**
  - `solver/` package: `load.py`, `daily.py`, `predict.py` (the counterfactual / baseline forecast), `estimate.py`, `pool.py` (if pooling), `report.py`.
  - CLI: `python -m solver --data pilot_data --out predictions.csv [--studios S01,S02]`.
- **Reproducible:** fixed seeds; rerunning gives identical results.
- **Fast:** all 40 studios in minutes. Use fewer MCMC draws while developing, and state the final setting.
- **Develop on 3 studios first:** one class studio, one appointment business, and one with short history. Then run all 40.
- **Deliverables:**
  - `predictions.csv`, `diagnostics.csv`;
  - `SELF_CHECK.md`;
  - `DECISIONS.md`: every assumption, including pre-booked seats, closed days, leakage, offers vs. pricing, and pooling;
  - `RESULTS.md`: what the method found across the 40 studios and where it was least sure.
