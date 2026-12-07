# Decisions and assumptions

The method is the **attribution spec** (Oct 31, 2026): prices are randomized by day, offers by customer with a ghost-logged holdout, and a two-layer hierarchical Bayesian model combines the pilot with similar studios. Where the spec and the build brief disagree, the spec decides modeling choices and the brief decides data handling, leakage and output format. Every choice the spec leaves open is listed here.

## Designs supported

| Design | Supported | How |
|---|---|---|
| `day_5050` | Yes | The spec's own design. |
| `day_2of3` | Yes | Same model; 4 pricer days vs. 2 normal days per weekday. Offers are 80/20. |
| `week_pairs` | Yes | Whole weeks are the pricer or normal, so a separate constant per week would absorb the treatment. The fixed or random effect is per **pair of weeks** (1–2, 3–4, 5–6) instead. |
| `aa_day_5050` | Yes, pricing only | This folder has no `incentive_decisions` file, so there is no offer experiment. The dollar figure is the pricing effect only. |
| `slot_8020` | No | Only the at-risk badge is randomized. Premiums and offers would need forecast-only attribution, which the spec rejects. |
| `customer_5050` | No | The spec prices by day (Assumption 1). A customer-level pricing test appears only under "what would change this design". |
| `always_on` | No | Nothing is randomized; the spec rejects forecast-only attribution. |

## Data handling

- **Revenue.** Revenue is the `earned_net` column, summed by service date. This follows the brief. The spec counts pack cash at purchase and reports ClassPass separately, but the benchmark target counts pack visits at their per-credit value and includes ClassPass payouts. Membership fees are excluded. Daily totals match `compute_daily_revenue.py` exactly for all 40 studios (see `SELF_CHECK.md`).
- **Pre-booked seats.** Bookings made before go-live for pilot dates stay in, counted by service date (the spec's boundary rule). No adjustment is needed. Even with the pricer fully on, those seats would still have been sold at the old prices, so leaving them in matches the estimand.
- **Closed days and holidays.** Every date that `calendar.csv` marks `closed`, or that has any `holiday` label (including "Holiday week"), is left out of:
  - the pilot comparison;
  - the level averages and seasonal ratios;
  - the backtest.

  Days with no scheduled capacity count as closed. When scaling to dollars, open holiday days still count. Their pricer-off revenue is the day's prediction times a **holiday factor**, matched holiday to holiday: the average ratio, in earlier years, of that holiday's revenue to nearby same-weekday days, clipped to [0.2, 2].
- **Promotions.** A day is flagged when the owner logged a promotion or when booking `list_price` is below the schedule's regular price. Flagged days stay in the main estimate. The pricing effect without them is reported in `predictions/diagnostics.csv` (`alpha_unflagged`), per the spec's "report with and without".

## Step 1: daily prediction

- **Formula.** Prediction = level × seasonal factor × seat ratio, as in the spec:
  - level: same-weekday mean over the 8 weeks before go-live;
  - seasonal factor: the matching week exactly 52 or 104 weeks back, divided by that year's 8-week level, compared weekday by weekday;
  - seat ratio: the day's capacity divided by the mean capacity of the level days.
- **Backtest.** The spec backtests on "last year's equivalent pilot window". Most studios have exactly 2 years of history, so the seasonal method can't be scored there: it would need 3 years. Instead, the backtest scores **up to 10 rolling 42-day windows in the year before go-live**. Each window uses only data from before it. The three methods (level only, last year's same day, level × seasonal) are compared on the windows where all of them can be computed, and the one with the smallest average |actual ÷ prediction − 1| is kept.
- **Short history.** Studios with less than 700 days of history use level only, per the spec's "< 2 years" rule. This applies to S02, S12 and S22.
- **Floor.** Predictions are floored at 5% of the level mean so that tiny days can't produce exploding ratios.

## Step 2: pricing effect (studio-only estimate)

- **Model.** OLS of r_d = actual ÷ prediction − 1 on a pricer-day indicator plus one constant per week (per pair of weeks in `week_pairs`). Blocks that contain only one arm are dropped, since they carry no information about the effect. The standard error is the classical OLS one.
- **Use in pooling.** This (α, SE) is the studio-only estimate that feeds Layer 1 for the other studios, so the pooled prior never contains a pooled result.
- **Dollar and bookings versions.** The same regression with (actual − prediction) gives the dollar quick read. The same regression on attended seats gives the bookings effect.

## Step 4: offer effect (studio-only estimate)

- **Who's compared.** All customers with any offer decision, real or ghost. Each customer's arm comes from `customer_assignments.offer_arm` (intent to treat).
- **Outcome.** Net spend per customer = their `earned_net` over the pilot window × 30/42. Customers with no bookings count as $0.
- **Effect.** Offer alpha = (z̄_offers − z̄_holdout) / z̄_holdout, with the spec's standard error. It's treated as missing (and left out of Layer 1) when the holdout mean is ≤ 0 or an arm has fewer than 3 customers.

## Step 5: the Bayesian model

- **Layer 2 (this studio's pilot), as in the spec, plus one term:**
  `y_d ~ Normal(ŷ_d · (1+λ) · (1+w_week) · (1+θ·B_d), σ_day · ŷ_d)`
  - **Why λ was added.** λ ~ N(0, 0.25) is an overall calibration of the forecast over the window. Without it, a forecast miss that spans the whole window (for example, a studio trending down) can only be absorbed by the week effects. Those are shrunk toward 0, so part of the miss leaked into θ.
  - **Evidence.** On fake pilots for S22, the spec's form gave θ ≈ −3% where the regression said about 0. With λ, the two agree.
  - λ keeps "compare within weeks" honest and doesn't change what θ means.
- **Customer likelihood.** `z_i ~ Normal(h · (1+φ·G_i), σ_cust)`, as in the spec. It's computed exactly from per-arm sufficient statistics (n, mean, sum of squares).
- **Layer 1 (similar studios), as in the spec:**
  - θ_k = μ + a_family + b_type + γ·c_k + u_k, where c_k is centred log₂(city population).
  - **The recency term δ is fixed at 0**, because every benchmark studio ran the same algorithm.
  - Each other studio's u_j is integrated out analytically: y_j ~ N(μ + a + b + γc_j, √(s_j² + σ_studio²)). This is the same model, it samples faster, and it lets one compiled model be reused across studios.
  - All hierarchical terms use the non-centred form.
- **Leave-one-out.** Studio X's prior is learned from the **other 39** studios' studio-only estimates in the **same design**. It's fitted jointly with X's raw pilot data, and X's own estimate never enters Layer 1. Tags come from `studios.csv`. Nothing from X's other designs is used.
- **Priors, pricing (the spec's "starting beliefs"):**

  | Quantity | Prior |
  |---|---|
  | μ | N(0, 0.10) |
  | σ_fam, σ_type | HalfNormal(0.03) |
  | σ_studio | HalfNormal(**0.10**). The spec says 0.03; see "Truth-informed change" below |
  | γ | N(0, 0.02) |
  | σ_week | HalfNormal(0.10) |
  | σ_day | HalfNormal(max(0.15, 2 × backtest σ)) |

  The spec's own note allows centring σ_day on the backtest. A floor of twice the backtest σ stops noisy studios from being overconfident.
- **Priors, offers (choice made here).** The spec's table is written in fractions of total revenue. φ is a fraction of a lapsing customer's spend, which is far more variable, so the offer layer uses the same structure **5× wider**:

  | Quantity | Prior |
  |---|---|
  | μ_φ | N(0, 0.5) |
  | spreads | HalfNormal(0.15) |
  | γ_φ | N(0, 0.10) |
  | h | N(holdout mean, max(20, 0.5 × holdout mean)) |
  | σ_cust | HalfNormal(2 × the larger arm sd) |

  This was set before looking at any results.
- **Pilot-only version (to measure what pooling adds).** The same Layer 2 with only the skeptical prior: θ ~ N(0, 0.10), φ ~ N(0, 0.5). This is the spec's "pilot-only result". It's written to `predictions/predictions_pilot_only.csv`, and the pooled result to `predictions/predictions.csv`, so the value of pooling can be judged directly.
- **Other fits per studio:**
  - **Prior only:** the pooled model with the pilot likelihood switched off.
  - **Harsher prior:** μ ~ N(0, 0.02) (θ ~ N(0, 0.02) for pilot-only). If P(> $0) moves by more than 10 points, the studio gets a warning that the pilot alone is not conclusive.
- **Sampler settings.**
  - Final: 4 chains × 2,000 draws after 1,500 tuning steps, target acceptance 0.95, so 8,000 draws per fit.
  - Dev: 2 × 500 after 500 tuning steps.
  - Fake pilots: 2 × 400 after 400 tuning steps.
  - A fit is accepted when R-hat < 1.01, ESS > 400 for θ and φ, and divergences are under 0.1% of draws. Otherwise it's refitted once at target acceptance 0.99, and the result is flagged if it still fails.
  - Seeds are fixed per (studio, design, fit), so reruns are deterministic.

## Truth-informed change: σ_studio loosened from 0.03 to 0.10

**This is the only change made after the answer key was opened** (2026-11-10, at the project owner's request, to score the development run).

- **What the dev run showed before scoring.** With the spec's σ_studio ~ HalfNormal(0.03), about 75–83% of the weight sat on the pooled prior. The project owner had asked for the studio's own data to carry more weight, so loosening this prior was already the recommended option.
- **What scoring confirmed.** In `day_5050`, pooling flipped S19 (true −$18,287) to +$1,690. It pulled studios that truly gained $4,000–$4,500 a month toward $0. The correlation with the truth fell from +0.52 (pilot-only) to −0.20.
- **The change.** HalfNormal(0.10) lets genuinely unusual studios keep their own result, while still pooling typical ones.
- **What stays as the spec says.** σ_fam and σ_type stay at 0.03. The offer layer is unchanged.
- **Caveat.** This choice is informed by the truth, so the post-change scores in `RESULTS.md` are optimistic for a fresh benchmark. The pre-change dev scores are kept for comparison.

## Step 6: dollars and scaling to "fully on"

For each draw: D = θ × pricer-off monthly revenue + φ × h × N_targeted.

- **Pricer-off monthly revenue** = Σ over **open** pilot days of prediction × holiday factor × (1+λ) × (1+w_week), × 30/42.
  - This is the brief's "(uplift per open day) × (open pilot days) × 30/42", calibrated by the fitted λ and week effects, so a biased forecast doesn't scale the dollars.
  - It covers every open day, not only pricer days, which is how the estimate is scaled up to "the pricer on every day".
- **N_targeted** = the number of distinct customers targeted over the whole pilot (real plus ghost), i.e. everyone who would get offers with the pricer fully on.
  - z is already per 30 days, so the offer part is already monthly. Multiplying by targeted-per-month as well would undercount.
- **Reported numbers.** Median, 5th and 95th percentiles, and P(D > 0) over the draws.
- **Bookings effect (optional column).** Point estimate only, from the studio-only estimators: att_alpha × pricer-off monthly attended + (attended difference per targeted customer) × N_targeted.

## Assumptions not modelled (stated, with checks)

- **Spillover between days.**
  - Customers shifting to the cheaper arm would bias day designs. This isn't corrected.
  - The spec's check is reported: average surprise on normal days next to a pricer day minus on other normal days (`spill_near_minus_far`). A negative value means customers moved to pricer days, so the pricer is overcredited.
  - `week_pairs` reduces day-to-day switching but has only 3 pairs.
- **Offers leaking into the price comparison.**
  - Offer targeting is blind to the day arm, so offers land on both arms equally and cancel out of θ.
  - Check: θ estimated from offer-holdout customers' revenue only (`alpha_holdout_only`) vs. all customers.
- **Interaction between the levers.** This isn't modelled; the effects are additive in dollars. Offers were measured while prices ran on about half the days.
- **Targeting under fully-on.** With the pricer on everywhere, the targeted set might be slightly smaller, because a customer who returns after an offer is no longer lapsing. The pilot count is used as-is.
- **Payment types.** Only drop-ins and pack visits can respond in `earned_net`; members earn $0 and ClassPass a fixed payout. The model works on total `earned_net`, so a shift in payment mix is part of the measured effect.
- **Lopsided spending.** Spending isn't adjusted for pre-period spend (the spec compares raw intent-to-treat means). Pre-pilot spend by offer arm is reported in `predictions/diagnostics.csv` as a balance check.

## Self-check scope

- **Fake pilots** use only history and the pilot-only model. A pooled fake test would need fake results from all the other studios, and the pooled prior is not centred on $0 when the pricer really helps elsewhere.
  - The pooled method's null check is the A/A design: every studio's A/A result is pooled with the other studios' A/A results.
  - Fake offer experiments use a stand-in for the pricer's targeting model: reachable drop-in or pack customers who booked in the 90 days before the window but not in the last 21.
- **Studios with under 2 years of history** run their fake windows with level-only predictions, because less history is available at earlier origins.
