# Decisions and assumptions (Trial 2: pilot benchmark)

**Method.** The hierarchical Bayesian attribution model built in Trial 1, from the **attribution spec**:

- prices randomized by day;
- the customer holdout ghost-logged;
- a two-layer model, with a leave-one-out prior from the other studios.

It's adapted to this benchmark's single design and its new estimand.

**Which document decides.** Where the spec and this trial's brief disagree, the spec decides modeling choices and the brief decides data handling, leakage rules and output format.

**No truth used.** No answer key, truth file or simulator code for Trial 2 was opened while building or running this.

## What changed from Trial 1, and why

| Topic | Trial 1 | Trial 2 | Reason |
|---|---|---|---|
| Estimand | Effect with the pricer fully on, $ per 30 days | **Pricer-day uplift**: realised revenue on the pricer days minus what those same days would have earned with no pricer, **total $ over the pilot** | The brief, section 2 |
| Offers | Separate effect φ (offer customers vs. holdout, total spend), added to pricing | **Inside the day comparison.** Offers are redeemable on pricer days only, so pricer days carry pricing *and* offers. Adding a separate offer term would count offers twice | The README, section 1 |
| Customer holdout | Measured the offer effect | Measures **offer leakage onto normal days** (ψ), the part the day comparison can't see | The brief, sections 5.6–5.7 |
| Designs | 4 | 1 (pricer days vs. normal days, 3 + 3 per weekday; offers 60/40) | |

## Data handling

- **Revenue.** Revenue is `earned_net`, summed by service date. Membership fees are excluded. Daily totals match `compute_daily_revenue.py` exactly for all 40 studios (`checks/arith_check.csv`).
- **Pre-booked seats** (booked at baseline prices before go-live) stay in, counted by service date. Those seats really were sold that way on the pricer days, so leaving them in matches a *realised* uplift.
- **Closed days** are never treated as $0 observations. They carry no revenue and aren't pricer days for the total.
- **Holidays.** Days with any `holiday` label are left out of the forecast averages and the backtest, as in Trial 1. They're also left out of the comparison that estimates θ. Open holiday pricer days **still count in the uplift total**, with the same relative effect θ applied to their actual revenue.
- **Promotions.** A day is flagged when the owner logged a promotion or `list_price` sits below the schedule's regular price. Flagged days stay in. The comparison without them is in `predictions/diagnostics.csv` (`alpha_unflagged`).

## Step 1: the counterfactual forecast (`solver/predict.py`)

This is unchanged from Trial 1:

- **Formula.** Level × seasonal factor × seat ratio, or level only, or last year's same day.
- **Method choice.** Whichever method has the smallest average |actual ÷ forecast − 1| on up to 10 rolling 42-day backtest windows in the year before the pilot wins. Each window uses only data from before it.
- **Short history.** Studios with less than 700 days of history (S16, S30) use level only.
- **Role.** The forecast only reduces noise; the randomization protects against bias.

## Step 2: studio-only estimate (`solver/estimate.py`)

- **Model.** OLS of r_d = actual ÷ forecast − 1 on a pricer-day indicator plus one constant per pilot week.
- **Use in pooling.** The coefficient α and its standard error are the studio-only estimate that other studios' Layer 1 sees.

## Step 3: the Bayesian model (`solver/bayes.py`)

**Layer 2: this studio's pilot**

`revenue_d ~ Normal(forecast_d · (1+λ) · (1+w_week) · (1+θ·B_d), σ_day · forecast_d)`

- **θ** is the pricer-day effect: pricing plus offers.
- **λ** calibrates the forecast over the window. It was added in Trial 1 so that a forecast miss across the whole window doesn't leak into θ.
- **Customers.** The model for targeted customers' **normal-day** spend is `Normal(h·(1+ψ·G_i), σ_cust)`. G_i is the intent-to-treat offer arm (treatment vs. ghost-targeted holdout), and h is the holdout's mean normal-day spend.

**Layer 1: other studios (pooled version)**

- **Structure.** θ_k = μ + a_family + b_type + γ·c_k + u_k, as in the spec, with the recency term fixed at 0.
- **Leave-one-out.** The other 39 studios' studio-only estimates (α_j, s_j) enter as noisy measurements, with each u_j integrated out analytically. Studio X's own α never enters its prior; `pool.py` asserts this.
- **Offer leakage.** ψ gets the same structure, using the other studios' studio-only ψ estimates.

**Priors**

| Quantity | Prior | Source |
|---|---|---|
| μ | N(0, 0.10) | Spec |
| σ_fam, σ_type | HalfNormal(0.03) | Spec |
| σ_studio | **HalfNormal(0.10)** | Carried over from Trial 1, see below |
| γ | N(0, 0.02) | Spec |
| σ_week | HalfNormal(0.10) | Spec |
| σ_day | HalfNormal(max(0.15, 2 × backtest σ)) | |
| λ | N(0, 0.25) | |
| ψ: overall | N(0, 0.5) | |
| ψ: spreads | HalfNormal(0.15) | |
| h | N(holdout mean, max(20, 0.5 × mean)) | |
| σ_cust | HalfNormal(2 × the larger arm sd) | |

- **Why σ_studio is 0.10, not the spec's 0.03.** In Trial 1 (a different benchmark), the spec's 0.03 put about 80% of the weight on the prior. That over-shrank studios that really were unusual, and the project owner prefers more weight on each studio's own data. In Trial 1 the data, not this prior, ended up deciding σ_studio. It's carried over as a lesson from Trial 1, not tuned on Trial 2.
- **Pilot-only version (to measure what pooling adds).** θ ~ N(0, 0.10) and ψ ~ N(0, 0.5), with no other studios. It's written to `predictions/predictions_pilot_only.csv`.

**Fits per studio**

| Fit | What it is |
|---|---|
| Pilot-only | No other studios, skeptical prior only |
| Pooled | Layer 1 + Layer 2 |
| Pooled, harsh prior | μ ~ N(0, 0.02) |
| Pilot-only, harsh prior | θ ~ N(0, 0.02) |
| Prior-only | Pooled with the pilot switched off |

**Sampler**

| Setting | Chains × draws | Tuning steps |
|---|---|---|
| Final | 4 × 2,000 (8,000 draws per fit) | 1,500, target acceptance 0.95 |
| Dev | 2 × 500 | 500 |
| Fake pilots | 2 × 400 | 400 |

- **Acceptance.** A fit passes when R-hat < 1.01, ESS > 400 and divergences are under 0.1% of draws. Otherwise it's refitted once at target acceptance 0.99.
- **Seeds** are fixed per studio and fit, so reruns give identical results.

## Step 4: from draws to dollars (`solver/pipeline.py`)

For each posterior draw:

```
uplift = Σ over open pricer days of  actual_d × θ / (1+θ)
         + ψ · h · N_treated × (pricer-day forecast total ÷ normal-day forecast total)
total  = uplift + ψ · h · N_treated
```

- **First term.** Realised pricer-day revenue minus its counterfactual: if pricer days run θ above "no pricer", the counterfactual is actual ÷ (1+θ). Using the *actual* pricer-day revenue, rather than the forecast, means day-to-day luck shared by both worlds isn't counted as uplift or loss.
- **Leakage correction.** The comparison measures pricer days *against normal days*, and the pricer itself moved normal days. Uplift = (pricer day − normal day) + (normal day − no-pricer day), so the normal-day change is added back, scaled to the pricer days' share of revenue.
  - **Measurement.** It's measured by the customer holdout: treated vs. ghost-targeted customers' normal-day spend.
  - **Direction.** Offers that pull visits onto pricer days make it negative. Won-back customers who also visit on normal days make it positive.
  - **Scaling.** It's realised: N_treated is the number of targeted customers who actually got offers. There's no scaling to "everyone gets offers".
- **Reported numbers.** Median, 5th and 95th percentiles, and P(uplift > 0). The optional `total_*` columns cover all pilot days.

## Leakage: what is and isn't handled

| Leakage source | Pushes the day comparison | Handled? |
|---|---|---|
| Offers pull visits from normal days onto pricer days | Up | **Yes**, via the ψ correction (targeted customers) |
| Won-back customers also visit on normal days | Down | **Yes**, via the ψ correction (targeted customers) |
| Premiums push some customers onto normal days | Down | **No.** Not identifiable separately; assumed small. The spillover check (normal days next to pricer days vs. other normal days) is reported |
| Badge discounts pull visits onto pricer days | Up | **No**, same reason |

## Pricing vs. offers

- Offers live inside θ.
- For description only, `predictions/diagnostics.csv` gives `offers_pricer_day_total`: the treated-minus-holdout difference in **pricer-day** spend × N_treated. It's a rough "how much of pricer-day uplift came from offers". It isn't added to the uplift, which would count offers twice.

## Self-check scope

- **Fake pilots** use history only and the pilot-only model, with the same 3 + 3 labelling within pairs.
- **Fake offer experiments** use a stand-in targeting rule (reachable drop-in or pack customers who booked 21–90 days before the window but not in the last 21), split 60/40.
- A pooled fake test isn't run. It would need fake results from every other studio. The pooled method's calibration is checked by the leave-one-out prior check instead.
