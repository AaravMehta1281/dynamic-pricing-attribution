# Dynamic pricer attribution solver

This solver estimates how much money a dynamic pricer's pilot made each business, with honest uncertainty. It follows an attribution spec:

- prices are randomized by calendar day and personal offers by customer, with a ghost-logged holdout;
- each day is compared with its own forecast from history;
- a two-layer hierarchical Bayesian model (PyMC) combines the studio's pilot with the results of similar studios, learned leave-one-out.

It is developed and tested on a synthetic 40-studio benchmark. The benchmark data isn't included in this repository.

Every studio and design gets **two** distributions:

| File | What |
|---|---|
| `predictions.csv` | Pooled: the studio's pilot combined with a prior learned from the other 39 studios. |
| `predictions_pilot_only.csv` | Pilot-only: the same model with only the skeptical prior, so the effect of pooling can be judged directly. |
| `diagnostics.csv` | Prior, studio-only estimates, prior share, sampler diagnostics, the spec's validation checks and warnings. |

The docs: [DECISIONS.md](docs/DECISIONS.md) lists every assumption, [RESULTS.md](docs/RESULTS.md) has the findings and the scores against the benchmark answer key. [SELF_CHECK.md](docs/SELF_CHECK.md) has the checks that need no truth.

## Setup

```bash
python3 -m venv ../.venv
../.venv/bin/pip install -r ../requirements.txt
```

Put the benchmark data in the solver's default data folder (set in `solver/__main__.py`), or pass another with `--data`.

## Run

```bash
# one design, all 40 studios (spec sampler settings: 4 chains x 2,000 draws)
../.venv/bin/python -m solver --design day_5050 --out predictions/predictions.csv

# every supported design, fast development settings, a few studios
../.venv/bin/python -m solver --design all --setting dev --studios S07,S13,S08 --out scratch/predictions.csv

# self-checks
../.venv/bin/python -m solver.selfcheck arith
../.venv/bin/python -m solver.selfcheck fake --design day_5050 --windows 20
../.venv/bin/python -m solver.summary --pred predictions/predictions.csv --diag predictions/diagnostics.csv
```

Supported designs: `day_5050`, `day_2of3`, `week_pairs` and `aa_day_5050`. The others (`slot_8020`, `customer_5050`, `always_on`) are skipped; [DECISIONS.md](docs/DECISIONS.md) explains why.

## Layout

| Module | Role |
|---|---|
| `solver/load.py` | Loads a studio's data with exactly one design, which enforces the leakage rule. |
| `solver/daily.py` | Step 1: daily revenue, forecasts (level, seasonal, last year) and the backtest. |
| `solver/pricing.py` | Steps 2–3: day-level pricing effect, where the gain came from, spillover, balance and promo flags. |
| `solver/offers.py` | Step 4: offer effect from the customer holdout. |
| `solver/bayes.py` | Step 5: PyMC models (pilot-only and leave-one-out pooled). |
| `solver/pipeline.py` | Orchestration and Step 6 (dollars per month). |
| `solver/report.py`, `solver/summary.py` | Output rows and summary tables. |
| `solver/selfcheck.py` | Fake pilots in history, and the arithmetic check. |

## Slot-holdout baseline (for comparison)

`solver/production.py` implements a common production measurement: the slot-level 80/20 holdout, plus the visitor-level split variant. It runs on the benchmark's `slot_8020` and `customer_5050` designs. Results and the comparison are in [PRODUCTION_8020_RESULTS.md](docs/PRODUCTION_8020_RESULTS.md).

```bash
../.venv/bin/python -m solver.production fake --windows 20 --boot 1000   # truth-free fake pilots
../.venv/bin/python -m solver.production run --boot 5000                 # writes predictions_production.csv
```
