# Trial 2: pilot benchmark (pricer-on days vs. normal days)

40 synthetic studios, each with about 2 years of history and a 6-week pilot:
- **Days:** each service date is a pricer-on day or a normal day, 3 + 3 per weekday.
- **Offers:** split 60/40 by customer, redeemable on pricer-on days only.

**Target:** the **pricer-day uplift**: realised pricer-on-day revenue minus what those same days would have earned without the pricer, total $ over the pilot. See [the build brief](docs/BUILD_BRIEF_pilot.md).

## Results at a glance (scored against the answer key)

| Method | Studios | Average error | 90% range contains truth | Direction correct | Correlation |
|---|---|---|---|---|---|
| **Hierarchical Bayesian model (pooled)** | 40 | **$1,468** | **95%** | **97.5%** | **0.84** |
| Same model, pilot-only | 40 | $2,514 | 90% | 80% | 0.66 |
| Best answer-key baseline (raw difference) | 40 | $1,992 | 92.5% | 85% | 0.80 |
| Slot-holdout baseline | 16 | $3,615 | 25% | 81% | 0.16 |

## Where things are

| Folder | Contents |
|---|---|
| [`docs/`](docs/) | [DECISIONS](docs/DECISIONS.md) (every assumption), [SELF_CHECK](docs/SELF_CHECK.md) (no-truth checks), [RESULTS](docs/RESULTS.md) (findings, written before scoring), [RESULTS_vs_ANSWER_KEY](docs/RESULTS_vs_ANSWER_KEY.md), [PRODUCTION_SLOT_HOLDOUT_RESULTS](docs/PRODUCTION_SLOT_HOLDOUT_RESULTS.md), the build brief |
| `predictions/` | `predictions.csv` (pooled), `predictions_pilot_only.csv`, `diagnostics.csv`, `predictions_production*.csv` |
| `checks/` | Fake pilots in history, arithmetic check, run logs, summary tables |
| `scores/` | Per-studio scores against the answer key (`score.py` output) |
| `solver/` | The code (below) |
| `tests/` | Unit tests that need no benchmark data: `../.venv/bin/python -m pytest` |
| `scratch/` | Development runs (not committed) |
| Data and answer-key folders | Kept local and git-ignored, **never committed** |

## Run (from this folder)

```bash
../.venv/bin/python -m solver                                                # -> predictions/ (4 chains x 2,000 draws)
../.venv/bin/python -m solver --studios S02,S01,S16 --setting dev --out scratch/t3.csv
../.venv/bin/python -m solver.selfcheck arith                                 # -> checks/arith_check.csv
../.venv/bin/python -m solver.selfcheck fake --windows 20                     # -> checks/fake_pilots.csv
../.venv/bin/python -m solver.summary                                         # summary tables
../.venv/bin/python -m solver.production run                                  # slot-holdout baseline -> predictions/
../.venv/bin/python -m solver.production fake --windows 20 --boot 1000        # -> checks/fake_production.csv
```

## Code (`solver/`)

| Module | Role |
|---|---|
| `load.py` | Loads one studio |
| `daily.py` | Daily revenue, attendance and capacity by service date |
| `predict.py` | The counterfactual forecast of each day, with the backtest |
| `estimate.py` | Studio-only estimates: the pricer-on vs. normal-day comparison, and the customer holdout (normal-day leakage) |
| `pool.py` | Leave-one-out inputs for the hierarchical prior |
| `bayes.py` | PyMC models (pilot-only and pooled) |
| `pipeline.py` | Orchestration; posterior draws → dollars |
| `report.py`, `summary.py` | Output rows and tables |
| `selfcheck.py` | Fake pilots, arithmetic check |
| `production.py`, `production_core.py` | Slot-holdout baseline, for comparison |
