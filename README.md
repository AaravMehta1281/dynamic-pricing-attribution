# Dynamic pricer attribution

[![tests](https://github.com/AaravMehta1281/dynamic-pricing-attribution/actions/workflows/tests.yml/badge.svg)](https://github.com/AaravMehta1281/dynamic-pricing-attribution/actions/workflows/tests.yml)

**Did the pricing actually make money?** Dynamic-pricing tools say they raise revenue, but the usual way to measure it (holding back 20% of time slots) is noisy and misses most of the effect. This project is an attribution engine that randomizes prices by day, compares each day with its own forecast, and uses a hierarchical Bayesian model to borrow strength from similar businesses.

*Python · PyMC · pandas · Bayesian hierarchical modelling · causal inference · experiment design*

## Highlights

On a synthetic 40-business benchmark (Trial 2), scored blind against the true uplift:

- **Calibrated uncertainty:** the 90% ranges contained the truth for 95% of businesses, vs. 25% for the standard 80/20 slot holdout.
- **Lower error:** average error was $1,468, vs. $3,615 for the slot holdout and $2,514 for the same model without pooling.
- **Right direction:** the sign of the effect was right for 39 of 40 businesses, and the correlation with the truth was 0.84 (slot holdout: 0.16).
- **Offers matter:** personal offers made up 86% of the true uplift, and the slot holdout can't measure them at all.
- **Blind evaluation:** the model was built and its predictions were finalized before the answer key was opened, and every decision and self-check is documented. (The original commit history was consolidated into one commit when the repository was published.)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/trial2_estimate_vs_truth_dark.png">
  <img alt="Two scatter plots of estimated vs. true uplift per studio. Hierarchical model: 40 studios, 95% of 90% ranges contain the truth, average error $1,468. Slot-holdout baseline: 16 studios, 25% of ranges contain the truth, average error $3,615." src="figures/trial2_estimate_vs_truth_light.png">
</picture>

*Each dot is one studio's estimate, plotted against the true uplift; the bar is its 90% range. Points on the dashed line are perfect. Hollow dots are studios whose range missed the truth. Made by [`figures/make_figures.py`](figures/make_figures.py) from the committed score files.*

All data is synthetic.

## How the project evolved

1. **Trial 1: build to the spec, then score blind.** I implemented an attribution spec on a benchmark with seven alternative pilot designs per studio and scored it against the answer key only once it was finished. Two lessons: the pilots were too noisy for the studio tags (business type, family) to help, and the spec's tight pooling prior (σ_studio ~ HalfNormal(0.03)) put about 80% of the weight on other studios. That made it over-shrink the genuinely unusual ones: one studio truly lost about $18k a month, while the pooled model said it gained. I loosened that prior to HalfNormal(0.10) and labelled the change as truth-informed.
2. **Build the baseline properly.** To make the comparison fair, I implemented the standard 80/20 slot holdout faithfully from its spec, plus a visitor-level variant. Its 90% ranges contained the truth only 60% of the time.
3. **Trial 2: a new benchmark, scored blind again.** I kept the looser prior as a lesson from Trial 1 (it was not tuned on Trial 2) and used the customer holdout to measure how offers shifted spending onto normal days, which the day contrast alone can't see. Scored blind, 95% of its 90% ranges contained the truth. Offers turned out to drive most of the uplift (86%), which is exactly the part a slot holdout can't measure.

Every assumption is in each trial's `docs/DECISIONS.md`, and the checks that need no answer key (fake pilots run on pre-pilot history, and an arithmetic check) are in `docs/SELF_CHECK.md`.

## Details

The goal is to estimate how much money a dynamic pricer (dynamic pricing plus personal offers) made each business during a pilot, with honest uncertainty, on two synthetic 40-studio benchmarks.

**The main method** follows an attribution spec:
- prices are randomized by calendar day, and offers by customer with a ghost-logged holdout;
- each day is compared with its own forecast from history;
- a **hierarchical Bayesian model** (PyMC) combines each studio's pilot with a leave-one-out prior learned from the other studios.

**For comparison,** a **slot-holdout baseline** (an 80/20 split of time slots, the method commonly used in production) is implemented and scored on the same data.

| | [Trial 1](trial1-multi-design/) | [Trial 2](trial2-pilot/) |
|---|---|---|
| Benchmark | 7 alternative pilot designs per studio | One design: pricer-on days vs. normal days, offers redeemable on pricer-on days only |
| Target | Pricer fully on vs. off, $ per 30 days | Pricer-day uplift, total $ over the pilot |
| Hierarchical model (pooled), `day_5050` / main design | Average error $2,021, coverage 82.5% | **Average error $1,468, coverage 95%, direction right 39 of 40** |
| Pilot-only version | $2,054, 90% | $2,514, 90% |
| Slot-holdout baseline | $2,034, **60%** (30 studios) | $3,615, **25%** (16 studios) |
| Main lesson | Pilots too noisy for the studio tags to help; pooling over-shrank outliers | Tags carried real signal (medical studios gain more); pooling clearly helped. Offers were 86% of the true uplift, and the slot holdout can't see them |

Each trial folder has its own README, with `docs/` (decisions, self-checks, results, answer-key comparisons), `predictions/`, `checks/`, `scores/` and `solver/`.

## Repository layout

| Path | What's in it |
|---|---|
| [`trial1-multi-design/`](trial1-multi-design/) | Trial 1: solver, predictions, scores, self-checks and docs (seven pilot designs per studio) |
| [`trial2-pilot/`](trial2-pilot/) | Trial 2: the same structure, plus unit tests in `tests/` |
| [`figures/`](figures/) | The headline chart and the script that rebuilds it from committed scores |
| [`.github/workflows/`](.github/workflows/) | CI: runs the unit tests and rebuilds the figures on every push |

Each trial folder has its own README with run commands and a module-by-module map of `solver/`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## What runs without the benchmark data

- **Unit tests:** `cd trial2-pilot && ../.venv/bin/python -m pytest`. These check each estimator against hand-calculated answers on small synthetic inputs: the day contrast, the customer-holdout statistics, the fake-pilot assignment, the slot-holdout uplift and its interval, the bootstrap, and the likelihood used in the Bayesian model.
- **Figures:** `.venv/bin/python figures/make_figures.py` rebuilds the chart from the committed score files.
- **Results:** every prediction, diagnostic, score and self-check output is committed under each trial's `predictions/`, `scores/` and `checks/`.

## Data

The two benchmark packages (synthetic booking data for 40 studios, plus a separate answer key with the true uplift) aren't included in this repository. With a benchmark package in a trial folder, run the full pipeline from there, e.g. `cd trial2-pilot && ../.venv/bin/python -m solver`.

The hierarchical model was built and run without its trial's answer key, which was opened only to score finished predictions. The exceptions are stated in the docs:
- In Trial 1, one prior (σ_studio) was loosened after scoring.
- The slot-holdout baseline was run on Trial 2 after that key had been opened. Its choices come straight from the baseline's spec.
