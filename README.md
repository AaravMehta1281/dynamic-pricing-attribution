# Dynamic pricer attribution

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

Trial 1 was humbling: the pilots were too noisy for the business tags to help, and pooling over-shrank the outliers. Trial 2 built on those lessons.

All data is synthetic.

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

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Then run commands from inside a trial folder (see its README), e.g. `cd trial2-pilot && ../.venv/bin/python -m solver`.

**Data and answer keys aren't in this repository.** Each trial's data and answer-key folders are kept local and git-ignored. The hierarchical model was built and run without its trial's answer key, which was opened only to score finished predictions. The exceptions are stated in the docs:
- In Trial 1, one prior (σ_studio) was loosened after scoring.
- The slot-holdout baseline was run on Trial 2 after that key had been opened. Its choices come straight from the baseline's spec.
