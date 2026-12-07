"""Data-free tests: each estimator is checked on small synthetic inputs with a known answer.

Run from trial2-pilot/:  ../.venv/bin/python -m pytest
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from solver.estimate import diff_effect, group_stats, ols_effect, rel_effect
from solver.production_core import cluster_bootstrap, mh_risk_difference, slot_uplift
from solver.selfcheck import fake_assignment


# ---------------------------------------------------------------- day contrast (OLS with week blocks)
def test_ols_recovers_exact_effect_with_block_offsets():
    # 6 weeks x 6 days, half pricer days; each week has its own level, pricer days are +7% on top.
    rng = np.random.default_rng(0)
    block = np.repeat(np.arange(6), 6)
    B = np.tile([1, 0, 1, 0, 1, 0], 6)
    y = rng.normal(0, 0.2, 6)[block] + 0.07 * B
    alpha, se, n = ols_effect(y, B, block)
    assert alpha == pytest.approx(0.07, abs=1e-12)
    assert n == 36
    assert se == pytest.approx(0, abs=1e-12)


def test_ols_noisy_effect_within_its_standard_error():
    rng = np.random.default_rng(1)
    block = np.repeat(np.arange(40), 6)
    B = np.tile([1, 0] * 3, 40)
    y = rng.normal(0, 0.3, 40)[block] + 0.05 * B + rng.normal(0, 0.1, block.size)
    alpha, se, _ = ols_effect(y, B, block)
    assert abs(alpha - 0.05) < 3 * se
    # textbook SE for a balanced within-block difference: sigma * sqrt(1/n1 + 1/n0)
    assert se == pytest.approx(0.1 * np.sqrt(2 / 120), rel=0.15)


def test_ols_drops_blocks_without_both_arms_and_missing_values():
    block = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    B = np.array([1, 0, 1, 0, 1, 1, 1, 0])  # block 2 has no normal day -> uninformative
    y = np.array([0.1, 0.0, 0.3, 0.2, 9.0, 9.0, np.nan, 0.5])
    alpha, _, n = ols_effect(y, B, block)
    # block 2 has no normal day; dropping the NaN leaves block 3 with no pricer day. Only blocks 0-1 remain.
    assert n == 4
    assert alpha == pytest.approx(0.1)


def test_ols_returns_nan_when_not_estimable():
    alpha, se, n = ols_effect([0.1, 0.2], [1, 0], [0, 0])
    assert np.isnan(alpha) and np.isnan(se) and n == 2


# ---------------------------------------------------------------- customer holdout
def test_group_stats_and_effects_match_hand_calculation():
    z = [10, 12, 14, 5, 5, 8]
    G = [1, 1, 1, 0, 0, 0]
    st = group_stats(z, G)
    assert (st["nT"], st["meanT"], st["ssT"]) == (3, 12.0, 8.0)
    assert (st["nH"], st["meanH"], st["ssH"]) == (3, 6.0, 6.0)
    d, d_se = diff_effect(st)
    assert d == 6.0
    assert d_se == pytest.approx(np.sqrt(4 / 3 + 3 / 3))
    r, r_se = rel_effect(st)
    assert r == pytest.approx(1.0)
    assert r_se == pytest.approx(np.sqrt(4 / 3 + 3 / 3) / 6)


def test_holdout_effects_are_nan_for_tiny_or_degenerate_groups():
    assert np.isnan(rel_effect(group_stats([1, 2, 3, 0, 0, 0], [1, 1, 1, 0, 0, 0]))[0])  # holdout mean 0
    assert np.isnan(diff_effect(group_stats([1, 2], [1, 0]))[0])  # one customer per arm


# ---------------------------------------------------------------- fake pilots (self-check machinery)
def test_fake_assignment_is_balanced_within_each_weekday():
    dates = pd.date_range("2025-01-06", periods=42)  # 6 of each weekday
    for seed in range(20):
        B = fake_assignment(dates, np.random.default_rng(seed))
        per_weekday = B.groupby(B.index.day_of_week).sum()
        assert (per_weekday == 3).all()


# ---------------------------------------------------------------- slot-holdout baseline
def slots(fill_t, fill_c, n=20, cap=10, value=25.0):
    rows = []
    for i in range(n):
        treat = int(i < n // 2)
        bk = round((fill_t if treat else fill_c) * cap)
        rows.append(dict(slot_id=i, treat=treat, wd=i % 5, capacity=cap, web_bk=bk,
                         web_gross=bk * value, web_disc=bk * 2.0))
    return pd.DataFrame(rows)


def test_slot_uplift_is_zero_gross_when_fills_match():
    u = slot_uplift(slots(0.5, 0.5))
    assert u["gross"] == pytest.approx(0)
    assert u["net"] == pytest.approx(-u["disc"])


def test_slot_uplift_counts_extra_seats_at_their_value():
    u = slot_uplift(slots(0.8, 0.5))  # 10 treated slots x 10 seats x 0.3 extra fill x $25
    assert u["gross"] == pytest.approx(10 * 10 * 0.3 * 25)
    assert u["disc"] == pytest.approx(10 * 8 * 2.0)


def test_slot_uplift_needs_both_arms():
    assert slot_uplift(slots(0.5, 0.5).assign(treat=1)) is None


def test_mh_risk_difference_and_interval():
    rd, lo, hi = mh_risk_difference(slots(0.8, 0.5))
    assert rd == pytest.approx(0.3)
    assert lo < 0.3 < hi
    rd0, lo0, hi0 = mh_risk_difference(slots(0.5, 0.5))
    assert rd0 == pytest.approx(0) and lo0 < 0 < hi0


def test_cluster_bootstrap_is_reproducible_and_keeps_arm_sizes():
    t = slots(0.8, 0.5)
    n_treated = lambda d: d["treat"].sum()
    a = cluster_bootstrap(t, n_treated, 50, seed=7)
    assert (a == 10).all()  # resampling is within arm, so arm sizes never change
    f = lambda d: slot_uplift(d)["gross"]
    assert np.array_equal(cluster_bootstrap(t, f, 30, seed=3), cluster_bootstrap(t, f, 30, seed=3))


# ---------------------------------------------------------------- Bayesian likelihood helper
def test_sufficient_statistic_likelihood_matches_full_data():
    from solver.bayes import _normal_ss_logp

    x = np.random.default_rng(2).normal(3, 2, 25)
    st = group_stats(x, np.ones_like(x, dtype=int))

    def ss(m, s):
        return float(_normal_ss_logp(st["nT"], st["meanT"], st["ssT"], m, s).eval())

    def full(m, s):
        return stats.norm(m, s).logpdf(x).sum()

    # equal up to a constant that does not depend on the parameters
    assert ss(1.0, 1.5) - ss(4.0, 2.5) == pytest.approx(full(1.0, 1.5) - full(4.0, 2.5))
