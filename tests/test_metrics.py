"""Tests for the metrics module."""

import math

import numpy as np
import pandas as pd
import pytest

from src import simulator
from src.metrics import (
    DEFAULT_RISK_GRID,
    Z_95,
    breakeven_win_rate,
    daily_limit_is_reachable,
    describe_risk_sweep,
    expectancy_per_trade,
    risk_levels_differ,
    risk_sweep,
    summarize,
    wilson_interval,
    worst_case_daily_loss,
)
from src.simulator import ChallengeParams, Outcome, SimulationResult, simulate


def manual_result(outcome_codes, days, params=None):
    """Build a SimulationResult by hand so expected metrics are known exactly."""
    n = len(outcome_codes)
    params = params or ChallengeParams(n_simulations=n)
    return SimulationResult(
        params=params,
        outcomes=np.array(outcome_codes, dtype=np.int8),
        days=np.array(days, dtype=np.int32),
        trades=np.array(days, dtype=np.int64) * 3,
        final_balance=np.full(n, params.account_size),
    )


# ------------------------------- Wilson interval ---------------------------- #


@pytest.mark.parametrize(
    "successes, n, low, high",
    [
        (5, 10, 0.2366, 0.7634),  # well-known reference values
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
    ],
)
def test_wilson_reference_values(successes, n, low, high):
    got_low, got_high = wilson_interval(successes, n)
    assert got_low == pytest.approx(low, abs=1e-4)
    assert got_high == pytest.approx(high, abs=1e-4)


@pytest.mark.parametrize("successes, n", [(3, 10), (81, 100), (6_970, 10_000), (1, 10_000)])
def test_wilson_bounds_satisfy_their_defining_equation(successes, n):
    # Wilson bounds are the values b where (phat - b)^2 = z^2 * b(1-b)/n.
    phat = successes / n
    for bound in wilson_interval(successes, n):
        assert (phat - bound) ** 2 == pytest.approx(Z_95**2 * bound * (1 - bound) / n, rel=1e-9)


def test_wilson_stays_inside_zero_one_and_contains_estimate():
    for successes in (0, 1, 50, 99, 100):
        low, high = wilson_interval(successes, 100)
        assert 0.0 <= low <= successes / 100 <= high <= 1.0


def test_wilson_gets_narrower_with_more_simulations():
    small = wilson_interval(50, 100)
    large = wilson_interval(5_000, 10_000)
    assert (large[1] - large[0]) < (small[1] - small[0])


@pytest.mark.parametrize("successes, n", [(0, 0), (11, 10), (-1, 10)])
def test_wilson_rejects_invalid_input(successes, n):
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


# --------------------------- expectancy and breakeven ----------------------- #


def test_expectancy_with_default_inputs():
    assert expectancy_per_trade(0.45, 1.5) == pytest.approx(0.125)


def test_breakeven_win_rate_and_zero_expectancy():
    assert breakeven_win_rate(1.5) == pytest.approx(0.4)
    assert breakeven_win_rate(1.0) == pytest.approx(0.5)
    for r in (0.5, 1.0, 1.5, 3.0):
        assert expectancy_per_trade(breakeven_win_rate(r), r) == pytest.approx(0.0, abs=1e-12)


# ------------------------------- summarize ---------------------------------- #


def test_cost_and_attempts_from_a_known_pass_probability():
    # 1 pass out of 4 -> p = 25 %: 4 attempts on average, 4 x 500 = 2 000 spent.
    result = manual_result([Outcome.PASSED, 1, 3, 1], days=[5, 9, 30, 12])
    m = summarize(result, challenge_fee=500)
    assert m.pass_probability == 0.25
    assert m.expected_attempts == pytest.approx(4.0)
    assert m.expected_cost == pytest.approx(2_000.0)
    assert "independent" in m.cost_note and "refunded" in m.cost_note


def test_no_pass_means_no_division_by_zero():
    m = summarize(simulate(ChallengeParams(win_rate=0.0, n_simulations=100)), 500)
    assert m.pass_probability == 0.0
    assert m.ci_low == 0.0 and m.ci_high > 0.0
    assert m.expected_attempts is None and m.expected_cost is None
    assert m.median_days_to_pass is None
    assert "cannot be estimated" in m.cost_note


def test_every_attempt_passes():
    m = summarize(simulate(ChallengeParams(win_rate=1.0, n_simulations=100)), 500)
    assert m.pass_probability == 1.0
    assert m.expected_attempts == pytest.approx(1.0)
    assert m.expected_cost == pytest.approx(500.0)
    assert m.median_days_to_pass == 3.0  # 7 trades at 3 per day


def test_median_days_uses_only_passed_attempts():
    # Passed on days 2, 4, 10 -> median 4. The failure (day 20) and the timeout (day 30)
    # must be ignored: a median over ALL five attempts would give 10 instead.
    result = manual_result(
        [Outcome.PASSED, Outcome.PASSED, Outcome.FAILED_MAX_LOSS, Outcome.PASSED, Outcome.TIMEOUT],
        days=[2, 10, 20, 4, 30],
    )
    assert summarize(result, 500).median_days_to_pass == 4.0
    # Even count: the median is the mean of the two middle values.
    result = manual_result([Outcome.PASSED, Outcome.PASSED], days=[2, 5])
    assert summarize(result, 500).median_days_to_pass == 3.5


def test_outcome_breakdown_matches_counts_and_sums_to_one():
    result = simulate(ChallengeParams(n_simulations=10_000))
    m = summarize(result, 500)
    assert set(m.outcome_counts) == {o.name for o in Outcome}
    assert sum(m.outcome_counts.values()) == 10_000
    assert sum(m.outcome_shares.values()) == pytest.approx(1.0)
    assert m.pass_probability == m.outcome_counts["PASSED"] / 10_000
    assert m.ci_low <= m.pass_probability <= m.ci_high


def test_unfinished_share_only_reported_without_time_limit(monkeypatch):
    limited = summarize(simulate(ChallengeParams(n_simulations=200)), 500)
    assert limited.unfinished_share is None
    monkeypatch.setattr(simulator, "UNLIMITED_DAYS_CAP", 2)
    unlimited = summarize(simulate(ChallengeParams(max_days=None, n_simulations=200)), 500)
    assert unlimited.unfinished_share == 1.0


def test_unfinished_share_is_zero_when_everything_ends():
    m = summarize(simulate(ChallengeParams(max_days=None, n_simulations=2_000)), 500)
    assert m.unfinished_share == 0.0


def test_expectancy_fields_come_from_the_parameters():
    m = summarize(simulate(ChallengeParams(win_rate=0.5, reward_risk=2.0, n_simulations=10)), 500)
    assert m.expectancy_r == pytest.approx(0.5)
    assert m.breakeven_win_rate == pytest.approx(1 / 3)


@pytest.mark.parametrize("fee", [-1, float("nan"), float("inf"), "500", True])
def test_invalid_fee_is_rejected(fee):
    with pytest.raises(ValueError, match="challenge_fee"):
        summarize(simulate(ChallengeParams(n_simulations=10)), fee)


# --------------------------------- risk sweep ------------------------------- #


def test_risk_sweep_structure_and_current_risk_included():
    params = ChallengeParams(n_simulations=2_000, risk_pct=0.0125)
    sweep = risk_sweep(params)
    assert 0.0125 in set(sweep["risk_pct"])
    assert sweep["risk_pct"].is_monotonic_increasing
    assert len(sweep) == len(DEFAULT_RISK_GRID) + 1
    outcome_columns = [o.name for o in Outcome]
    assert np.allclose(sweep[outcome_columns].sum(axis=1), 1.0)
    assert (sweep["ci_low"] <= sweep["p"]).all() and (sweep["p"] <= sweep["ci_high"]).all()


def test_risk_sweep_skips_default_levels_above_the_max_loss():
    sweep = risk_sweep(ChallengeParams(max_loss_pct=0.02, n_simulations=500))
    assert sweep["risk_pct"].max() == pytest.approx(0.02)


def test_risk_sweep_is_reproducible():
    params = ChallengeParams(n_simulations=1_000)
    pd.testing.assert_frame_equal(risk_sweep(params), risk_sweep(params))


def test_risk_sweep_row_matches_a_direct_simulation():
    params = ChallengeParams(n_simulations=3_000)
    sweep = risk_sweep(params)
    direct = summarize(simulate(params), 500).pass_probability
    row = sweep.loc[np.isclose(sweep["risk_pct"], params.risk_pct)].iloc[0]
    assert row["p"] == pytest.approx(direct)


def fake_sweep(p_values, risks=(0.005, 0.01, 0.02), half_width=0.01, timeout_low=0.4, loss_high=0.7):
    """A hand-made sweep table, to check that the comment follows the numbers."""
    rows = []
    for i, (risk, p) in enumerate(zip(risks, p_values)):
        rows.append(
            {
                "risk_pct": risk, "p": p, "ci_low": p - half_width, "ci_high": p + half_width,
                "PASSED": p,
                "FAILED_MAX_LOSS": loss_high if i == len(risks) - 1 else 0.1,
                "FAILED_DAILY_LOSS": 0.0,
                "TIMEOUT": timeout_low if i == 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_comment_is_built_from_the_numbers_best_in_the_middle():
    text = describe_risk_sweep(fake_sweep([0.50, 0.80, 0.30]), current_risk_pct=0.02)
    assert "80.0%" in text and "1.00%" in text  # the best level, read from the table
    assert "30.0%" in text and "50.0 points lower" in text  # the user's level, non-overlapping CIs
    assert "edge of the tested range" not in text
    assert "40.0% of attempts end without a result" in text  # lowest risk: timeouts
    assert "70.0% fail on a loss limit" in text  # highest risk: loss-limit failures


def test_comment_changes_when_the_data_change():
    low_best = describe_risk_sweep(fake_sweep([0.90, 0.60, 0.30]), current_risk_pct=0.01)
    high_best = describe_risk_sweep(fake_sweep([0.30, 0.60, 0.90]), current_risk_pct=0.01)
    assert "90.0%, at 0.50%" in low_best and "90.0%, at 2.00%" in high_best
    assert "edge of the tested range" in low_best and "edge of the tested range" in high_best


def test_comment_says_noise_when_intervals_overlap():
    text = describe_risk_sweep(fake_sweep([0.60, 0.61, 0.40], half_width=0.05), current_risk_pct=0.005)
    assert "within simulation noise" in text


def test_comment_recognises_the_current_setting_as_best():
    text = describe_risk_sweep(fake_sweep([0.50, 0.80, 0.30]), current_risk_pct=0.01)
    assert "This is your current setting." in text


def test_comment_on_a_real_sweep_quotes_its_best_value():
    params = ChallengeParams(n_simulations=2_000)
    sweep = risk_sweep(params)
    best = sweep.loc[sweep["p"].idxmax()]
    text = describe_risk_sweep(sweep, params.risk_pct)
    assert f"{best['p']:.1%}" in text and f"{best['risk_pct']:.2%}" in text
    assert not math.isnan(best["p"])


# --------------------------- daily limit reachability ----------------------- #


def test_daily_limit_unreachable_with_default_inputs():
    params = ChallengeParams()  # 3 trades x 1 % = 3 % per day at most, limit 5 %
    assert worst_case_daily_loss(params) == pytest.approx(3_000.0)
    assert not daily_limit_is_reachable(params)


def test_daily_limit_reachable_when_enough_trades_or_risk():
    assert daily_limit_is_reachable(ChallengeParams(trades_per_day=10))
    assert daily_limit_is_reachable(ChallengeParams(risk_pct=0.02))


def test_daily_limit_exactly_reachable_at_the_threshold():
    # 5 trades x 1 % = 5 % = the limit: touching it counts as a breach.
    assert daily_limit_is_reachable(ChallengeParams(trades_per_day=5))


def test_daily_limit_reachability_agrees_with_the_simulation():
    for kwargs in ({}, {"trades_per_day": 4}, {"trades_per_day": 5}, {"risk_pct": 0.02}):
        params = ChallengeParams(win_rate=0.0, n_simulations=50, **kwargs)
        hit = (simulate(params).outcomes == Outcome.FAILED_DAILY_LOSS).any()
        assert hit == daily_limit_is_reachable(params)


def test_daily_limit_disabled_is_never_reachable():
    assert not daily_limit_is_reachable(ChallengeParams(daily_loss_pct=None, trades_per_day=50))


def test_comment_when_no_risk_level_passes():
    sweep = fake_sweep([0.0, 0.0, 0.0], half_width=0.0)
    assert describe_risk_sweep(sweep, 0.01) == "None of the 3 risk levels tested produced a single pass."


def test_comment_when_every_level_gives_the_same_result():
    text = describe_risk_sweep(fake_sweep([1.0, 1.0, 1.0], half_width=0.0), 0.01)
    assert "same simulated pass probability (100.0%)" in text
    assert "highest simulated" not in text


def test_comment_on_real_sweeps_with_win_rate_zero_and_one():
    for win_rate in (0.0, 1.0):
        params = ChallengeParams(win_rate=win_rate, n_simulations=200)
        text = describe_risk_sweep(risk_sweep(params), params.risk_pct)
        assert "highest simulated" not in text


def test_risk_levels_differ_only_when_some_level_stands_out():
    assert risk_levels_differ(fake_sweep([0.5, 0.8, 0.3]))
    assert not risk_levels_differ(fake_sweep([0.0, 0.0, 0.0]))
    assert not risk_levels_differ(fake_sweep([1.0, 1.0, 1.0]))
