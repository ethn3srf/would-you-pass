"""Tests for the simulation engine.

The three "gambler's ruin" tests compare the simulation to exact theory.
Tolerance = 4 standard errors of a Monte-Carlo proportion, i.e.
4 * sqrt(p * (1 - p) / n). It is derived from the sample size, not tuned.
"""

import math

import numpy as np
import pytest

from src import simulator
from src.simulator import ChallengeParams, Outcome, _run, simulate

N_RUIN = 50_000  # large sample so the tolerance is tight (about +/- 0.9 points)


def counts(result):
    """Number of attempts per outcome, indexed by Outcome code."""
    return np.bincount(result.outcomes, minlength=4)


def ruin_params(win_rate, target_pct, max_loss_pct=0.10, seed=1):
    """Classic gambler's ruin: R = 1, +/-1 % per trade, no daily limit, no time limit."""
    return ChallengeParams(
        win_rate=win_rate,
        reward_risk=1.0,
        risk_pct=0.01,
        profit_target_pct=target_pct,
        max_loss_pct=max_loss_pct,
        trailing=False,
        daily_loss_pct=None,
        max_days=None,
        n_simulations=N_RUIN,
        seed=seed,
    )


def check_against_theory(win_rate, target_pct, theory, seed):
    result = simulate(ruin_params(win_rate, target_pct, seed=seed))
    c = counts(result)
    estimate = c[Outcome.PASSED] / N_RUIN
    tolerance = 4 * math.sqrt(theory * (1 - theory) / N_RUIN)
    assert abs(estimate - theory) <= tolerance, (
        f"simulated {estimate:.4f} vs theory {theory:.4f} (tolerance {tolerance:.4f})"
    )
    # With no time limit every attempt must end, in a pass or a max-loss failure.
    assert c[Outcome.TIMEOUT] == 0
    assert c[Outcome.FAILED_DAILY_LOSS] == 0


# ---------------------------- gambler's ruin ------------------------------- #


def test_ruin_fair_game_target_10_loss_10():
    # Fair game: P(reach +10 before -10) = 10 / 20.
    check_against_theory(0.50, 0.10, theory=0.5, seed=1)


def test_ruin_fair_game_target_5_loss_10():
    # Fair game: P(reach +5 before -10) = 10 / 15.
    check_against_theory(0.50, 0.05, theory=10 / 15, seed=2)


def test_ruin_favourable_game():
    # p = 0.55, q = 0.45: P = (1 - (q/p)^10) / (1 - (q/p)^20), about 88.1 %.
    p, q = 0.55, 0.45
    ratio = q / p
    theory = (1 - ratio**10) / (1 - ratio**20)
    assert theory == pytest.approx(0.881, abs=0.001)
    check_against_theory(0.55, 0.10, theory=theory, seed=3)


# ------------------------------ edge cases --------------------------------- #


def test_win_rate_zero_always_fails_on_max_loss():
    # 10 straight losses of 1 % = 10 % -> exactly the max loss (inclusive threshold).
    result = simulate(ChallengeParams(win_rate=0.0, n_simulations=500))
    assert (result.outcomes == Outcome.FAILED_MAX_LOSS).all()
    assert (result.trades == 10).all()
    assert (result.days == 4).all()  # 3 trades per day -> trade 10 is on day 4


def test_win_rate_one_always_passes():
    # Wins of 1.5 %: 7 wins = 10.5 % >= 10 % (6 wins = 9 % is not enough).
    result = simulate(ChallengeParams(win_rate=1.0, n_simulations=500))
    assert (result.outcomes == Outcome.PASSED).all()
    assert (result.trades == 7).all()
    assert (result.days == 3).all()


def test_timeout_when_nothing_is_hit():
    # One day of 3 trades cannot reach +10 % or -10 %.
    result = simulate(ChallengeParams(max_days=1, win_rate=0.5, n_simulations=1_000))
    assert (result.outcomes == Outcome.TIMEOUT).all()
    assert (result.days == 1).all()
    assert (result.trades == 3).all()


def test_outcomes_sum_to_total_and_codes_are_valid():
    result = simulate(ChallengeParams(n_simulations=10_000))
    assert set(np.unique(result.outcomes)) <= {int(o) for o in Outcome}
    assert counts(result).sum() == 10_000
    assert len(result.days) == len(result.trades) == len(result.final_balance) == 10_000


def test_same_seed_gives_identical_results():
    a = simulate(ChallengeParams(seed=7), record_paths=20)
    b = simulate(ChallengeParams(seed=7), record_paths=20)
    assert np.array_equal(a.outcomes, b.outcomes)
    assert np.array_equal(a.days, b.days)
    assert np.array_equal(a.final_balance, b.final_balance)
    assert np.array_equal(a.paths, b.paths)


def test_different_seed_gives_different_results():
    a = simulate(ChallengeParams(seed=7))
    b = simulate(ChallengeParams(seed=8))
    assert not np.array_equal(a.final_balance, b.final_balance)


def test_threshold_is_inclusive_despite_float_noise():
    # 1 000 x 1 % = 10 and R = 1.1 are not exact in binary floating point.
    # In integer cents, 10 wins of 11.00 hit the 110.00 target exactly: trade 10, not 11.
    params = ChallengeParams(
        account_size=1_000, risk_pct=0.01, reward_risk=1.1, profit_target_pct=0.11,
        win_rate=1.0, n_simulations=10,
    )
    result = simulate(params)
    assert (result.outcomes == Outcome.PASSED).all()
    assert (result.trades == 10).all()


# --------------------- daily limit and trailing max loss -------------------- #


def test_daily_loss_limit_triggers():
    # 10 trades/day, only losses: after 5 losses the day is down 5 % -> daily breach.
    # The max loss (10 %) is not reached yet.
    params = ChallengeParams(win_rate=0.0, trades_per_day=10, n_simulations=200)
    result = simulate(params)
    assert (result.outcomes == Outcome.FAILED_DAILY_LOSS).all()
    assert (result.trades == 5).all()
    assert (result.days == 1).all()


def test_daily_limit_cannot_trigger_with_default_trade_count():
    # Defaults: 3 trades x 1 % = 3 % per day at most, below the 5 % limit.
    result = simulate(ChallengeParams(win_rate=0.0, n_simulations=200))
    assert counts(result)[Outcome.FAILED_DAILY_LOSS] == 0
    assert (result.outcomes == Outcome.FAILED_MAX_LOSS).all()


def test_max_loss_has_priority_over_daily_loss():
    # Both limits are 5 %: the same trade breaches both, max loss is reported.
    params = ChallengeParams(
        win_rate=0.0, max_loss_pct=0.05, daily_loss_pct=0.05, trades_per_day=10, n_simulations=100
    )
    assert (simulate(params).outcomes == Outcome.FAILED_MAX_LOSS).all()


def scripted(sequence, per_day):
    """Feed one attempt a fixed win/loss sequence (True = win)."""
    flat = np.array(sequence, dtype=bool)

    def draw_wins(day):
        return flat[(day - 1) * per_day : day * per_day].reshape(1, per_day)

    return draw_wins


def test_daily_loss_is_measured_from_start_of_day_balance():
    # Day 1: 5 wins (+5 %). Day 2: 5 losses -> -5 % over the day (breach), even
    # though the account is back at 0 %, far from the 10 % max loss.
    params = ChallengeParams(
        reward_risk=1.0, profit_target_pct=0.50, trades_per_day=5, n_simulations=1
    )
    result = _run(params, scripted([True] * 5 + [False] * 5, per_day=5))
    assert result.outcomes[0] == Outcome.FAILED_DAILY_LOSS
    assert result.days[0] == 2 and result.trades[0] == 10
    assert result.final_balance[0] == pytest.approx(100_000.0)


# 5 wins (+5 %), then 10 losses (-10 %): the account ends at -5 % overall.
TRAILING_SCRIPT = [True] * 5 + [False] * 10


def trailing_scenario(trailing):
    params = ChallengeParams(
        reward_risk=1.0, profit_target_pct=0.50, daily_loss_pct=None, trailing=trailing,
        trades_per_day=3, max_days=5, n_simulations=1,
    )
    return _run(params, scripted(TRAILING_SCRIPT, per_day=3))


def test_trailing_max_loss_follows_the_highest_balance():
    # Peak +5 % -> floor at -5 %. The 10th loss brings the balance to -5 %: breach on trade 15.
    result = trailing_scenario(trailing=True)
    assert result.outcomes[0] == Outcome.FAILED_MAX_LOSS
    assert result.trades[0] == 15 and result.days[0] == 5


def test_static_max_loss_ignores_the_highest_balance():
    # Same trades with a static floor at -10 %: still alive at -5 % -> timeout.
    result = trailing_scenario(trailing=False)
    assert result.outcomes[0] == Outcome.TIMEOUT
    assert result.final_balance[0] == pytest.approx(95_000.0)


def test_trailing_never_passes_more_often_than_static():
    # Common random numbers: same luck, stricter rule -> pathwise comparison.
    static = simulate(ChallengeParams(trailing=False, seed=11))
    trail = simulate(ChallengeParams(trailing=True, seed=11))
    assert counts(trail)[Outcome.PASSED] <= counts(static)[Outcome.PASSED]
    assert counts(trail)[Outcome.FAILED_MAX_LOSS] >= counts(static)[Outcome.FAILED_MAX_LOSS]
    # Every attempt that passes under trailing also passes under static.
    assert np.all(static.outcomes[trail.outcomes == Outcome.PASSED] == Outcome.PASSED)


# ------------------------------ unlimited mode ------------------------------ #


def test_unlimited_mode_reports_unfinished_attempts_as_timeout(monkeypatch):
    monkeypatch.setattr(simulator, "UNLIMITED_DAYS_CAP", 2)
    params = ChallengeParams(max_days=None, win_rate=0.5, n_simulations=500)
    result = simulate(params)
    assert (result.outcomes == Outcome.TIMEOUT).all()  # 2 days cannot end an attempt
    assert (result.days == 2).all()


# ---------------------------------- paths ----------------------------------- #


def test_recorded_paths_are_consistent_with_results():
    params = ChallengeParams(n_simulations=2_000)
    result = simulate(params, record_paths=100)
    paths = result.paths
    assert paths.shape == (100, 1 + 30 * 3)
    assert (paths[:, 0] == params.account_size).all()
    # Last column is the final balance; an ended attempt stays flat afterwards.
    assert np.allclose(paths[:, -1], result.final_balance[:100])
    for i in range(100):
        end = int(result.trades[i])
        assert np.allclose(paths[i, end:], result.final_balance[i])
    # Steps between consecutive balances are exactly +1.5 % or -1 % of 100 000 until the end.
    step = np.diff(paths[0, : int(result.trades[0]) + 1])
    assert set(np.round(step, 2)) <= {1500.0, -1000.0}


def test_no_paths_by_default():
    assert simulate(ChallengeParams(n_simulations=10)).paths is None


# --------------------------------- validation ------------------------------- #


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"account_size": 0}, "account_size"),
        ({"profit_target_pct": -0.1}, "profit_target_pct"),
        ({"max_loss_pct": 0}, "max_loss_pct"),
        ({"max_loss_pct": 1.5}, "max_loss_pct"),
        ({"daily_loss_pct": 0}, "daily_loss_pct"),
        ({"risk_pct": 0}, "risk_pct"),
        ({"win_rate": 1.2}, "win_rate"),
        ({"win_rate": float("nan")}, "win_rate"),
        ({"reward_risk": 0}, "reward_risk"),
        ({"trades_per_day": 0}, "trades_per_day"),
        ({"trades_per_day": 2.5}, "trades_per_day"),
        ({"max_days": 0}, "max_days"),
        ({"n_simulations": 0}, "n_simulations"),
        ({"n_simulations": 10**9}, "n_simulations"),
        ({"seed": -1}, "seed"),
        ({"trailing": "yes"}, "trailing"),
        ({"account_size": 0.01}, "below one cent"),
    ],
)
def test_invalid_parameters_raise_clear_errors(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        ChallengeParams(**kwargs)


def test_none_disables_daily_limit_and_time_limit():
    params = ChallengeParams(daily_loss_pct=None, max_days=None)
    assert params.daily_loss_cents is None and params.max_days is None
