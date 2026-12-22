"""Metrics computed from simulation results: probabilities, costs, confidence interval.

Nothing here draws random numbers except `risk_sweep`, which re-runs the
simulator for several risk levels. Everything else is plain arithmetic on the
arrays returned by `simulator.simulate`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.simulator import ChallengeParams, Outcome, SimulationResult, simulate

# 97.5th percentile of the standard normal distribution (two-sided 95 % interval).
Z_95 = 1.959963984540054

# Risk levels (fraction of the initial account per trade) tried by `risk_sweep`.
DEFAULT_RISK_GRID = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05)

COST_ASSUMPTIONS = (
    "Assumes independent attempts, a constant pass probability, "
    "and fees that are never refunded."
)
COST_NOT_ESTIMABLE = (
    "No simulated attempt passed, so the average cost cannot be estimated from this simulation."
)

OUTCOME_NAMES = [outcome.name for outcome in Outcome]


# --------------------------------------------------------------------------- #
# Small formulas
# --------------------------------------------------------------------------- #


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion (95 % by default).

    Unlike the textbook "p +/- z*sqrt(p(1-p)/n)", it stays inside [0, 1] and
    behaves well when the proportion is close to 0 or 1.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1 (got {n}).")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n={n} (got {successes}).")
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    # With 0 (or n) successes the exact bound is 0 (or 1): centre == half there,
    # and floating-point noise would otherwise leave something like 3e-18.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def expectancy_per_trade(win_rate: float, reward_risk: float) -> float:
    """Average result of one trade, in units of risk: win_rate * R - (1 - win_rate)."""
    return win_rate * reward_risk - (1 - win_rate)


def breakeven_win_rate(reward_risk: float) -> float:
    """Win rate at which the expectancy is exactly zero: 1 / (1 + R)."""
    return 1 / (1 + reward_risk)


# --------------------------------------------------------------------------- #
# Summary of one simulation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChallengeMetrics:
    n_simulations: int
    outcome_counts: dict[str, int]  # outcome name -> number of attempts
    outcome_shares: dict[str, float]  # outcome name -> share of attempts (sums to 1)
    pass_probability: float
    ci_low: float  # Wilson 95 % interval of the pass probability
    ci_high: float
    median_days_to_pass: Optional[float]  # None if no attempt passed
    unfinished_share: Optional[float]  # only in "no time limit" mode, else None
    expectancy_r: float  # per trade, in units of risk
    breakeven_win_rate: float
    expected_attempts: Optional[float]  # 1 / p, None if p = 0
    expected_cost: Optional[float]  # fee / p, None if p = 0
    cost_note: str  # assumptions, or why the cost cannot be estimated


def summarize(result: SimulationResult, challenge_fee: float) -> ChallengeMetrics:
    """Turn raw simulation results into the numbers shown to the user."""
    if (
        isinstance(challenge_fee, bool)
        or not isinstance(challenge_fee, (int, float, np.integer, np.floating))
        or not math.isfinite(challenge_fee)
        or challenge_fee < 0
    ):
        raise ValueError(f"challenge_fee must be a finite number >= 0 (got {challenge_fee!r}).")

    params = result.params
    n = len(result.outcomes)
    counts = np.bincount(result.outcomes, minlength=len(Outcome))
    n_passed = int(counts[Outcome.PASSED])
    p = n_passed / n
    ci_low, ci_high = wilson_interval(n_passed, n)

    passed_days = result.days[result.outcomes == Outcome.PASSED]
    median_days = float(np.median(passed_days)) if n_passed else None

    # In "no time limit" mode a TIMEOUT means the technical cap was reached.
    unfinished = float(counts[Outcome.TIMEOUT] / n) if params.max_days is None else None

    if n_passed:
        attempts: Optional[float] = 1 / p
        cost: Optional[float] = challenge_fee / p
        note = COST_ASSUMPTIONS
    else:
        attempts, cost, note = None, None, COST_NOT_ESTIMABLE

    return ChallengeMetrics(
        n_simulations=n,
        outcome_counts={o.name: int(counts[o]) for o in Outcome},
        outcome_shares={o.name: float(counts[o] / n) for o in Outcome},
        pass_probability=p,
        ci_low=ci_low,
        ci_high=ci_high,
        median_days_to_pass=median_days,
        unfinished_share=unfinished,
        expectancy_r=expectancy_per_trade(params.win_rate, params.reward_risk),
        breakeven_win_rate=breakeven_win_rate(params.reward_risk),
        expected_attempts=attempts,
        expected_cost=cost,
        cost_note=note,
    )


# --------------------------------------------------------------------------- #
# "How much should you risk?"
# --------------------------------------------------------------------------- #


def risk_sweep(
    params: ChallengeParams, risk_values: Optional[Sequence[float]] = None
) -> pd.DataFrame:
    """Pass probability for several risk-per-trade levels, all other inputs unchanged.

    The user's own risk level is always included. Levels above the maximum
    loss are skipped from the default grid (one losing trade would end the
    attempt). The same seed is used for every level, so the curve is smooth:
    differences between rows come from the risk level, not from different luck.
    """
    grid = DEFAULT_RISK_GRID if risk_values is None else risk_values
    if risk_values is None:
        grid = [r for r in grid if r <= params.max_loss_pct]
    levels = sorted({round(float(r), 6) for r in grid} | {round(params.risk_pct, 6)})

    rows = []
    for risk in levels:
        result = simulate(replace(params, risk_pct=risk))
        counts = np.bincount(result.outcomes, minlength=len(Outcome))
        n = len(result.outcomes)
        low, high = wilson_interval(int(counts[Outcome.PASSED]), n)
        row = {"risk_pct": risk, "p": counts[Outcome.PASSED] / n, "ci_low": low, "ci_high": high}
        row.update({o.name: float(counts[o] / n) for o in Outcome})
        rows.append(row)
    return pd.DataFrame(rows)


def risk_levels_differ(sweep: pd.DataFrame) -> bool:
    """False when every tested risk level gives the same pass probability."""
    return not np.allclose(sweep["p"], sweep["p"].iloc[0], atol=1e-12)


def describe_risk_sweep(sweep: pd.DataFrame, current_risk_pct: float) -> str:
    """Plain-language comment written ONLY from the numbers in `sweep`.

    No conclusion is decided in advance: the best level, the comparison with the
    user's level and the failure modes at both ends all come from the data.
    """
    best = sweep.loc[sweep["p"].idxmax()]
    current = sweep.loc[(sweep["risk_pct"] - current_risk_pct).abs().idxmin()]
    lowest, highest = sweep.iloc[0], sweep.iloc[-1]

    if len(sweep) > 1 and not risk_levels_differ(sweep):
        # No level stands out: say so instead of naming an arbitrary "best" one.
        if sweep["p"].iloc[0] == 0:
            return f"None of the {len(sweep)} risk levels tested produced a single pass."
        return (
            f"All {len(sweep)} risk levels tested give the same simulated pass probability "
            f"({sweep['p'].iloc[0]:.1%}), so the risk per trade makes no difference here."
        )

    sentences = [
        f"Among the {len(sweep)} risk levels tested, the highest simulated pass probability "
        f"is {best['p']:.1%}, at {best['risk_pct']:.2%} risk per trade."
    ]

    if math.isclose(best["risk_pct"], current["risk_pct"]):
        sentences.append("This is your current setting.")
    elif current["ci_high"] >= best["ci_low"]:
        sentences.append(
            f"At your current {current['risk_pct']:.2%} it is {current['p']:.1%}: "
            "the difference is within simulation noise (the confidence intervals overlap)."
        )
    else:
        gap = (best["p"] - current["p"]) * 100
        sentences.append(
            f"At your current {current['risk_pct']:.2%} it is {current['p']:.1%}, "
            f"{gap:.1f} points lower."
        )

    if len(sweep) > 1 and (
        math.isclose(best["risk_pct"], lowest["risk_pct"])
        or math.isclose(best["risk_pct"], highest["risk_pct"])
    ):
        sentences.append(
            "The best level is at the edge of the tested range, "
            "so a better level may exist outside it."
        )

    if len(sweep) > 1:
        loss_fails = highest["FAILED_MAX_LOSS"] + highest["FAILED_DAILY_LOSS"]
        sentences.append(
            f"At the lowest risk tested ({lowest['risk_pct']:.2%}), "
            f"{lowest['TIMEOUT']:.1%} of attempts end without a result by the time limit; "
            f"at the highest ({highest['risk_pct']:.2%}), {loss_fails:.1%} fail on a loss limit."
        )
    return " ".join(sentences)


# --------------------------------------------------------------------------- #
# Daily loss limit: can it ever be hit?
# --------------------------------------------------------------------------- #


def worst_case_daily_loss(params: ChallengeParams) -> float:
    """Largest possible loss over one day: every trade of the day is a loser."""
    return params.trades_per_day * params.risk_cents / 100


def daily_limit_is_reachable(params: ChallengeParams) -> bool:
    """False when the daily loss limit is disabled or can never be hit with these inputs."""
    if params.daily_loss_cents is None:
        return False
    return params.trades_per_day * params.risk_cents >= params.daily_loss_cents
