"""Monte-Carlo engine: simulates many prop-firm challenge attempts at once.

Model in one paragraph
----------------------
Every attempt is a sequence of independent trades. A winning trade adds
``reward_risk x risk`` to the balance, a losing trade subtracts ``risk``, where
``risk`` is a fixed amount (a percentage of the INITIAL account size). After
each trade we check, in this order: maximum loss, daily loss limit, profit
target. The first rule that is hit ends the attempt, which then never moves
again. If nothing is hit before the time limit, the attempt is a TIMEOUT.

All attempts are simulated together with NumPy (one array row per attempt).
The Python loop only goes over *days*, never over attempts.

Money is handled in integer cents, so a threshold such as "balance >= target"
is exact and never depends on floating-point rounding noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Optional

import numpy as np

# Technical cap used when the user selects "no time limit" (in trading days).
UNLIMITED_DAYS_CAP = 10_000
# Sanity limits that keep memory and run time reasonable.
MAX_SIMULATIONS = 1_000_000
MAX_TRADES_PER_DAY = 1_000


class Outcome(IntEnum):
    """The four possible final states of one attempt."""

    PASSED = 0
    FAILED_MAX_LOSS = 1
    FAILED_DAILY_LOSS = 2
    TIMEOUT = 3


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
    )


def _to_cents(amount: float) -> int:
    """Convert a currency amount to integer cents (rounded once, here)."""
    return int(round(amount * 100))


@dataclass(frozen=True)
class ChallengeParams:
    """All inputs of one simulation. Percentages are fractions (0.10 = 10 %).

    The challenge fee is deliberately NOT here: it does not influence the
    simulation, only the cost metrics, so changing it never needs a new run.
    """

    account_size: float = 100_000.0
    profit_target_pct: float = 0.10  # of the initial account size
    max_loss_pct: float = 0.10  # of the initial account size
    trailing: bool = False  # False: static max loss, True: trailing max loss
    daily_loss_pct: Optional[float] = 0.05  # None disables the daily limit
    risk_pct: float = 0.01  # fixed risk per trade, % of the INITIAL account
    win_rate: float = 0.45
    reward_risk: float = 1.5  # R: a win pays R x the amount risked
    trades_per_day: int = 3
    max_days: Optional[int] = 30  # None means "no time limit"
    n_simulations: int = 10_000
    seed: int = 42

    def __post_init__(self) -> None:
        self._validate()

    # ---- amounts in integer cents ---------------------------------------- #

    @property
    def risk_cents(self) -> int:
        return _to_cents(self.account_size * self.risk_pct)

    @property
    def win_cents(self) -> int:
        return int(round(self.risk_cents * self.reward_risk))

    @property
    def target_cents(self) -> int:
        return _to_cents(self.account_size * self.profit_target_pct)

    @property
    def max_loss_cents(self) -> int:
        return _to_cents(self.account_size * self.max_loss_pct)

    @property
    def daily_loss_cents(self) -> Optional[int]:
        if self.daily_loss_pct is None:
            return None
        return _to_cents(self.account_size * self.daily_loss_pct)

    # ---- validation ------------------------------------------------------- #

    def _validate(self) -> None:
        def fail(name: str, rule: str) -> None:
            raise ValueError(f"{name} {rule} (got {getattr(self, name)!r}).")

        def check_number(name: str, low: float, high: float, low_open: bool) -> None:
            value = getattr(self, name)
            if not _is_number(value):
                fail(name, "must be a finite number")
            too_low = value <= low if low_open else value < low
            if too_low or value > high:
                bracket = "(" if low_open else "["
                fail(name, f"must be in {bracket}{low}, {high}]")

        check_number("account_size", 0, float("inf"), low_open=True)
        check_number("profit_target_pct", 0, 10, low_open=True)
        check_number("max_loss_pct", 0, 1, low_open=True)
        check_number("risk_pct", 0, 1, low_open=True)
        check_number("win_rate", 0, 1, low_open=False)
        check_number("reward_risk", 0, float("inf"), low_open=True)
        if self.daily_loss_pct is not None:
            check_number("daily_loss_pct", 0, 1, low_open=True)

        if not isinstance(self.trailing, (bool, np.bool_)):
            fail("trailing", "must be True or False")
        if not _is_int(self.trades_per_day) or not (
            1 <= self.trades_per_day <= MAX_TRADES_PER_DAY
        ):
            fail("trades_per_day", f"must be an integer between 1 and {MAX_TRADES_PER_DAY}")
        if self.max_days is not None and (
            not _is_int(self.max_days) or not (1 <= self.max_days <= UNLIMITED_DAYS_CAP)
        ):
            fail("max_days", f"must be None (no limit) or an integer between 1 and {UNLIMITED_DAYS_CAP}")
        if not _is_int(self.n_simulations) or not (1 <= self.n_simulations <= MAX_SIMULATIONS):
            fail("n_simulations", f"must be an integer between 1 and {MAX_SIMULATIONS}")
        if not _is_int(self.seed) or self.seed < 0:
            fail("seed", "must be a non-negative integer")

        # Every money amount must be at least one cent once rounded.
        amounts = {
            "risk per trade": self.risk_cents,
            "reward per winning trade": self.win_cents,
            "profit target": self.target_cents,
            "maximum loss": self.max_loss_cents,
        }
        if self.daily_loss_cents is not None:
            amounts["daily loss limit"] = self.daily_loss_cents
        for label, cents in amounts.items():
            if cents < 1:
                raise ValueError(
                    f"The {label} is below one cent after rounding: "
                    "increase account_size or the related percentage."
                )


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class SimulationResult:
    """Raw per-attempt results. Aggregation lives in metrics.py."""

    params: ChallengeParams
    outcomes: np.ndarray  # int8, one Outcome code per attempt
    days: np.ndarray  # trading day on which the attempt ended
    trades: np.ndarray  # number of trades taken until it ended
    final_balance: np.ndarray  # balance when the attempt ended
    paths: Optional[np.ndarray] = None  # (n_recorded, 1 + steps) balances, or None


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


def simulate(params: ChallengeParams, record_paths: int = 0) -> SimulationResult:
    """Run the Monte-Carlo simulation.

    ``record_paths`` > 0 also stores the balance after every trade for the
    first ``record_paths`` attempts (used for the "sample paths" chart).
    """
    rng = np.random.default_rng(params.seed)
    n, per_day, win_rate = params.n_simulations, params.trades_per_day, params.win_rate

    def draw_wins(day: int) -> np.ndarray:
        # A uniform number is drawn for EVERY attempt each day, even finished
        # ones. Trade j of attempt i is therefore the same random number
        # whatever the rules are (common random numbers): changing a rule
        # changes outcomes only because of the rule, not because of luck.
        return rng.random((n, per_day)) < win_rate

    return _run(params, draw_wins, record_paths)


def _run(
    params: ChallengeParams,
    draw_wins: Callable[[int], np.ndarray],
    record_paths: int = 0,
) -> SimulationResult:
    """Core loop. ``draw_wins(day)`` returns a (n, trades_per_day) bool array.

    Kept separate from ``simulate`` so tests can feed scripted trade sequences.
    """
    n, per_day = params.n_simulations, params.trades_per_day
    risk, win = params.risk_cents, params.win_cents
    target, max_loss, daily = params.target_cents, params.max_loss_cents, params.daily_loss_cents
    horizon = params.max_days if params.max_days is not None else UNLIMITED_DAYS_CAP
    n_rec = min(record_paths, n)

    # Results, pre-filled with the "never ended" defaults (= TIMEOUT).
    outcomes = np.full(n, Outcome.TIMEOUT, dtype=np.int8)
    days = np.full(n, horizon, dtype=np.int32)
    trades = np.full(n, horizon * per_day, dtype=np.int64)
    final_pnl = np.zeros(n, dtype=np.int64)  # profit/loss in cents vs initial balance

    # State of the attempts still running. Profit/loss starts at 0, so the
    # highest level reached so far (used by the trailing rule) starts at 0 too.
    pnl = np.zeros(n, dtype=np.int64)
    peak = np.zeros(n, dtype=np.int64)
    active = np.arange(n)  # indices of attempts that have not ended yet

    chunks: list[np.ndarray] = []  # recorded balances, one (n_rec, per_day) block per day
    trade_slots = np.arange(per_day)
    day = 0

    while day < horizon and active.size > 0:
        day += 1
        wins = draw_wins(day)[active]  # (m, per_day) True = winning trade
        steps = np.where(wins, win, -risk)  # cents gained or lost by each trade
        day_start = pnl[active][:, None]  # balance at the start of the day
        path = day_start + np.cumsum(steps, axis=1)  # balance after each trade

        # Rule 1: maximum loss. Hitting the threshold exactly counts as a breach.
        if params.trailing:
            running_peak = np.maximum(peak[active][:, None], np.maximum.accumulate(path, axis=1))
            hit_max = path <= running_peak - max_loss
        else:
            hit_max = path <= -max_loss
        # Rule 2: daily loss, measured from the balance at the start of the day.
        if daily is not None:
            hit_daily = (path - day_start) <= -daily
        else:
            hit_daily = np.zeros_like(hit_max)
        # Rule 3: profit target. Hitting it exactly counts as a pass.
        hit_target = path >= target

        # The attempt ends at the FIRST trade where any rule is hit.
        ended_any = hit_max | hit_daily | hit_target
        ends_today = ended_any.any(axis=1)
        first_hit = ended_any.argmax(axis=1)  # index of first True (0 if none)

        rows = np.nonzero(ends_today)[0]
        k = first_hit[rows]
        who = active[rows]
        # Priority when several rules are hit by the same trade: max loss, then
        # daily loss, then target (a single trade cannot hit target and a loss rule).
        outcomes[who] = np.where(
            hit_max[rows, k],
            Outcome.FAILED_MAX_LOSS,
            np.where(hit_daily[rows, k], Outcome.FAILED_DAILY_LOSS, Outcome.PASSED),
        )
        days[who] = day
        trades[who] = (day - 1) * per_day + k + 1
        final_pnl[who] = path[rows, k]

        if n_rec:
            # Attempts that already ended keep their final balance; running ones
            # follow today's path; ones ending today stay flat after their last trade.
            block = np.repeat(final_pnl[:n_rec, None], per_day, axis=1)
            rec = np.nonzero(active < n_rec)[0]
            last_slot = np.where(ends_today, first_hit, per_day - 1)[rec]
            sub = path[rec]
            end_value = sub[np.arange(rec.size), last_slot]
            sub = np.where(trade_slots[None, :] > last_slot[:, None], end_value[:, None], sub)
            block[active[rec]] = sub
            chunks.append(block)

        # Survivors carry their balance (and highest level) to the next day.
        keep = ~ends_today
        survivors = active[keep]
        pnl[survivors] = path[keep, -1]
        if params.trailing:
            peak[survivors] = running_peak[keep, -1]
        active = survivors

    # Attempts still running after the last day are TIMEOUTs (defaults already set).
    final_pnl[active] = pnl[active]

    paths = None
    if n_rec:
        pieces = [np.zeros((n_rec, 1), dtype=np.int64), *chunks]
        if params.max_days is not None and day < horizon:
            # Everyone ended early: stay flat until the end of the time limit.
            pieces.append(np.repeat(final_pnl[:n_rec, None], (horizon - day) * per_day, axis=1))
        paths = params.account_size + np.concatenate(pieces, axis=1) / 100.0

    return SimulationResult(
        params=params,
        outcomes=outcomes,
        days=days,
        trades=trades,
        final_balance=params.account_size + final_pnl / 100.0,
        paths=paths,
    )
