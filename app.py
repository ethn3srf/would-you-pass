"""Streamlit interface for Would You Pass? (UI only: all calculations live in src/)."""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.metrics import (
    daily_limit_is_reachable,
    describe_risk_sweep,
    risk_levels_differ,
    risk_sweep,
    summarize,
    worst_case_daily_loss,
)
from src.simulator import ChallengeParams, Outcome, simulate

N_SAMPLE_PATHS = 100

# Colour-blind-safe palette (Okabe-Ito). Charts also carry text labels, so colour is never the only cue.
COLORS = {
    "PASSED": "#009E73",
    "FAILED_MAX_LOSS": "#D55E00",
    "FAILED_DAILY_LOSS": "#CC79A7",
    "TIMEOUT": "#7F7F7F",
}
ACCENT = "#0B5CAD"
LABELS = {
    "PASSED": "Passed",
    "FAILED_MAX_LOSS": "Failed: max loss",
    "FAILED_DAILY_LOSS": "Failed: daily loss limit",
    "TIMEOUT": "Time limit reached",
}
LABELS_NO_LIMIT = {**LABELS, "TIMEOUT": "Not finished (technical cap)"}

st.set_page_config(page_title="Would You Pass?", page_icon="📊", layout="wide")


def money(amount: float) -> str:
    """Format a currency amount: no decimals for large sums, two for small ones."""
    return f"{amount:,.0f}" if abs(amount) >= 100 else f"{amount:,.2f}"


# --------------------------------------------------------------------------- #
# Cached computations
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner="Running the simulation...")
def cached_simulation(params: ChallengeParams):
    return simulate(params, record_paths=N_SAMPLE_PATHS)


@st.cache_data(show_spinner="Testing other risk levels...")
def cached_risk_sweep(params: ChallengeParams):
    return risk_sweep(params)


# --------------------------------------------------------------------------- #
# Title
# --------------------------------------------------------------------------- #

st.title("Would You Pass?")
st.markdown(
    "Paying for a trading challenge without knowing your real odds is a gamble. "
    "This app estimates **your chance of passing**, and **what it would cost on average**, "
    "by simulating thousands of trading paths."
)
st.caption("Educational tool only. Not financial advice.")

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("Challenge rules")
    account_size = st.number_input(
        "Account size", min_value=1_000.0, value=100_000.0, step=1_000.0, format="%.0f",
        help="Starting balance of the challenge account.",
    )
    target_pct = st.number_input(
        "Profit target (% of initial account)", min_value=0.1, max_value=100.0, value=10.0, step=0.5,
        help="You pass as soon as your balance gains this much. Touching it exactly counts.",
    )
    max_loss_pct = st.number_input(
        "Maximum loss (% of initial account)", min_value=0.1, max_value=100.0, value=10.0, step=0.5,
        help="You fail as soon as your balance falls this far below the reference level.",
    )
    max_loss_type = st.radio(
        "Maximum loss type", ["Static", "Trailing"], horizontal=True,
        help="Static: the limit stays at initial balance minus the maximum loss. "
        "Trailing: the limit follows your highest balance reached, so it rises when you win.",
    )
    daily_on = st.checkbox(
        "Daily loss limit", value=True,
        help="Fail if the balance falls this far below the balance at the start of the day.",
    )
    daily_pct = st.number_input(
        "Daily loss limit (% of initial account)", min_value=0.1, max_value=100.0, value=5.0, step=0.5,
        disabled=not daily_on, help="Measured from the balance at the start of each trading day.",
    )
    no_time_limit = st.checkbox(
        "No time limit", value=False,
        help="Attempts can last as long as needed (up to a high technical cap; unfinished ones are reported).",
    )
    max_days = st.number_input(
        "Time limit (trading days)", min_value=1, max_value=10_000, value=30, step=1,
        disabled=no_time_limit, help="If you have neither passed nor failed by then, the attempt times out.",
    )
    fee = st.number_input(
        "Challenge fee", min_value=0.0, value=500.0, step=10.0, format="%.0f",
        help="Price of one attempt. Used only for the cost estimate.",
    )

    st.header("Your trading")
    win_rate_pct = st.slider(
        "Win rate (%)", min_value=0.0, max_value=100.0, value=45.0, step=0.5,
        help="Share of your trades that win. Assumed constant and independent from trade to trade.",
    )
    reward_risk = st.number_input(
        "Reward / risk ratio (R)", min_value=0.1, value=1.5, step=0.1, format="%.2f",
        help="A winning trade gains R times what a losing trade loses. R = 1.5 means +1.5 for a win, -1 for a loss.",
    )
    risk_pct = st.number_input(
        "Risk per trade (% of initial account)", min_value=0.05, max_value=100.0, value=1.0, step=0.25,
        help="Fixed amount lost on each losing trade, based on the INITIAL account size.",
    )
    trades_per_day = st.number_input(
        "Trades per day", min_value=1, max_value=50, value=3, step=1,
        help="Number of trades you take each trading day.",
    )

    with st.expander("Advanced simulation settings"):
        n_simulations = st.select_slider(
            "Number of simulated attempts", options=[1_000, 5_000, 10_000, 20_000, 50_000, 100_000],
            value=10_000, help="More attempts means a more precise estimate, but a slower app.",
        )
        seed = st.number_input(
            "Random seed", min_value=0, value=42, step=1,
            help="Same seed and same inputs always give the same results.",
        )

try:
    params = ChallengeParams(
        account_size=float(account_size),
        profit_target_pct=target_pct / 100,
        max_loss_pct=max_loss_pct / 100,
        trailing=(max_loss_type == "Trailing"),
        daily_loss_pct=daily_pct / 100 if daily_on else None,
        risk_pct=risk_pct / 100,
        win_rate=win_rate_pct / 100,
        reward_risk=float(reward_risk),
        trades_per_day=int(trades_per_day),
        max_days=None if no_time_limit else int(max_days),
        n_simulations=int(n_simulations),
        seed=int(seed),
    )
except ValueError as error:
    st.error(f"Invalid inputs: {error}")
    st.stop()

result = cached_simulation(params)
metrics = summarize(result, float(fee))
labels = LABELS_NO_LIMIT if no_time_limit else LABELS

# --------------------------------------------------------------------------- #
# Main result
# --------------------------------------------------------------------------- #

st.markdown(
    f'<p style="font-size:3.4rem; font-weight:700; line-height:1.15; color:#1B1F24; margin:0.3rem 0 0;">'
    f'You would pass <span style="color:{ACCENT};">{metrics.pass_probability:.1%}</span> of the time</p>'
    f'<p style="font-size:1.05rem; color:#3A4350; margin:0.4rem 0 1rem;">'
    f"95% confidence interval: {metrics.ci_low:.1%} to {metrics.ci_high:.1%} "
    f"&middot; based on {metrics.n_simulations:,} simulated attempts. "
    "The interval only reflects simulation noise, not uncertainty about your real win rate.</p>",
    unsafe_allow_html=True,
)

if metrics.unfinished_share:
    st.warning(
        f"{metrics.unfinished_share:.1%} of attempts had not finished at the technical cap of "
        f"{int(result.days.max()):,} trading days. They are counted as not passed, "
        "so the pass probability may be slightly underestimated."
    )
if params.daily_loss_cents is not None and not daily_limit_is_reachable(params):
    st.info(
        f"With these inputs the daily loss limit can never be hit: your worst possible day is "
        f"{money(worst_case_daily_loss(params))} ({params.trades_per_day} losing trades), "
        f"below the limit of {money(params.daily_loss_cents / 100)}."
    )

# --------------------------------------------------------------------------- #
# Indicators
# --------------------------------------------------------------------------- #

col1, col2, col3, col4 = st.columns(4)
with col1:
    if metrics.expected_cost is None:
        st.metric("Average cost until first pass", "Not estimable")
    else:
        st.metric("Average cost until first pass", f"{metrics.expected_cost:,.0f}")
with col2:
    if metrics.expected_attempts is None:
        st.metric("Average number of attempts", "Not estimable")
    else:
        st.metric("Average number of attempts", f"{metrics.expected_attempts:.2f}")
with col3:
    st.metric(
        "Expectancy per trade", f"{metrics.expectancy_r:+.3f} R",
        help="Average result of one trade in units of risk: win rate x R - (1 - win rate). "
        f"Break-even win rate for this R: {metrics.breakeven_win_rate:.1%}.",
    )
with col4:
    if metrics.median_days_to_pass is None:
        st.metric("Median days to pass", "n/a")
    else:
        st.metric("Median days to pass", f"{metrics.median_days_to_pass:g}")
st.caption(
    f"{metrics.cost_note} Break-even win rate for R = {params.reward_risk:g}: "
    f"{metrics.breakeven_win_rate:.1%} (your win rate: {params.win_rate:.1%})."
)

# --------------------------------------------------------------------------- #
# Chart: sample paths
# --------------------------------------------------------------------------- #

st.subheader("A sample of simulated attempts")
paths = result.paths
n_points = paths.shape[1]
stride = max(1, math.ceil(n_points / 600))  # keeps very long paths light to draw
index = np.arange(0, n_points, stride)
if index[-1] != n_points - 1:
    index = np.append(index, n_points - 1)
days_axis = index / params.trades_per_day

fig_paths = go.Figure()
shown = set()
for i in range(paths.shape[0]):
    name = Outcome(int(result.outcomes[i])).name
    fig_paths.add_trace(
        go.Scatter(
            x=days_axis, y=paths[i, index], mode="lines",
            line=dict(color=COLORS[name], width=1), opacity=0.4,
            name=labels[name], legendgroup=name, showlegend=name not in shown, hoverinfo="skip",
        )
    )
    shown.add(name)
target_balance = params.account_size + params.target_cents / 100
loss_balance = params.account_size - params.max_loss_cents / 100
fig_paths.add_hline(
    y=target_balance, line_dash="dash", line_color=COLORS["PASSED"], line_width=2,
    annotation_text="Profit target", annotation_position="top left",
    annotation_font_color=COLORS["PASSED"],
)
loss_text = "Max loss (starting level, rises with your highest balance)" if params.trailing else "Max loss"
fig_paths.add_hline(
    y=loss_balance, line_dash="dash", line_color=COLORS["FAILED_MAX_LOSS"], line_width=2,
    annotation_text=loss_text, annotation_position="bottom left",
    annotation_font_color=COLORS["FAILED_MAX_LOSS"],
)
fig_paths.update_layout(
    template="plotly_white", height=430, margin=dict(l=10, r=10, t=30, b=10),
    xaxis_title="Trading day", yaxis_title="Account balance", font=dict(size=14),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(fig_paths, width="stretch")
st.caption(
    f"{paths.shape[0]} of the {metrics.n_simulations:,} simulated attempts. Each line stops moving "
    "once the attempt ends: it reaches the target, hits a loss limit, or runs out of time."
)

# --------------------------------------------------------------------------- #
# Chart: outcomes
# --------------------------------------------------------------------------- #

st.subheader("How attempts end")
names = list(COLORS)
shares = [metrics.outcome_shares[n] for n in names]
fig_outcomes = go.Figure(
    go.Bar(
        x=[s * 100 for s in shares], y=[labels[n] for n in names], orientation="h",
        marker_color=[COLORS[n] for n in names],
        text=[f"{s:.1%} ({metrics.outcome_counts[n]:,})" for s, n in zip(shares, names)],
        textposition="outside", cliponaxis=False, hoverinfo="skip",
    )
)
fig_outcomes.update_layout(
    template="plotly_white", height=300, margin=dict(l=10, r=40, t=10, b=10),
    xaxis=dict(title="% of attempts", range=[0, max(100, max(shares) * 100 + 25)]),
    yaxis=dict(autorange="reversed"), font=dict(size=14),
)
st.plotly_chart(fig_outcomes, width="stretch")

# --------------------------------------------------------------------------- #
# Chart: how much should you risk?
# --------------------------------------------------------------------------- #

st.subheader("How much should you risk?")
sweep = cached_risk_sweep(params)
x_risk = sweep["risk_pct"] * 100
fig_risk = go.Figure()
fig_risk.add_trace(
    go.Scatter(
        x=list(x_risk) + list(x_risk[::-1]),
        y=list(sweep["ci_high"] * 100) + list((sweep["ci_low"] * 100)[::-1]),
        fill="toself", fillcolor="rgba(11, 92, 173, 0.15)", line=dict(width=0),
        name="95% interval", hoverinfo="skip",
    )
)
fig_risk.add_trace(
    go.Scatter(
        x=x_risk, y=sweep["p"] * 100, mode="lines+markers", name="Pass probability",
        line=dict(color=ACCENT, width=3), marker=dict(size=8),
        hovertemplate="Risk %{x:.2f}%<br>Pass probability %{y:.1f}%<extra></extra>",
    )
)
current = sweep.loc[(sweep["risk_pct"] - params.risk_pct).abs().idxmin()]
fig_risk.add_trace(
    go.Scatter(
        x=[current["risk_pct"] * 100], y=[current["p"] * 100], mode="markers+text",
        name="Your setting", text=["Your setting"], textposition="bottom right",
        marker=dict(size=14, color="#FFFFFF", line=dict(color="#1B1F24", width=3)),
        hoverinfo="skip",
    )
)
if risk_levels_differ(sweep):  # no star when no level stands out
    best = sweep.loc[sweep["p"].idxmax()]
    fig_risk.add_trace(
        go.Scatter(
            x=[best["risk_pct"] * 100], y=[best["p"] * 100], mode="markers+text",
            name="Highest tested", text=["Highest tested"], textposition="top center",
            marker=dict(size=14, symbol="star", color=COLORS["PASSED"]), hoverinfo="skip",
        )
    )
fig_risk.update_layout(
    template="plotly_white", height=400, margin=dict(l=10, r=10, t=30, b=10),
    xaxis_title="Risk per trade (% of initial account)", yaxis_title="Pass probability (%)",
    yaxis=dict(range=[0, 105]), font=dict(size=14),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(fig_risk, width="stretch")
st.info(describe_risk_sweep(sweep, params.risk_pct))
st.caption(
    "Only the risk per trade changes in this chart; every other input stays as set in the sidebar. "
    "The comment above is generated from these simulated results."
)

# --------------------------------------------------------------------------- #
# How it works
# --------------------------------------------------------------------------- #

st.header("How it works")
st.markdown(
    """
**The method (Monte-Carlo simulation).** The app plays your trading plan thousands of times on a
virtual challenge account. Each trade wins with your win rate and then gains *R* times the amount
risked, or loses the amount risked. After every trade it checks, in this order: the maximum loss,
the daily loss limit, and the profit target. The first rule hit ends that attempt, and an ended
attempt never moves again. If nothing is hit before the time limit, the attempt times out.

**How the numbers are computed.**
- *Pass probability*: the share of simulated attempts that reach the profit target. The 95% interval
  is a Wilson interval. It tells you how precise the simulation is, not how sure you can be about
  your own win rate.
- *Average number of attempts*: 1 / pass probability. *Average cost*: challenge fee / pass probability.
  This assumes attempts are independent, the pass probability stays constant, and fees are never refunded.
- *Expectancy per trade*: win rate x R - (1 - win rate), in units of risk. The break-even win rate is 1 / (1 + R).
- The random seed is fixed, so the same inputs always give the same results.
- The *How much should you risk?* chart re-runs the simulation for other risk levels, with everything
  else unchanged. Its comment is written from those results.

**Limits, stated plainly.**
- Trades are independent and the win rate is constant. Real trading has streaks and changing conditions.
- No trading fees, spreads or slippage are included.
- Only closed trades count. Unrealised (floating) losses are ignored, although a real challenge may check them.
- The trailing maximum loss is simplified: it follows your highest balance with no cap or lock.
- A breached daily loss limit fails the attempt (it does not just pause the day).
- Money is simulated in whole cents, and the risk per trade is a fixed amount based on the initial account.
- Psychology, discipline and rule changes are not modelled.
- The estimate is only as good as the inputs: change the win rate a little and the result can change a lot.
"""
)

st.divider()
st.caption("Educational tool only. Not financial advice. Simulated results do not predict real trading outcomes.")
