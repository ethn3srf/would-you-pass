# Would You Pass?

**What is my probability of passing a prop-firm trading challenge, and how much will it cost me on average?**

An educational web app that answers with a Monte-Carlo simulation of thousands of trading paths.
Built for the Global FinTech Innovation Challenge 2026.

**[Try the live app](https://would-you-pass.streamlit.app/)**

> Educational tool only. Not financial advice.

![Main screen: pass probability, key indicators and sample paths](docs/overview.png)

## The problem

In a trading challenge, you pay a fee and must reach a profit target without breaking loss limits.
It is easy to pay that fee without knowing your real chances: the result depends on how the target,
the loss limits, the time limit, your win rate and your risk per trade interact, and that is hard to
work out by intuition.

## The solution

Enter the rules of a challenge and describe your trading. The app shows:

- your **pass probability**, with a 95% confidence interval;
- the **average cost** and **average number of attempts** until the first pass;
- your **expectancy per trade** and break-even win rate;
- a sample of 100 simulated attempts, and how all attempts end;
- **how the pass probability changes with the risk per trade**, with a comment generated from the results.

![Share of attempts that pass, hit a loss limit or run out of time](docs/outcomes.png)

### What it can reveal

With the default inputs (10% target, 10% maximum loss, 5% daily loss limit, 30 days, 45% win rate,
R = 1.5, 3 trades per day), the simulated pass probability is 73.7% when risking 1.5% per trade, but
43.5% when risking 2%. The reason is the daily limit: three losing trades cost 4.5% of the account in
the first case and 6% in the second, which breaks the 5% limit. These are outputs of the model for
generic inputs, not statistics about real traders.

![Pass probability for several levels of risk per trade](docs/risk.png)

## Method

Each simulated attempt is a sequence of independent trades:

- a winning trade adds `R x risk`, a losing trade subtracts `risk`;
- `risk` is a fixed amount, a percentage of the **initial** account.

After **every trade**, the engine checks three rules in this order. The first one hit ends the attempt:

1. **Maximum loss**: static (fixed level) or trailing (follows the highest balance reached).
2. **Daily loss limit**: measured from the balance at the start of the day. Can be disabled.
3. **Profit target**.

An attempt therefore has exactly one outcome: `PASSED`, `FAILED_MAX_LOSS`, `FAILED_DAILY_LOSS` or
`TIMEOUT`. Without a time limit, a technical cap of 10,000 trading days applies, and the app reports
the share of unfinished attempts if there are any.

| Result | Formula |
|---|---|
| Pass probability `p` | passed attempts / all attempts, with a 95% Wilson interval |
| Average number of attempts | `1 / p` |
| Average cost until the first pass | `fee / p` |
| Expectancy per trade, in units of risk | `win_rate x R - (1 - win_rate)` |
| Break-even win rate | `1 / (1 + R)` |

The cost formulas assume independent attempts, a constant `p` and fees that are never refunded. If no
simulated attempt passes, the app says the cost cannot be estimated.

Implementation choices:

- **Vectorised with NumPy**: the Python loop goes over days, never over attempts.
- **Integer cents**: thresholds are exact and do not depend on floating-point rounding.
- **Fixed seed**: the same inputs always give the same results.
- **Same random numbers for every rule set**: when you change a rule, the result changes because of the
  rule, not because of different luck.

## Validation

With R = 1, a static maximum loss, no daily limit and no time limit, the model becomes the classic
**gambler's ruin** problem, which has an exact solution. The tests compare the engine with it, using
50,000 attempts per case:

| Win rate | Target | Max loss | Theory | Simulation | Allowed error |
|---|---|---|---|---|---|
| 50% | 10% | 10% | 50.00% | 50.57% | ±0.89 pts |
| 50% | 5% | 10% | 66.67% | 66.54% | ±0.84 pts |
| 55% | 10% | 10% | 88.15% | 88.13% | ±0.58 pts |

The allowed error is 4 standard errors of a Monte-Carlo proportion, `4 x sqrt(p(1 - p) / n)`. It comes
from the sample size and is not tuned to make the tests pass.

The suite has 83 tests. They also cover 0% and 100% win rates, reproducibility, the daily limit, the
trailing maximum loss, the case where nobody passes, the Wilson interval and input validation.

## Installation

Requires Python 3.12 or newer. Developed and tested with Python 3.13.

```bash
git clone https://github.com/ethn3srf/would-you-pass.git
cd would-you-pass
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

or on macOS / Linux:

```bash
source .venv/bin/activate
```

Then install the dependencies, run the tests and start the app:

```bash
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project structure

```
app.py                    Streamlit interface, no business calculations
src/simulator.py          Monte-Carlo engine
src/metrics.py            probabilities, costs, confidence interval, risk comparison
tests/                    engine and metrics tests
docs/                     screenshots
```

## Limits

- Trades are independent and the win rate is constant. Real trading has changing conditions.
- No trading fees, spreads or slippage.
- Only closed trades count: unrealised losses are ignored, although a real challenge may check them.
- Psychology and discipline are not modelled.
- The trailing maximum loss is simplified: it follows the highest balance with no cap or lock.
- The confidence interval only measures simulation noise. It does **not** measure how uncertain you are
  about your own win rate, and the result is only as good as the inputs.
- Default values are generic and do not describe any specific company.

## AI assistance

This project was built with Claude, Anthropic's AI assistant, through Claude Code.

- **The author** defined the problem, the simulation model and its rules, the required validation tests,
  the content of the interface and the limits to disclose. The author also chose between the design
  options raised during development, approved each step before it was committed, and ran the tests and
  the app on their own computer.
- **The AI assistant** wrote the code, the tests and this README from those specifications, pointed out
  ambiguities in the rules, and ran the checks described above.
