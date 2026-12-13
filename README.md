# market-fatigue

Do ideas from material fatigue (a Wöhler curve for the time to a drawdown, Miner's rule, the tools of steel-bridge
assessment) and a "phase spread" built from the Corwin-Schultz estimator tell anything about stock drawdowns that
ordinary volatility measures do not?

**Answer: no, most of the claims do not hold up.** The published Wöhler slope of about 2 is close to an identity;
with volatility measured before the episode the curve is flatter than a diffusion's, and a block bootstrap of the
stocks' own returns reproduces it. The only forecasting gain comes from intraday-range volatility, known since 1980.
The one effect confirmed on fresh stocks, a quarterly cycle, is the earnings season.

## Key results

125 + 190 S&P 500 stocks (2005-2026) as development sets, 321 fresh S&P 500 and MidCap 400 stocks for a one-off
confirmation; walk-forward logit forecasts of a drawdown within 21-126 sessions, gains in log loss.

| Claim | Result |
|---|---|
| Wöhler slope, volatility measured inside the episode (published fit) | m̂ = 2.02, close to an identity |
| Wöhler slope, volatility measured before: development / holdout | **1.54 / 1.46** |
| The same procedure on a GBM / on a block bootstrap of own returns (development) | 2.01 / 1.53 |
| Ductile-brittle transition (excess over GBM rising with the drawdown size) | not confirmed: +0.31 at 10 % falls to +0.15 at 30 % |
| Phase spread "σ + EWMA(S_w)" against HAR-RV with range, 21 sessions | -0.78 % (worse) |
| Bridge-engineering tools against the best simple volatility | none helps |
| Net Sharpe of a risk filter, phase spread minus σ₆₀ | +0.003 [-0.022; +0.025], not significant |
| Quarterly cycle in the intraday range, fresh stocks: 2005-2026 / 1990-2004 | **+0.15 %** [+0.06; +0.24] / no replication |

The bridge tools tested are rainflow counting with the Eurocode damage-equivalent range, Miner damage since the last
failure, and analogues of beam deflection, cable tension, Euler buckling and natural frequency. Per-stock GARCH-t,
idiosyncratic volatility and beta do not beat range volatility either.

## How it was done

- **Forecasts:** walk-forward logits with features from the past only, refitted every 63 sessions; all models on the
  same rows; a block bootstrap by date (about 940 effective days, not 175 thousand rows).
- **Discipline:** registrations and protocols before evaluation, disjoint stock sets, a one-off confirmation on fresh
  stocks with SHA-256 sums of the code written down before the prices were downloaded.
- **Wöhler check:** volatility from the 250 sessions before each episode, a censored log-normal AFT, and the full
  time-to-drawdown distribution with the Broadie-Glasserman-Kou correction for daily monitoring.

## More

- [DETAILS.md](DETAILS.md): every result with its tables, rejected strands, method, limitations (survivorship bias
  included), all commands, the module map, tests and references
- `results_*/`: one folder per analysis with its report

## Quick start

```bash
pip install -e ".[test,data]"
python download_data.py                                                       # 125 development stocks
python download_data.py --set holdout --file market_data/sp_holdout.csv       # 190 new stocks
python -m market_fatigue wohler-check --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
pytest
```

## Data and licence

Prices come from Yahoo Finance and are not in the repository (Yahoo Finance licence). All sets come from today's
index compositions, so they carry survivorship bias; the `membership` command keeps each stock only while it was an
index member. Code: MIT.
