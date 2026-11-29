# market_fatigue — material fatigue of the stock market

A test of hypotheses that carry concepts from the strength of materials over to the stock market: a price drawdown
is “failure”, volatility is the “stress amplitude”, and the time to a drawdown should follow a Wöhler (S–N) curve
(Basquin's law, Miner's rule). On top of that comes a “phase spread” built from the Corwin–Schultz bid–ask spread
estimator. Data: 125 + 190 S&P 500 stocks (2005–2026) as development sets and 321 fresh S&P 500 and MidCap 400
stocks for a one-off confirmation.

**Result: most of the claims do not hold up.** The Wöhler curve is steeper than for a diffusion, but well-known
stylized facts explain it. The only forecasting gain comes from intraday-range (H/L) volatility, known since 1980.
The phase spread — also when rebuilt with a measured phase — does not beat HAR-RV with ranges. The only new effect
confirmed on fresh stocks is a quarterly cycle in the intraday range: +0.15% log loss at 21 sessions, which does not
replicate in 1990–2004.

![Market Wöhler curve: time to a drawdown ≥ 20% as a function of volatility, 2875 episodes](results_wohler/fig1_wohler.png)

## Results

### 1. Wöhler curve (`results_wohler/`)
- **Steepness:** m̂ = 2.02 [1.95; 2.11] versus 1.85 ± 0.05 for a GBM with the same volatilities. The mechanism is
  volatility clustering and fat tails: calm episodes live ~1.8× longer than a diffusion predicts, turbulent ones
  ~0.8× shorter. The fatigue metaphor adds nothing here.
- **The ductile–brittle transition is not confirmed:** the excess over GBM *decreases* with the threshold L
  (+0.31 at 10% → +0.15 at 30%), whereas the hypothesis was that it increases.

### 2. Drawdown forecasting (`results_search/`, `results_robustness/`)
Task: the probability of a drawdown of L within H sessions, walk-forward logit. Out of 15 variants of the phase
spread, a rule fixed in advance chose “σ + EWMA(S_w)”. Relative log-loss gain on 190 new stocks (bold: the 95%
interval by date excludes zero):

| “σ + EWMA(S_w)” against | 21 sessions | 63 sessions | 126 sessions |
|---|---|---|---|
| σ₆₀ from closes | **+1.48%** | **+0.96%** | +0.70% |
| GARCH(1,1) | **+1.28%** | **+1.05%** | **+1.44%** |
| HAR-RV with range | **−0.78%** | −0.22% | −0.53% |
| best simple volatility | −0.36% | +0.08% | +0.35% |

S_w added to the best simple volatility gives ≈ 0 (+0.10% / +0.06% / −0.06%). **The whole content of the result is
intraday-range volatility** (Parkinson 1980; Garman, Klass 1980; Alizadeh, Brandt, Diebold 2002): |α| has a median of
0.008, so tanh is linear and the e^{iπ/4} rotation is informationally neutral.

The result is robust: it holds with bootstrap blocks up to a year (21 and 63 sessions), in 16 of 19 years
(p = 0.002) and after excluding 2008–2009 and 2020 (+1.24%, significant). A naive row bootstrap would give intervals
5–9× narrower.

### 3. Economic significance (`results_economics/`)
Registered rule: every 5 sessions an equal-weight portfolio excludes the stocks with the highest p̂ (cost 10 bp).
Result: **no significant difference** — Δ net Sharpe “σ + EWMA(S_w)” − σ₆₀ = +0.003 [−0.022; +0.025] (20% cutoff)
and +0.031 [−0.033; +0.131] (time threshold). The forecasts work as a risk filter (excluding 20% of stocks removes
36–38% of drawdowns), but all of them almost equally; the gross advantage disappears at a cost of 1.8 bp.

### 4. Phase spread with a measured phase (`results_phase/`, `results_phase_confirmation/`)
S_w = 2·tanh(α·e^{iπ/4}/2) is an invertible function of the single series α, so it cannot carry more information
than α. The rebuild gives the phase its own data: the Corwin–Schultz moments β and γ form the vector

    Z = e^{−iπ/4}·(√β + i√γ) = A·e^{iφ},        α = −(2 + √2)·A·sin φ

For a diffusion E β = E γ, so π/4 is the diffusion direction and the phase φ measures the departure from it; the
modulus A is the range energy. 24 variants (angle φ, quarterly-cycle phase, directional phase) on two disjoint sets,
with a rule written down before evaluation (`results_phase/protocol.txt`): significantly better than HAR-RV with
range in both sets in ≥ 2 of 3 tasks and nowhere worse. **No variant meets it.** The angle φ hurts, the directional
phase adds nothing.

The only repeatable effect is the quarterly cycle (earnings releases) at 21 sessions: +0.12% and +0.19%. Although
it did not meet the rule, I tested it once, with a registration and SHA-256 sums of the code written down before
the prices were downloaded — a deviation from the protocol, recorded in `protocol.txt`:

| Set C (fresh stocks) | stocks | log-loss gain | 95% interval | result |
|---|---|---|---|---|
| 2005–2026 | 321 | **+0.15%** | [+0.06%; +0.24%] | confirmed |
| 1990–2004 | 105 | −0.02% | [−0.05%; +0.02%] | no replication |

An observation outside the registration, for a separate test: in 1990–2004 the angle φ gives +0.5–1.1% over the
best simple volatility in 3 of 3 tasks.

### Rejected strands
The following ideas were tested and rejected; their code and results were removed from the current version of the repository.
- **A liquidity field ψ = m·e^{iφ}** does not improve the forecasts, and a ~110-session cycle is significant at 2 of
  30 scales (chance level).
- **A Morlet integral** “beats” the benchmark (+4.9%) only through leakage: half of the window weight lies after the
  forecast day. Causal versions (Morlet, Paul, DOG, Haar, Laplace) give nothing.
- **All modules together** (first-passage theory, market mode, drawdowns) and **VIX** add nothing over σ₆₀.
- **The identity** N·σ_p² = 1 + (N − 1)ρ̄ is exact, but textbook material (Elton–Gruber).

## Method
- Walk-forward: features from the past only, refitting every 63 sessions exclusively on labels known before the
  refit day; all models on the same rows.
- Block bootstrap by date: the loss difference is first averaged over the stocks of each day (~940 effective days,
  not 175 thousand rows).
- Registrations and protocols before evaluation, disjoint sets A / B / C, one-off confirmations, Bonferroni.
- Theory: the full distribution of the time to drawdown (Laplace-transform inversion with Talbot's method), the
  Broadie–Glasserman–Kou correction for daily monitoring, Kaplan–Meier medians compared with the theoretical median.

## Limitations
- **Survivorship bias:** all sets come from today's index compositions, so the stocks that fell the most dropped out
  of the sample. The calibration is shifted; the model ranking may survive, but it does not have to. The
  `membership` command (below) keeps each stock only on the days it was an index member, which removes the
  look-ahead in the choice of stocks; stocks that left the index for good still have to be added with their own
  price history.
- Yahoo prices are adjusted for dividends and splits (O/H/L/C ratios within a session are preserved).
- The independence of the confirmation is cross-sectional, not temporal. Sets A, B and C are used up; the 1990–2004
  years of stocks A and B remain untouched.
- Registration dates are attested by the files and code sums, not by the Git history — the repository was published
  after the analyses.
- The code, file names and reports were translated from Polish to English after all analyses. The SHA-256 sums in
  `results_phase_confirmation/registration.txt` refer to the original source; the automatic check uses the sums of
  the translated files (`code_sums.txt`, `ast_sums.txt`).

## Running

```bash
pip install -e ".[test,data]"
python download_data.py                                                       # 125 development stocks
python download_data.py --set holdout --file market_data/sp_holdout.csv       # 190 new stocks
```

The data are not in the repository (Yahoo Finance licence). Each command writes a report to its own `results_*` folder:

```bash
python -m market_fatigue wohler       --csv market_data/sp_large.csv
python -m market_fatigue phase-spread --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
python -m market_fatigue robustness   --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
python -m market_fatigue economics    --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
python -m market_fatigue phase        --csv market_data/sp_large.csv --csv2 market_data/sp_holdout.csv
```

Confirmation on fresh stocks (the list was fixed before prices were downloaded; the command checks the code sums,
also accepting code that differs only in comments and docstrings):

```bash
python download_data.py --set fresh --start 1990-01-01 --end 2026-11-11 --file market_data/sp_fresh.csv
python -m market_fatigue phase-confirm --csv market_data/sp_fresh.csv
```

Point-in-time constituents (against survivorship bias): given a CSV of historical S&P 500 compositions with
columns `date,tickers` (for example the public history in `fja05680/sp500`), write a copy of a price file in which
each stock appears only while it was in the index, and rerun any command on it:

```bash
python -m market_fatigue membership --csv market_data/sp_large.csv --members sp500_history.csv --out market_data/sp_large_pit.csv
python -m market_fatigue robustness --csv market_data/sp_large_pit.csv --holdout market_data/sp_holdout_pit.csv
```

## Structure

| Module | What it does |
|---|---|
| `data.py` | CSV → OHLC panel, cutting into continuous segments (bad prints, corporate events) |
| `theory.py` | distribution of the time to drawdown, BGK correction, Miner's rule |
| `wohler.py` | episodes, Wöhler curve, Kaplan–Meier, GBM benchmark |
| `spread.py` | spread estimators: Corwin–Schultz, Abdi–Ranaldo, EDGE |
| `forecast.py` | look-ahead-free features, walk-forward logit, bootstrap by date |
| `search.py` | search for a form of S_w with a journal of attempts and a confirmation |
| `robustness.py` | volatility benchmarks (Yang–Zhang, GARCH, HAR-RV with range) and sensitivity tests |
| `economics.py` | risk-reduction rules, net Sharpe, turnover |
| `phase.py`, `phase_search.py`, `phase_confirmation.py` | phase spread in polar form, search under a protocol, confirmation |
| `membership.py` | point-in-time index membership filter (outside the registered code, so the code sums still hold) |

## Tests

```bash
pytest
```

The tests check, among other things, the absence of look-ahead in the whole pipeline, date clustering in the
bootstrap, agreement of the time-to-drawdown distribution with the exact series and with Monte Carlo, recovery of
the Corwin–Schultz α from the polar form to 10⁻¹³, agreement of EDGE with the `bidask` package, and the check of the
registered code sums.

## Licence

MIT — see [LICENSE](LICENSE).

