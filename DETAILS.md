# market-fatigue: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Results](#results) · [Method](#method) · [Limitations](#limitations) · [Running](#running) · [Structure](#structure) · [Tests](#tests) · [References](#references) · [Licence](#licence)

A test of hypotheses that carry concepts from the strength of materials over to the stock market: a price drawdown
is “failure”, volatility is the “stress amplitude”, and the time to a drawdown should follow a Wöhler (S–N) curve
(Basquin's law, Miner's rule). On top of that comes a “phase spread” built from the Corwin–Schultz bid–ask spread
estimator. Data: 125 + 190 S&P 500 stocks (2005–2026) as development sets and 321 fresh S&P 500 and MidCap 400
stocks for a one-off confirmation.

**Result: most of the claims do not hold up.** The published Wöhler slope m̂ ≈ 2 is close to an identity, because σ
was measured inside the episode; with σ measured before the episode the curve is *flatter* than for a diffusion
(m̂ ≈ 1.5 against 2.0 for a GBM), exactly as in a block bootstrap of the stocks' own returns (`wohler-check`). The
only forecasting gain comes from intraday-range (H/L) volatility, known since 1980; per-stock GARCH-t, idiosyncratic
volatility and beta (the top drawdown predictors in the literature) and the parameter-free theory do not beat it,
and neither do bridge-engineering tools: rainflow counting with the Eurocode damage-equivalent range, Miner damage
since the last failure, and analogues of the beam deflection curve, cable tension, Euler buckling and natural frequency.
The phase spread — also when rebuilt with a measured phase — does not beat HAR-RV with ranges. The only effect
confirmed on fresh stocks is a quarterly cycle in the intraday range (+0.15% log loss at 21 sessions), which does
not replicate in 1990–2004. It is not new: it is the earnings season. Stock volatility rises around quarterly
earnings releases (Beaver 1968; Patton and Verardo 2012), and returns follow a cycle between consecutive releases
(Linnainmaa and Zhang 2018). The test here confirms that a known calendar of firm news carries information about
drawdown risk; it does not support the material-fatigue hypothesis.

![Market Wöhler curve: time to a drawdown ≥ 20% as a function of volatility, 2875 episodes](results_wohler/fig1_wohler.png)

## Results

### 1. Wöhler curve (`results_wohler/`, corrected in `results_wohler_check/`)
- **Published fit:** m̂ = 2.02 [1.95; 2.11] versus 1.85 ± 0.05 for a GBM with the same volatilities, with σ measured
  *inside* the episode and only completed episodes with N ≥ 10. That m̂ ≈ 2 is close to an identity: N·σ̂² ≈ Σr² is
  algebra and Σr²/D² ≈ 1 holds on average for any martingale (Miner's sum), so m̂ ≈ 2 − slope(ln Σr²/D² on ln σ)
  = 2.06 (development) and 1.94 (holdout). Binning by in-episode σ also selects on the outcome: the pattern "calm
  episodes live ~1.8× longer than a diffusion, turbulent ones ~0.8×" disappears when σ is measured beforehand.
- **Check with σ measured before the episode** (250 sessions, censored log-normal AFT; AIC prefers it to Weibull by
  156 and 368):

  | L = 20% | development (125) | holdout (188) |
  |---|---|---|
  | m̂, ex-ante σ | **1.54** | **1.46** |
  | 95% CI by stocks | [1.44; 1.64] | [1.40; 1.52] |
  | 95% CI by stocks × 2-quarter blocks | [0.80; 2.03] | [0.73; 2.02] |
  | same procedure, GBM | 2.01 ± 0.04 | 1.95 ± 0.04 |
  | same procedure, block bootstrap of own returns | 1.53 ± 0.06 | 1.42 ± 0.05 |
  | KM median / theoretical median, σ deciles | 0.72–0.99 | 0.72–1.05 |

  The curve is flatter than for a diffusion, and a stationary block bootstrap of each stock's own returns (fat
  tails, short-range volatility clustering, no fatigue) reproduces it. Episodes live up to ~30% shorter than the
  theory with drift and daily monitoring, most at low σ. Against the theory itself (ln N = ln median_theory + a + b·ln σ/σ*):
  a = −0.47 [−0.98; 0.03], b = +0.50 [0.01; 1.26] (development, stocks × quarters); the same procedure gives
  b = +0.10 on a GBM and +0.53 on the block bootstrap, so the shape is what noisy ex-ante σ does, not the material.
  Intervals that resample calendar quarters jointly for all stocks are ~5× wider than the stock bootstrap.

  ![Wöhler check: life relative to the theory by ex-ante vs in-episode σ, and the exponent by method](results_wohler_check/fig_check_dev.png)
- **The ductile–brittle transition is not confirmed:** the excess over GBM *decreases* with the threshold L
  (+0.31 at 10% → +0.15 at 30%, published fit), whereas the hypothesis was that it increases.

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

### 2b. Extra benchmarks from the literature (`results_benchmarks/`)
Same walk-forward rows and bootstrap over days. Relative log-loss gain against “best simple volatility”
(holdout; development in brackets), at H = 21 / 63 / 126 sessions:

| candidate | 21 | 63 | 126 |
|---|---|---|---|
| GARCH(1,1)-t, per-stock parameters, α + β from 0.3 | **−1.26%** (**−1.52%**) | −0.54% (−0.65%) | −0.89% (−0.65%) |
| best + GARCH-t | −0.01% (−0.17%) | +0.07% (−0.14%) | −0.00% (−0.37%) |
| best + idiosyncratic vol + β (Goldberg & Mouti 2022) | −0.15% (−0.14%) | −0.39% (−0.40%) | −1.45% (−2.39%) |
| theory P(τ ≤ H), GARCH-t σ̄, drift, BGK — no fitted coefficients | **−5.6%** (−5.4%) | **−11.6%** (−9.1%) | **−12.0%** (−7.9%) |

Bold: the 95% interval excludes zero (also with ~1-year blocks); the rest are ties. GARCH-t is better than the
registered Gaussian GARCH with one shared (α, β), but neither beats range volatility. Idiosyncratic volatility and
beta add nothing once total volatility is in. The parameter-free theory ranks like σ (AUC 0.66–0.75), but its
probabilities are too high on average (e.g. 37% predicted against 28.5% observed at H = 126 with GARCH-t) and too
extreme, so the fitted logit beats it; fed with σ₆₀ it loses even more (−10% to −18%).

### 2c. Bridge-engineering tools and formulas (`results_engineering/`)
Tools of steel-bridge assessment carried over literally, all computed causally and fed to the same walk-forward:
rainflow cycle counting (ASTM E1049, as a stream on log closes) with the damage-equivalent range of EN 1993-1-9,
Δ_eq = (Σ nᵢ·Δᵢᵐ/N)^(1/m) over 252 sessions (m = 3 and m = 5, the two Eurocode slopes), and "rainflow filtering"
(yearly count of cycles larger than 5σ₆₀); Palmgren–Miner damage *with repair* (Σr²/D² and the age since the stock
last fell 20% from its peak — the direct test of whether the material remembers its load history); and four
structural formulas read with market variables:

- deflection curve of a beam, EI·w'' = −M → least-squares curvature of the log-price path over 126 sessions, in σ;
- main-cable tension of a suspension bridge, H = qL²/(8f) → load q = σ₆₀², span L = sessions since the peak, sag
  f = drawdown from it;
- Euler's critical load, P_cr = π²EI/(KL)² → ratio P/P_cr with P = rise above the 252-session low in σ and L =
  sessions since that low (a long, strong rise "buckles" first);
- natural frequency, f = √(k/m)/2π → stiffness k = −ln φ of the AR(1) pull back to the 50-session mean, with
  Rice's zero-crossing rate.

Relative log-loss gain, holdout (development in brackets where it differs in kind), H = 21 / 63 / 126:

| candidate, added to σ | against “logit σ” | against “best simple volatility” |
|---|---|---|
| rainflow Δ_eq, m = 3 | −0.35% / −0.64% / **−2.39%** | **−2.22%** / **−1.52%** / −2.73% |
| rainflow filtering | −0.04% / −0.05% / −0.04% | **−1.90%** / −0.92% / −0.37% |
| Miner with repair + age | **+0.25%** (+0.12%) / +0.10% / −0.18% | **−1.62%** / −0.78% / −0.51% |
| beam curvature | −0.00% / −0.12% / −0.27% | **−1.87%** / −0.99% / −0.60% |
| cable tension | −0.09% / −0.14% / −0.48% | **−1.96%** / **−1.01%** / −0.81% |
| Euler load ratio | +0.06% / −0.10% / −0.39% | **−1.81%** / −0.98% / −0.73% |
| natural frequency + zero crossings | +0.29% (+0.34%) / +0.18% / −0.15% | **−1.57%** / −0.69% / −0.48% |
| all four formulas added to the best volatility | | +0.05% / −0.15% / **−1.19%** (**−2.06%**) |
| Miner with repair added to the best volatility | | +0.05% / −0.06% / −0.29% |

Bold: the 95% interval by day excludes zero with blocks of H and with ~1-year blocks. None of them helps. The
damage-equivalent range adds noise to σ; the Miner sum since the last failure carries no information beyond current
volatility, consistent with a price whose remaining life depends on the current drawdown and σ, not on accumulated
damage; curvature, cable tension and the Euler ratio are functions of σ, the time since the peak or the low and the
current drawdown, which add nothing once σ is in; the pull back to the mean gives at most +0.3% at 21 sessions and
that disappears against range volatility. The remaining bridge rules map onto what is already here: the AASHTO
infinite-life threshold and the Eurocode knee correspond to the drift knee σ* = √(2μD), and the log-normal
reliability index is the censored AFT of section 1.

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

The only repeatable effect is the quarterly cycle (earnings releases, a known source of volatility; see the
references) at 21 sessions: +0.12% and +0.19%. Although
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
- Wöhler check: σ from 250 sessions before each episode, censored log-normal AFT fitted on calendar-quarter pieces
  of the episodes (counting-process form, so the likelihood equals the whole-episode one), bootstrap of moving
  2-quarter blocks shared by all stocks, crossed with stocks; the theory median enters as an offset.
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
python -m market_fatigue wohler-check --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
python -m market_fatigue benchmarks   --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
python -m market_fatigue engineering  --csv market_data/sp_large.csv --holdout market_data/sp_holdout.csv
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
| `survival.py` | Wöhler check: ex-ante σ, censored AFT on quarter pieces, quarter-block bootstrap, test against the drift curve, null panels |
| `benchmarks.py` | per-stock GARCH-t, idiosyncratic volatility and beta, parameter-free theory forecasts (registered modules only imported) |
| `engineering.py` | bridge-engineering tools: streaming rainflow count (ASTM E1049), Eurocode damage-equivalent range, Miner damage with repair, beam curvature, cable tension, Euler load ratio, natural frequency |

## Tests

```bash
pytest
```

The tests check, among other things, the absence of look-ahead in the whole pipeline, date clustering in the
bootstrap, agreement of the time-to-drawdown distribution with the exact series and with Monte Carlo, recovery of
the Corwin–Schultz α from the polar form to 10⁻¹³, agreement of EDGE with the `bidask` package, and the check of the
registered code sums.

## References

- Alizadeh S., Brandt M. W., Diebold F. X. (2002), Range-based estimation of stochastic volatility models, Journal of
  Finance 57(3), 1047-1091.
- Ang A., Hodrick R. J., Xing Y., Zhang X. (2006), The cross-section of volatility and expected returns, Journal of
  Finance 61(1), 259-299.
- Basquin O. H. (1910), The exponential law of endurance tests, Proceedings of the American Society for Testing and
  Materials 10, 625-630.
- Beaver W. H. (1968), The information content of annual earnings announcements, Journal of Accounting Research 6,
  67-92.
- Bollerslev T. (1986), Generalized autoregressive conditional heteroskedasticity, Journal of Econometrics 31(3),
  307-327.
- Corsi F. (2009), A simple approximate long-memory model of realized volatility, Journal of Financial Econometrics
  7(2), 174-196.
- Corwin S. A., Schultz P. (2012), A simple way to estimate bid-ask spreads from daily high and low prices, Journal
  of Finance 67(2), 719-760.
- Garman M. B., Klass M. J. (1980), On the estimation of security price volatilities from historical data, Journal
  of Business 53(1), 67-78.
- Goldberg L. R., Mouti S. (2022), Sustainable investing and the cross-section of returns and maximum drawdown,
  Journal of Finance and Data Science 8, 353-387.
- Linnainmaa J. T., Zhang C. Y. (2018), The earnings announcement return cycle, working paper (AEA/ASSA 2019).
- Magdon-Ismail M., Atiya A. F., Pratap A., Abu-Mostafa Y. S. (2004), On the maximum drawdown of a Brownian motion,
  Journal of Applied Probability 41(1), 147-161.
- Matsuishi M., Endo T. (1968), Fatigue of metals subjected to varying stress, Japan Society of Mechanical Engineers.
- Miner M. A. (1945), Cumulative damage in fatigue, Journal of Applied Mechanics 12, A159-A164.
- Parkinson M. (1980), The extreme value method for estimating the variance of the rate of return, Journal of
  Business 53(1), 61-65.
- Patton A. J., Verardo M. (2012), Does beta move with news? Firm-specific information flows and learning about
  profitability, Review of Financial Studies 25(9), 2789-2839.

## Licence

MIT — see [LICENSE](LICENSE).
