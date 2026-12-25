# commodity-loss-fatigue: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Data](#data) · [A position as a specimen](#a-position-as-a-specimen) · [Hypotheses](#hypotheses) · [Method](#method) · [Results](#results) · [After the scoring](#after-the-scoring) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [Related literature](#related-literature) · [Files](#files) · [Usage](#usage) · [References](#references)

Engineers do not ask whether a bridge will break under the next lorry. They ask how many lorries it will carry, and they
have had tools for that since the railways: a curve that turns stress into life (Wöhler), a rule that adds up damage
(Miner), a way to count cycles in a messy history (rainflow). A portfolio manager with a loss limit asks the same: how
long will this position last, does a loss heal or grow, and how much volatility may the book carry? This study puts the
tools to work on commodity futures and checks them on thirty years that had not been looked at.

## Data

| Series | What it is | Source |
|---|---|---|
| Prices by contract | the held contract, the next one and the one that shows the carry, from 1970 to 28 March 2024 | [pysystemtrade](https://github.com/robcarver17/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7/data/futures/multiple_prices_csv), commit bbf5cf8 |
| Front contracts | daily closes, from June 2000 to 23 December 2026 | Yahoo Finance |

- **Markets.** 27 by contract: WTI and Brent crude oil, heating oil, gasoline, gasoil, natural gas; gold, silver,
  copper, platinum, palladium; corn, Chicago and Kansas wheat, soybeans, soybean meal and oil, oats, rice; sugar, cocoa,
  cotton, orange juice; live cattle, feeder cattle, lean hogs, milk. Eleven of them have prices in 1972, 19 by 1985, 27
  by 1998. Yahoo has 21: no Brent, gasoil, oats, rice, cocoa, orange juice and milk, but coffee.
- **Rolls.** On the day of a roll the return is that of the new contract, from its own price the day before. In the
  front contracts the first session of each new one is left out, because the series jumps there.
- **One close a day.** Up to about 2009 the files hold one row a day, the settlement. Later they also hold hourly
  prices, and the row that looks like the settlement can be that of the day before. A day with prices from 15:00 on is
  therefore closed at the last of them. Checked against Yahoo in five periods from 2001 to 2019, no market is then out
  of step. With the last row of each day instead, nine of 20 would run a day late. The median correlation of daily
  returns is 0.92; it is lowest in lean hogs, 0.5 to 0.7, where the two sources hold different delivery months.
- **Daily limits.** Exchanges stop trading once a price has moved by a set amount. Nobody can sell there, so a close
  that is locked at the limit is skipped and its move is paid at the next free close. A limit is recognised as the
  largest move of the half years around it that comes back to the tick at least four times. That is 0.9% of the closes
  in the holdout, almost half of them in cattle and hogs, and less than 0.1% later.
- **A market takes part** if it had prices on 45 of the last 61 sessions and at most a fifth of them unchanged.
- **Snapshots.** Every file is stored on the first download and its SHA-256 is in [results/data.csv](results/data.csv).
  Nothing is redistributed.

## A position as a specimen

| On the bridge | In the book | How it is measured |
|---|---|---|
| Stress | volatility of the market | a session, equal parts of the past year and of an average with a half-life of 60 sessions |
| Strength | loss limit | L from the best price, a depth of D = -ln(1 - L) in log price |
| Life | sessions until the limit is reached | looked at once a day; after 252 sessions the test ends (run-out) |
| Wöhler's curve | how long positions last | the power law of Basquin (1910): ln N = a - m ln(volatility / D) + scatter |
| Miner's damage sum | memory of losses | Miner (1945)\*, see below |
| Rainflow cycles | swings of the past year | ASTM E1049, with the damage-equivalent range of EN 1993-1-9 for the slopes 3 and 5 |
| Inspection and repair | stop loss | the position is closed at the next close after the loss is seen |
| Allowed damage sum | safety margin of a book | the variance in the formula is divided by it |
| Endurance limit | volatility below which the drift heals faster than volatility damages | 2 D S / (1 + D) for a Sharpe ratio S |
| Safe life, damage tolerance | constant volatility, or volatility that is cut after a loss | see [books](#books-under-a-loss-limit) |

**Miner's rule, made exact.** In steel the rule is an approximation. For a position it can be written as an identity.
Let x be the gain of a day and Y the loss from the best value, both in units of the volatility before the position was
opened. The damage of a day is

    d = x^2 - max(x - Y, 0)^2

so every move counts, down or back up, except what goes beyond the old best. The next loss is Y' = max(Y - x, 0), and in
every case

    Y'^2 - Y^2 = d - 2 Y x

Without memory the expected gain x is zero whatever Y is. The last term then vanishes on average, and the damage that a
position takes until it breaks equals its squared loss, however wildly volatility moves on the way. Their ratio is the
damage sum at failure, and it is 1. This is Miner's rule: only the sum counts, not the order.

If the sum is below 1, Y x is negative on average: a position that is down goes on falling. The same term is the result
of a holder who adds to a position in proportion to its loss. So a sum below 1 and a loss from averaging down are one
and the same fact.

Engineers know sums below 1 as well. For welded joints under loads that change in size, design codes advise a limit of
0.5 (Liu et al. 2022)\*.

**The curve of a random walk.** Taylor (1975) gives the mean life of a random walk without drift as (D / volatility)^2,
a Wöhler curve with a slope of 2; the whole distribution follows from Lehoczky (1977), inverted by the method of Abate
and Valkó (2004), with the correction of Broadie, Glasserman and Kou (1997) for a loss that is looked at once a day. It
is the yardstick for the curve and for the books.

**Four formulas from the design of bridges** describe the past year of a position:

- beam: E I w'' = -M, the curvature of the price path over 126 sessions,
- cable: H = q L^2 / (8 f), with the variance as load, the sessions since the high as span and the fall as sag,
- column: Euler's load, pi^2 E I / L^2, against the rise from the low and the sessions it took,
- spring: f = sqrt(k / m) / (2 pi), with k as the speed at which the price returns to its mean of 50 sessions, and the
  number of times it crosses that mean (Rice 1944).

## Hypotheses

The research sample runs from August 2001 to December 2019. The holdout is what lies before it, February 1972 to July
2001, and the years from 2020 are an extra check. The tests, their settings and the results of the research sample were
committed and pushed first ([2bce3ef](../../commit/2bce3efdcebdbb343cf346d0c0a3354a4cf4c2a4)). Until then the other
years had only been checked for the quality of their prices: days, rolls, gaps, the largest moves, daily limits. Each
sample was scored once: the code refuses a second run, and [.scored_holdout](results/.scored_holdout) and
[.scored_later](results/.scored_later) record commit and time.

| | Hypothesis | It holds if |
|---|---|---|
| H1 | Wöhler: the curve learned on the research sample tells how many positions break within 21 and 63 sessions | the mean error over ten levels of stress is at most 3 points and smaller than that of a random walk |
| H2 | Miner: positions break before the damage adds up (main test) | the damage sum at a limit of two monthly volatilities, with the drift of each market taken out, is below 1, one-sided test at 5% |
| H3 | A position that has lost one monthly volatility goes on losing over the next 21 sessions | its return from the next close on is below zero, same test |
| H4 | After a quick loss, made in at most 12 sessions, more than after a slow one | the difference is below zero, same test |
| H5a | Closing such a position for 21 sessions pays after costs | the 90% interval of the gain is above zero |
| H5b | The loss says more than the trends of 1, 3 and 12 months | its slope next to them is below zero, one-sided test at 5% |
| H6 | Each of seven tools says more about the next failure than volatility | the gain in log loss is above zero, one-sided test at 5% after Holm's correction |
| H7 | A book sized with a damage sum of 0.8 falls by 10% about as often as planned, in 5% of the years | in at most 8% of the years, and nearer to 5% than with the formula for a random walk |
| H8 | The published gain of a 5% stop on momentum and carry is the price at which the exit is booked | at the next close three quarters of it are gone, and books drawn by lot gain as much, within 2 points a year |

## Method

**Wöhler (H1).** At every month end each market is bought and sold short, with loss limits of 5, 10 and 20% from the
best price. A censored log-normal curve is fitted by maximum likelihood, so that run-outs count as lives longer than 252
sessions. In the research sample each sector is judged by the curve of the four others, in the holdout by the curve of
the research sample.

**Miner (H2).** Every market is held long and short, one position after another: each is opened at the close at which
the one before broke, and it breaks once it has lost two monthly volatilities from its best value. The sum is that of
all damage over that of all squared losses. Limits of 1, 1.5 and 3 monthly volatilities are reported next to it.

**After a loss (H3 to H5).** Positions opened at a month end that lose one monthly volatility from their opening price
before the next month end. They are sold at the next free close and bought back 21 sessions later. Results are in basis
points of a position held at 10% volatility a year. Each trade costs 6 basis points of the value in energy and metals, 8
in grains and livestock and 10 in softs, here and in H8. That is twice as much as in
[commodity-sleeve-pl](https://github.com/piotr-malysz/commodity-sleeve-pl), where the same rates pay for a purchase and
a sale together, so results after costs err on the cautious side. For H5b the next 21 sessions of every market, on every
day of the sample, are regressed on the three trends and on the loss.

**The other tools (H6).** A logistic regression gives the chance that a position loses 5% within 21 sessions or 10%
within 63, from volatilities with half-lives of 10 and 60 sessions and of the past year. Each tool is added alone. The
gain is the average over both tasks. In the research sample every fifth of the years is judged by models of the others,
with a year left out around it; the holdout is judged by the models of the research sample.

**Books (H7).** Four books, renewed at month ends with positions in proportion to 1 / volatility: trend (the sign of the
past year), momentum and carry (upper half long, lower half short), and long only. Each is scaled to 10% volatility by
its own past. Years are put together from stretches of 63 sessions of a book's own history, 20,000 of them, and set to a
Sharpe ratio of 0.5. The share of years with a fall of 10% from the top is compared with the plan. The allowed damage
sum was calibrated the way a design code sets its margins: of 1, 0.95, 0.9 and so on, 0.8 brought the four books of the
research sample nearest to 5% on average.

**The price of the exit (H8).** The setting of Fan and Zhang (2024): upper half long, lower half short by the past year
or by carry, equal weights, renewed every month, a stop on every position that is checked at the close, cash until the
end of the month. The exit is booked at the stop, at the close at which the stop was hit, or at the next one. The same
is done for 200 books whose positions are drawn by lot. Because these years contain the holdout, they were run after it.

**Chance.** Intervals and p-values come from a bootstrap of 5,000 draws in blocks of 12 months, all markets together. As
a placebo H2, H3 and H4 are repeated on 200 histories in which every day gets a random sign, the same for all markets:
volatility and common moves stay, memory goes.

## Results

| | Test | Research sample | Holdout | From 2020 | Holds? |
|---|---|---|---|---|---|
| H1 | mean error within 21 sessions, points | 0.7, random walk 2.9 | 1.6, random walk 3.4 | 1.6, random walk 2.7 | **yes** |
| | within 63 sessions | 1.0, random walk 3.3 | 1.0, random walk 4.7 | 2.0, random walk 4.8 | **yes** |
| H2 | damage sum | 0.95 (0.92 to 0.98), placebo p = 0.010 | 0.90 (0.88 to 0.93), placebo p < 0.005 | 0.90 (0.83 to 0.98), placebo p = 0.005 | **yes** |
| H3 | the next 21 sessions, bp | -29 (-49 to -8), placebo p = 0.010 | -54 (-75 to -35), placebo p < 0.005 | -19 (-53 to 16), placebo p = 0.135 | **yes**, not proven from 2020 |
| H4 | quick minus slow, bp | -39 (-74 to -3), placebo p = 0.010 | +13 (-20 to 46), placebo p = 0.820 | +75 (15 to 133), placebo p = 0.970 | no |
| H5a | gain of closing after costs, bp | +22 (1 to 42) | +46 (27 to 67) | +12 (-22 to 46) | **yes**, not proven from 2020 |
| H5b | the loss next to the trends, bp | -9 (-17 to 0) | -17 (-32 to -4) | +29 (12 to 46) | yes, but reversed from 2020 |
| H6 | natural frequency, gain in log loss | +0.44% (0.17 to 0.70) | +0.81% (0.59 to 1.04) | +0.18% (-0.42 to 0.82) | **yes**, not proven from 2020 |
| | Euler's load | +0.14% (-0.22 to 0.49) | +0.53% (0.27 to 0.79) | +0.54% (0.07 to 1.05) | only in the holdout |
| | rainflow, range of Eurocode 3 | 0.00% (-0.11 to 0.11) | +0.15% (0.06 to 0.23) | +0.20% (0.02 to 0.37) | only in the holdout |
| | Miner's damage with repair | -0.08% (-0.15 to -0.01) | +0.06% (0.03 to 0.10) | +0.06% (0.02 to 0.12) | only in the holdout |
| | rainflow, big cycles | +0.01% (-0.07 to 0.07) | +0.05% (-0.03 to 0.12) | -0.08% (-0.21 to 0.08) | no |
| | cable tension | -0.04% (-0.07 to -0.01) | +0.01% (-0.01 to 0.02) | +0.02% (-0.02 to 0.06) | no |
| | beam curvature | -0.12% (-0.20 to -0.04) | -0.01% (-0.04 to 0.02) | 0.00% (-0.09 to 0.09) | no |
| H7 | years with a fall of 10%, plan 5% | 4.7%, plain formula 8.6% | 5.9%, plain formula 10.4% | 6.0%, plain formula 8.5% | **yes** |

| H8, 1983 to 2022 | Exit at the stop | Exit at the next close | Published | Holds? |
|---|---|---|---|---|
| Momentum, gain of a 5% stop, points a year | +8.2 | 0.0 | +8.7 | **yes** |
| Carry | +8.1 | +0.1 | +8.5 | **yes** |
| Books drawn by lot | +8.8 | +0.9 | | |

In brackets 90% intervals. A second program, written separately from the raw files on, gives the same H2 to H5a in the
holdout, and in the other samples sums within 0.004 and returns within 2 basis points.

**Both samples together**, weighted by precision, put the damage sum at 0.92 (t = -6.9), the month after a loss at -42
bp (t = -4.8) and the gain of closing at +34 bp (t = 3.9). These averages flatter: the research sample shaped the tests.
All three effects were larger in the holdout, but only the damage sum changed by more than chance allows, by 2.2
standard errors.

### Wöhler's curve

![Wöhler curve of commodity positions](figures/woehler.png)

The curve of the research sample is ln N = 0.98 - 1.56 ln(stress), with a scatter of 0.90. Fitted on the holdout alone
it would be 1.12, 1.50 and 0.94. With it a limit turns into time: in a market with a volatility of 30% a year a position
with a limit of 10% has a stress of 0.18, and half of such positions are broken after 39 sessions.

Across markets the median lives lie on the line of the random walk. What the random walk misses is that stress does not
stay: calm markets wake up and wild ones calm down, so that fewer positions break at high stress and more at low stress
than a constant volatility would have it. That is why the curve is flatter than 2, and why it is the better guide for a
single position. At the highest stress of the holdout the random walk is 10 points too high.

### Miner's rule

![Miner's sum](figures/miner.png)

| Limit, monthly volatilities | Research sample | Holdout | From 2020 | Median life in the holdout |
|---|---|---|---|---|
| 1 | 0.98 (0.96 to 1.00) | 0.94 (0.93 to 0.96) | 0.94 (0.90 to 0.98) | 24 sessions |
| 1.5 | 0.97 (0.95 to 1.00) | 0.91 (0.89 to 0.93) | 0.91 (0.87 to 0.97) | 44 |
| **2, the main test** | 0.95 (0.92 to 0.98) | 0.90 (0.88 to 0.93) | 0.90 (0.83 to 0.98) | 68 |
| 3 | 0.92 (0.87 to 0.97) | 0.86 (0.83 to 0.89) | 0.88 (0.79 to 1.01) | 130 |

- **The deeper the loss, the further from 1.** Small losses hardly remember, large ones do.
- **It is no matter of side.** Longs and shorts have the same sum in the research sample (0.95 and 0.95) and nearly the
  same in the holdout (0.88 and 0.93). With the drift of the markets left in, shorts look worse than longs, because
  prices rose.
- **It is broad.** In the holdout the sum is 0.87 in energy and metals, 0.88 in grains, 0.94 in softs and 0.95 in
  livestock, and it stays between 0.89 and 0.91 without any one sector. If closes at the daily limit are counted as
  prices, it is 0.89.
- **What averaging down costs.** A holder who buys more as a position loses, up to double its size where it breaks, and
  always at the next close, loses another 18 bp (9 to 27) for every position that breaks in the research sample and 21
  bp (13 to 29) in the holdout. From 2020 it is 3 bp (-22 to 25) in the main source and 26 bp (11 to 41) in Yahoo's.
- **Pace says nothing.** Miner's rule claims that the order of the loads does not matter. For the memory of losses that
  is wrong, for their pace it is right: quick losses were worse in the research sample, slow ones in the holdout and
  from 2020 (H4).

### After a loss

| The next sessions, bp | Research sample | Holdout | From 2020 |
|---|---|---|---|
| 5 | -9 (-17 to -2) | -11 (-19 to -4) | -5 (-24 to 13) |
| 10 | -18 (-31 to -4) | -32 (-45 to -21) | -7 (-52 to 33) |
| **21** | -29 (-49 to -8) | -54 (-75 to -35) | -19 (-53 to 16) |
| 42 | -61 (-102 to -22) | -75 (-104 to -49) | -63 (-136 to 8) |
| 63 | -60 (-111 to -9) | -95 (-130 to -63) | -74 (-156 to 16) |

- **How often.** A quarter of the positions lose a month's volatility within their month: 3,297 in the holdout, 2,941 in
  the research sample, 666 from 2020.
- **Costs** take 6 to 8 of these basis points.
- **Most of it is trend.** Next to the trends of 1, 3 and 12 months the loss itself keeps 9 of 29 basis points in the
  research sample and 17 of 54 in the holdout. From 2020 its slope turned: at a given trend, a position that had just
  lost recovered.

### The price of the exit

![What a stop adds, by the price of the exit](figures/exits.png)

| 1983 to 2022, points a year | Exit at the stop | At the same close | At the next close | Next close, after costs | Published |
|---|---|---|---|---|---|
| Momentum, stop of 5% | +8.2 | +0.7 | 0.0 | -0.9 (-2.0 to 0.2) | +8.7 |
| Momentum, 10% | +3.3 | +0.1 | +0.1 | -0.2 (-0.8 to 0.4) | +3.4 |
| Momentum, 20% | +0.5 | -0.1 | 0.0 | -0.1 (-0.4 to 0.2) | +0.4 |
| Carry, 5% | +8.1 | +0.7 | +0.1 | -0.8 (-1.9 to 0.3) | +8.5 |
| Carry, 10% | +3.1 | +0.1 | +0.1 | -0.2 (-0.9 to 0.5) | +2.9 |
| Carry, 20% | +0.7 | +0.1 | +0.1 | 0.0 (-0.3 to 0.3) | +0.5 |

Without a stop momentum earned 3.3% a year and carry 3.8%, against 3.1% and 3.2% in the paper. With an exit at the stop
the Sharpe ratio of momentum goes from 0.44 to 2.06 and that of carry from 0.65 to 2.54; the paper has 0.52 to 2.54 and
0.61 to 2.69.

Why a stop price flatters: the stop is checked at the close, and by then the price is already beyond it, by 0.7 of a
day's volatility on average. An exit booked at the stop hands that back, every month and for half of the positions. No
skill is involved, which is why books drawn by lot gain as much. The paper does not say at which price it books the
exit, and its code was not available, so this is the likely reading, not a proven one.

### The other tools

![What each tool adds to volatility](figures/tools.png)

| 10% within 63 sessions | Research sample | Holdout | From 2020 |
|---|---|---|---|
| Slow markets broke | 64%, by volatility 60% | 61%, by volatility 59% | 69%, by volatility 67% |
| Fast markets broke | 49%, by volatility 53% | 40%, by volatility 46% | 55%, by volatility 57% |

- **Natural frequency** is the one tool that passed in both samples. A market with a soft spring, one that takes long to
  return to its mean, breaks positions on both sides more often than its volatility says. Slow and fast are thirds of
  the research sample. It is memory once more, seen without choosing a side. On Yahoo's front contracts it hurt from
  2020 (-0.49%, -0.93 to -0.05).
- **Euler's load** is high when a long rise has carried the position. Such positions broke less often, which is trend:
  the trends of 1 and 12 months gain +0.40% in the holdout by themselves.
- **Rainflow and damage with repair** passed in the holdout with gains of 0.15% and 0.06%, too small to use, and had
  shown nothing in the research sample.

### Books under a loss limit

| Years with a fall of 10%, plan 5% | Trend | Momentum | Carry | Long only | Average |
|---|---|---|---|---|---|
| Plain formula, 5.7% volatility: research sample | 5.7% | 6.6% | 7.4% | 14.9% | 8.6% |
| holdout | 9.0% | 9.9% | 10.7% | 12.1% | 10.4% |
| from 2020 | 2.8% | 4.8% | 6.2% | 20.3% | 8.5% |
| Damage sum of 0.8, 5.0% volatility: research sample | 2.4% | 3.1% | 3.9% | 9.2% | 4.7% |
| holdout | 4.9% | 5.7% | 6.2% | 6.9% | 5.9% |
| from 2020 | 0.9% | 1.8% | 2.8% | 18.4% | 6.0% |

- **The formula is right for a book without memory.** With the days of each book shuffled, the plain design falls by 10%
  in 5.1% to 5.2% of the years.
- **Memory raises that to between 8.5% and 10.4%,** and a damage sum of 0.8 takes most of it back. The price is an
  eighth of the volatility.
- **Long only is the weak spot.** Nothing in such a book gains while commodities keep falling.

![Wöhler curve of a book](figures/book_lives.png)

A book has a Wöhler curve of its own. With a Sharpe ratio of 0.5 and a limit of 10%, half of the books are gone after
little more than a year at 10% volatility and after half a year at 15%. The endurance limit is 9.5%: from there down
life grows faster than with the square, to between 4 and 7 years at 5% volatility in the holdout and the research
sample.

| Same limit, same chance of 5% a year, trend book of the holdout | Volatility at the start | Mean result | Median result | Worst tenth |
|---|---|---|---|---|
| Safe life: constant volatility | 5.0% | +2.6% | +2.4% | -5.1% |
| Damage tolerant: half the volatility after a fall of 5% | 7.1% | +3.5% | +2.4% | -6.0% |
| Damage tolerant: volatility in proportion to the room left | 27.6% | +8.2% | +1.5% | -9.2% |

Cutting risk after a loss lets a book start with more. The mean goes up and the typical year does not. The last line is
the policy that Grossman and Zhou (1993)\* derive as optimal for a manager who may never cross the limit; it needs
volatility that few would run.

## After the scoring

These questions were asked once the results were known. They describe them; they are no tests.

**With or against the trend.**

![What a position earned after a loss](figures/after_loss.png)

| The 21 sessions after the loss, bp | Holdout | Research sample | From 2020 | Yahoo, 2001 to 2019 | Yahoo, from 2020 |
|---|---|---|---|---|---|
| Position with the trend of the past year | -6 (-28 to 15) | -10 (-39 to 17) | +15 (-35 to 57) | +3 (-21 to 28) | +19 (-14 to 55) |
| Position against it | -86 (-118 to -57) | -44 (-70 to -14) | -47 (-77 to -7) | -30 (-58 to 0) | -37 (-78 to 5) |
| Closing the first kind, after costs | -2 (-23 to 20) | +4 (-23 to 33) | -21 (-63 to 29) | -10 (-34 to 15) | -24 (-61 to 8) |
| Closing the second kind | +78 (49 to 111) | +37 (7 to 63) | +41 (0 to 71) | +23 (-6 to 51) | +31 (-12 to 72) |

Over 21 sessions the whole effect sits in positions that stood against the trend when they were opened. It explains why
a stop does nothing for a momentum book: that book has few of them.

**Decade by decade.**

| | 1972-1979 | 1980-1989 | 1990-2000 | 2001-2009 | 2010-2019 | 2020-2024 |
|---|---|---|---|---|---|---|
| Damage sum | 0.85 | 0.91 | 0.91 | 0.95 | 0.96 | 0.90 |
| After a loss, bp | -127 | -54 | -27 | -44 | -15 (-43 to 13) | -19 (-53 to 16) |
| Against the trend, bp | -183 | -78 | -58 | -69 | -20 (-63 to 27) | -47 (-77 to -7) |

The memory never went away, but it has become weaker. What a loss foretold in the 1970s was seven to nine times what it
has foretold since 2010.

## What this means for a portfolio manager

1. **Do not add to a loser because it is cheaper now.** Over five decades the units bought on the way down lost more
   than they made. If there is a reason to buy more, it has to be a new one.
2. **Close a loser that stands against the trend of the past year, and stay out for a month.** One monthly volatility is
   the size of loss that was tested. Leave a loser that stands with the trend: closing it was not worth the costs. The
   split by trend was the same in all three samples, but it was found after the scoring.
3. **Do not expect a stop to improve a momentum or carry book.** At prices one can trade a stop of 5% added nothing from
   1983 to 2022, and from 2020 it took 5 to 7 points a year before costs. Ask any backtest of stops at which price it
   gets out.
4. **Size the book for its memory.** For a limit of 10% and one failure in twenty years, 5% volatility, an eighth less
   than the formula says. A long-only book needs less still.
5. **Think of a limit as time.** `lossfatigue now` turns the volatility of today into the median life of a position. If
   half of the positions reach their limit within three weeks, the limit is too tight to say anything about the ideas
   behind them. Set limits in volatilities, not in per cent.
6. **Expect less than the past gave.** Since 2010 the month after a loss has cost 15 to 19 bp on average, two to three
   times the costs.

## Limitations

- **The holdout is older than the research sample.** It shows that the memory was there before anyone looked, not that
  it will last. The years after are few: with effects as large as in the research sample the tests had a chance of 20%
  to 34% to pass from 2020. In the holdout it was 57% to 86%.
- **Neither test sample was fully unknown.** That trends paid in the 1970s and 1980s is in the literature, and what
  momentum earned from 2021 was known from
  [commodity-momentum-analysis](https://github.com/piotr-malysz/commodity-momentum-analysis). H2 and H3 therefore had a
  head start.
- **One source before 2001.** Its prices cannot be checked against a second one there. Limit days are recognised by a
  rule, and a price that was reported late would look like memory. The return from the next close on does not depend on
  the first day after a loss, the damage sum does.
- **On the second source the month after a loss is not proven.** It costs 13 bp from 2001 to 2019 and 11 bp from 2020.
  Front contracts are more volatile than the later contracts of the main source, 37% a year against 29% in crude oil.
  Books on them came closer to the formula: 5.6% with the plain design, 2.7% with the damage sum of 0.8.
- **No manager holds every market on both sides.** The specimens show what losses are like, not what a selection of
  positions would have earned.
- **Costs are assumptions,** and before 2001 they were probably higher.
- **H8 is about one paper.** It has the closest setting and its numbers are matched for both books at three stops, but
  at which price it books the exit is inferred.
- **H7 takes the Sharpe ratio as given.** A manager does not know it. With a damage sum of 0.8 the same limit allows
  4.3% volatility if the Sharpe ratio is zero and 5.8% if it is one.
- **The numbers in H6 are small.** A gain of 0.8% in log loss moves a chance of 46% to about 40% for the fastest third
  of the markets. It is a hint for a limit, not a signal.

## Related literature

Works marked with \* are cited from their abstract or parts of the text.

- **Stops.** Kaminski and Lo (2014)\* show that a stop always costs return when prices are a random walk and can pay
  when they have momentum. Lo and Remorov (2017)\* find tight stops on US stocks worse than holding on, mostly because
  of costs. For commodities Fan and Zhang (2024) report large gains, discussed above. No published check of that result
  was found among the works that cite it.
- **Trend.** Moskowitz, Ooi and Pedersen (2012)\* find that returns persist for 1 to 12 months in each of 58 futures,
  and Hurst, Ooi and Pedersen (2017)\* that following trends paid in every decade since 1880. A damage sum below 1 is
  the same memory, seen from inside a losing position.
- **Riding losses.** In Korean stock index futures investors ride their losses, and those who do so more earn less (Choe
  and Eom 2009)\*. The damage sum shows how much of such a cost lies in the prices.
- **Pace.** In US stocks gradual moves go on and abrupt ones do not (Da, Gurun and Warachka 2014)\*. Here the pace had
  no stable sign.
- **Loss limits.** The distribution of the largest fall of a random walk is known (Magdon-Ismail et al. 2004)\*. Bailey
  and López de Prado (2015)\* show that ignoring serial correlation understates the falls of hedge funds by up to 70%,
  so that good managers are stopped out too often. Van Hemert et al. (2020)\* discuss how to set such limits for
  managers.
- **Fatigue.** Schijve (2003)\* reviews a century of it. Birnbaum and Saunders (1968)\* derive Miner's rule for cracks
  that grow at random, the closest relative of the identity used here.
- **An earlier version of this study** looked for fatigue in US stocks ([b81062d](../../tree/b81062d)). The curve had
  nearly the same slope there, 1.54 and 1.46, and none of the bridge tools helped to forecast falls.

## Files

| File in `src/lossfatigue/` | Holds |
|---|---|
| `config.py` | every choice of the study: markets, samples, limits, costs, test levels |
| `data.py` | snapshots of both sources; the cut at the ends of a sample |
| `dates.py` | when each front contract stopped trading |
| `prices.py` | one close a day, returns across rolls, daily limits, volatility, month ends |
| `theory.py` | the life of a random walk, endurance limit |
| `fatigue.py` | Wöhler's curve, Miner's rule, damage with repair, rainflow counting |
| `structures.py` | beam, cable, column and spring |
| `tools.py` | the tools next to volatility in a logistic regression |
| `losses.py` | what follows a loss, alone and next to the trend |
| `books.py` | trend, momentum, carry and long-only books; their design under a loss limit |
| `exits.py` | stops and the price of the exit |
| `stats.py` | block bootstrap, Holm's correction |
| `study.py` | the hypotheses on one sample, from data to verdicts |
| `guard.py` | the holdout and the later years are scored once |
| `after.py` | the questions asked after the scoring |
| `now.py` | stress and expected life today |
| `figures.py`, `cli.py` | figures, the `lossfatigue` command |

119 tests run on simulated markets: planted memory must be found and a random walk must not be mistaken for it, the
damage identity must hold to the last digit, the rainflow count must reproduce the example of ASTM E1049, no tool may
see the future, and nothing outside a sample may be read.

## Usage

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q
lossfatigue data                      # downloads the snapshots into data/ and compares them with results/data.csv
lossfatigue run --sample research     # H1 to H7 on 2001-2019, about three minutes; can be rerun at will
lossfatigue run --sample holdout      # refused: scored already
lossfatigue run --sample paper        # H8 on 1983-2022
lossfatigue after                     # with or against the trend, decade by decade
lossfatigue figures
lossfatigue now --limit 0.10          # stress and expected life of positions in every market today
```

The files of pysystemtrade are pinned to a commit and come out the same for everyone. Yahoo corrects its history now and
then; `lossfatigue data` shows which files differ from those used here.

## References

Abate and Valkó (2004) [10.1002/nme.995](https://doi.org/10.1002/nme.995) · ASTM E1049, Standard practices for cycle
counting in fatigue analysis · Bailey and López de Prado (2015)
[10.21314/JOR.2015.317](https://doi.org/10.21314/jor.2015.317) · Basquin (1910), The exponential law of endurance tests,
Proceedings ASTM 10 · Birnbaum and Saunders (1968) [10.1137/0116052](https://doi.org/10.1137/0116052) · Broadie,
Glasserman and Kou (1997) [10.1111/1467-9965.00035](https://doi.org/10.1111/1467-9965.00035) · Choe and Eom (2009)
[10.1002/fut.20398](https://doi.org/10.1002/fut.20398) · Da, Gurun and Warachka (2014)
[10.1093/rfs/hhu003](https://doi.org/10.1093/rfs/hhu003) · EN 1993-1-9, Eurocode 3: Design of steel structures, Fatigue
· Fan and Zhang (2024) [10.1002/fut.22507](https://doi.org/10.1002/fut.22507) · Grossman and Zhou (1993)
[10.1111/j.1467-9965.1993.tb00044.x](https://doi.org/10.1111/j.1467-9965.1993.tb00044.x) · Hurst, Ooi and Pedersen
(2017) [10.3905/jpm.2017.44.1.015](https://doi.org/10.3905/jpm.2017.44.1.015) · Kaminski and Lo (2014)
[10.1016/j.finmar.2013.07.001](https://doi.org/10.1016/j.finmar.2013.07.001) · Lehoczky (1977)
[10.1214/aop/1176995770](https://doi.org/10.1214/aop/1176995770) · Liu, Zhang, Wang and Sun (2022)
[10.1016/j.ijfatigue.2022.106972](https://doi.org/10.1016/j.ijfatigue.2022.106972) · Lo and Remorov (2017)
[10.1016/j.finmar.2017.02.003](https://doi.org/10.1016/j.finmar.2017.02.003) · Magdon-Ismail, Atiya, Pratap and
Abu-Mostafa (2004) [10.1017/S0021900200014108](https://doi.org/10.1017/s0021900200014108) · Miner (1945)
[10.1115/1.4009458](https://doi.org/10.1115/1.4009458) · Moskowitz, Ooi and Pedersen (2012)
[10.1016/j.jfineco.2011.11.003](https://doi.org/10.1016/j.jfineco.2011.11.003) · Rice (1944)
[10.1002/j.1538-7305.1944.tb00874.x](https://doi.org/10.1002/j.1538-7305.1944.tb00874.x) · Schijve (2003)
[10.1016/S0142-1123(03)00051-3](https://doi.org/10.1016/S0142-1123%2803%2900051-3) · Taylor (1975)
[10.1214/aop/1176996395](https://doi.org/10.1214/aop/1176996395) · Van Hemert et al. (2020)
[10.3905/jpm.2020.1.170](https://doi.org/10.3905/jpm.2020.1.170)
