# commodity-loss-fatigue

A bridge breaks under loads that it could carry once. Do commodity positions wear out the same way? Volatility is the
stress, the loss limit is the strength, and the life of a position is the time until it has lost that much.

**Answer: yes. Losses feed on themselves.** One Wöhler curve of stress against life holds for 27 markets over fifty
years. Miner's rule shows the memory: without it the damage that a position takes until it breaks would add up to 1, and
in every decade since 1972 it added up to less. So do not add to a loser, close one that stands against the trend, and
run a book at less volatility than the textbook formula allows. A stop on a momentum or carry book adds nothing: the 8
points a year that have been published for it appear only if the exit is booked at the stop itself.

27 commodity futures. Research sample August 2001 to December 2019; holdout February 1972 to July 2001, scored once,
after the tests had been committed; 2020 to March 2024 as an extra check, scored once as well.

## Key results

| Claim | Research sample | Holdout | From 2020 | Holds? |
|---|---|---|---|---|
| **Wöhler: one curve tells how many positions break** within 21 and 63 sessions, mean error in points | 0.7 and 1.0 | **1.6 and 1.0**, random walk 3.4 and 4.7 | 1.6 and 2.0 | yes |
| **Miner: positions break before the damage adds up**, damage sum at failure, 1 without memory | 0.95 (0.92 to 0.98) | **0.90** (0.88 to 0.93) | 0.90 (0.83 to 0.98) | yes |
| **A position that has lost a month's volatility goes on losing** over the next month | -29 bp (-49 to -8) | **-54 bp** (-75 to -35) | -19 bp (-53 to 16) | yes, not proven from 2020 |
| **Closing it for that month pays** after costs | +22 bp (1 to 42) | **+46 bp** (27 to 67) | +12 bp (-22 to 46) | yes, not proven from 2020 |
| **Quick losses are worse than slow ones** | -39 bp (-74 to -3) | **+13 bp** (-20 to 46) | +75 bp (15 to 133) | no |
| **Natural frequency: markets that swing slowly break more positions** than their volatility says, gain in log loss | +0.4% (0.2 to 0.7) | **+0.8%** (0.6 to 1.0) | +0.2% (-0.4 to 0.8) | yes, not proven from 2020 |
| **A book sized with a damage sum of 0.8 keeps to its plan**, to lose 10% from the top in 5% of the years | 4.7%, textbook formula 8.6% | **5.9%**, formula 10.4% | 6.0%, formula 8.5% | yes |

*bp: of a position held at 10% volatility a year. In brackets 90% intervals.*

- **What a stop really adds.** [Fan and Zhang (2024)](https://doi.org/10.1002/fut.22507) report 8.7 points a year more
  for momentum and 8.5 for carry with a trailing stop of 5%. On nearly the same years, 1983 to 2022, the gain here is
  8.2 and 8.1 points if the exit is booked at the stop, and 0.0 and 0.1 at the next close. Books whose positions are
  drawn by lot gain 8.8 at the stop.
- **Which loser to close.** One that stood against the trend of the past year lost another 86 bp in the next month in
  the holdout, 44 in the research sample and 47 from 2020; closing it paid 78, 37 and 41 bp after costs. Closing one
  that stood with the trend paid nothing. This was asked after the scoring.
- **How much volatility.** For a loss limit of 10%, a Sharpe ratio of 0.5 and a chance of 5% a year, a book may carry
  5.0%, not 5.7%. At 10% volatility half of the books are gone after little more than a year.
- **The effect has shrunk.** The month after a loss cost 127 bp in the 1970s and 15 bp in the 2010s, and taken alone the
  years since 2010 prove nothing about it. On the front contracts of a second source the damage sum is the same, 0.95
  and 0.90, but the month after a loss costs only 13 and 11 bp.
- **The rest of the toolbox.** Euler's load, the rainflow range of Eurocode 3 and damage with repair helped in the
  holdout but not in the research sample; big rainflow cycles, the beam and the cable helped in neither.

![Wöhler curve of commodity positions](figures/woehler.png)

*Dots: the median life of positions in one market with one loss limit. Arrows: more than half of the positions still
stood after 252 sessions. Band: the middle half of all lives by the fitted curve.*

![Miner's sum](figures/miner.png)

*Orange: years that were scored once. Grey: where the sum lies in 9 of 10 histories with random signs.*

![What a position earned after a loss](figures/after_loss.png)

![What a stop adds, by the price of the exit](figures/exits.png)

## How it was done

- **Data:** prices of 27 futures contract by contract from the public files of
  [pysystemtrade](https://github.com/robcarver17/pysystemtrade), 1970 to March 2024; front contracts from Yahoo Finance
  as a second source, 2000 to December 2026. Nobody can sell at a close that is locked at the daily limit, so such
  closes are skipped.
- **Specimens:** every market, long and short, whatever a manager might think of it. Stress is the volatility known
  before the position is opened.
- **Miner's rule** is used as an exact identity: the squared loss of a position equals the damage of its daily moves
  plus what a holder would have paid for adding to it in proportion to the loss.
- **Tests:** a block bootstrap by the year, histories with random signs as a placebo, and code that refuses to score the
  holdout twice.

## Reproduce

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
lossfatigue data                      # downloads the prices and compares their hashes with results/data.csv
lossfatigue run --sample research     # about three minutes
lossfatigue figures
lossfatigue now                       # stress and expected life of positions in every market today
```

`lossfatigue run --sample holdout` is refused: the sample has been scored.

## More

- [DETAILS.md](DETAILS.md): the tools and their formulas, hypotheses, every result, what it means for a portfolio
  manager, limitations, literature
- [results/](results/README.md): all tables; `verdicts.csv` in each sample holds the tests above

## Data and licence

Prices are downloaded at run time and not redistributed. Code: MIT. Not investment advice.
