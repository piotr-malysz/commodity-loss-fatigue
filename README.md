# commodity-loss-fatigue

A bridge breaks under loads that it could carry once. Does a commodity position wear out the same way? Volatility is
the stress, the loss limit is the strength, and the life of a position is the time until it has lost that much. The
tools of the bridge engineer say how long it lasts, and whether its losses heal or feed on themselves.

27 commodity futures. Research sample August 2001 to December 2019. The holdout is the thirty years before it, February
1972 to July 2001; the years from 2020 are an extra check. Both are scored once, after this commit.

| | Hypothesis | It holds if |
|---|---|---|
| H1 | Wöhler: one curve of stress against life, learned on the research sample, tells how many positions break within 21 and 63 sessions | the mean error over ten levels of stress is at most 3 points and smaller than that of a random walk |
| H2 | Miner: positions break before the damage adds up, because losses feed on themselves (main test) | the damage sum at a limit of two monthly volatilities is below 1, one-sided test at 5% |
| H3 | A position that has lost one monthly volatility goes on losing over the next 21 sessions | its return from the next close on is below zero, same test |
| H4 | After a quick loss, made in at most 12 sessions, more than after a slow one | the difference is below zero, same test |
| H5a | Closing such a position for a month pays after costs | the 90% interval of the gain is above zero |
| H5b | The loss says more than the trends of 1, 3 and 12 months | its slope next to them is below zero, one-sided test at 5% |
| H6 | Rainflow counting, damage with repair, beam, cable, column or spring say more about the next failure than volatility | the gain in log loss is above zero, one-sided test at 5% after Holm's correction for seven tools |
| H7 | A book sized with a damage sum of 0.8 reaches a loss limit of 10% about as often as planned, in 5% of the years | in at most 8% of the years, and nearer to 5% than with the formula for a random walk |
| H8 | The published gain of a 5% stop on commodity books is the price at which the exit is booked | at the next close three quarters of it are gone, and books drawn by lot gain as much, within 2 points a year |

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
lossfatigue data
lossfatigue run --sample research
```
