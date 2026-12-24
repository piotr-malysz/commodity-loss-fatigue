# Results

Written by `lossfatigue run` and `lossfatigue after`; read with [DETAILS.md](../DETAILS.md).

| Folder or file | Contents |
|---|---|
| `research/` | August 2001 to December 2019, can be rerun |
| `holdout/` | February 1972 to July 2001, scored once on 24 December 2026 |
| `later/` | January 2020 to March 2024, scored once on the same day |
| `research/yahoo/`, `later/yahoo/` | the same tests on the front contracts of Yahoo Finance, the second one to December 2026 |
| `paper/` | H8 on January 1983 to September 2022, the years of Fan and Zhang (2024) |
| `after/` | questions asked after the scoring, for all samples and both sources; descriptive |
| `.scored_holdout`, `.scored_later` | the commit and the time of each run |
| `data.csv` | every snapshot: source, first and last day, rows, SHA-256 |

## In each sample folder

| File | Contents |
|---|---|
| `verdicts.csv` | H1 to H7: estimate, 90% interval, p-value, p-value from histories with random signs, what it is compared with, and whether the hypothesis holds |
| `coverage.csv` | markets: first month, months and sessions in the sample, share of closes at the daily limit, volatility |
| `stress.csv` | H1: share of positions that broke within 21 and 63 sessions by ten levels of stress, against the curve and a random walk |
| `markets.csv` | the median life in every market with loss limits of 5, 10 and 20%; empty where more than half ran out |
| `curve.csv` | Wöhler's curve fitted on this sample; the other samples are judged by the one in `research/` |
| `miner.csv` | H2: damage sum at failure by the depth of the limit, without and with the drift of the markets, by side, and what holding more in proportion to a loss costs, in % of the squared loss |
| `miner_by.csv` | the damage sum by sector and by decade |
| `after_loss.csv` | H3 to H5: the weeks after a loss, by pace, sector, side, size of the loss and number of sessions, in basis points at 10% volatility |
| `after_loss_path.csv` | the same session by session |
| `tools.csv` | H6: gain in log loss of each tool, in %, on average and for both tasks; `p_holm` allows for seven tools |
| `swing.csv` | how many positions broke in slow, normal and fast markets, against what volatility says |
| `books.csv` | the four books as they ran: Sharpe ratio, tails, worst fall |
| `book_design.csv` | H7: years with a fall of 10% for different allowed damage sums, with memory and with shuffled days |
| `book_design_intervals.csv` | 90% intervals of the average over the books |
| `book_lives.csv` | years until half of the books have lost 10%, by volatility |
| `book_policies.csv` | constant volatility against volatility that is cut after a loss, at the same chance to reach the limit |
| `exits.csv` | what a trailing stop adds to momentum, carry and books drawn by lot, by the price of the exit |
| `robustness.csv` | H2 to H5a with closes at the daily limit, on the second source and without one sector at a time |
| `tool_models.csv`, `tool_cuts.csv` | research only: the models and the cuts with which the other samples were scored |
| `power.csv` | research only: the chance of each test to pass on the other samples |
| `both_samples.csv` | holdout only: the two samples side by side, the size of the change and their average |

In `after/`: `by_trend.csv` and `paths.csv` split the weeks after a loss by where the position stood to the trend,
`by_years.csv` goes decade by decade, `averaging_down.csv` holds the cost of doubling up on the way to the limit.

Markets are named by their futures: CL WTI crude oil, BZ Brent crude oil, HO heating oil, RB gasoline, GO gasoil, NG
natural gas, GC gold, SI silver, HG copper, PL platinum, PA palladium, ZC corn, ZW Chicago wheat, KE Kansas wheat, ZS
soybeans, ZM soybean meal, ZL soybean oil, ZO oats, ZR rough rice, SB sugar, CC cocoa, KC coffee, CT cotton, OJ orange
juice, LE live cattle, GF feeder cattle, HE lean hogs, DC milk.
