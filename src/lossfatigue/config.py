"""Markets, samples and every choice of the study."""
from dataclasses import dataclass
from pathlib import Path

DATA, RESULTS, FIGURES = Path("data"), Path("results"), Path("figures")

EVERY_MONTH = "FGHJKMNQUVXZ"


@dataclass(frozen=True)
class Market:
    name: str
    sector: str
    file: str | None                # prices contract by contract, from 1970 at the earliest
    ticker: str | None = None       # Yahoo's front contract
    months: str = ""                # delivery months of that contract


MARKETS = {
    "CL": Market("WTI crude oil", "energy", "CRUDE_W", "CL=F", EVERY_MONTH),
    "BZ": Market("Brent crude oil", "energy", "BRENT_W"),
    "HO": Market("heating oil", "energy", "HEATOIL", "HO=F", EVERY_MONTH),
    "RB": Market("gasoline", "energy", "GASOILINE", "RB=F", EVERY_MONTH),
    "GO": Market("gasoil", "energy", "GASOIL"),
    "NG": Market("natural gas", "energy", "GAS_US", "NG=F", EVERY_MONTH),
    "GC": Market("gold", "metals", "GOLD", "GC=F", "GJMQVZ"),
    "SI": Market("silver", "metals", "SILVER", "SI=F", "HKNUZ"),
    "HG": Market("copper", "metals", "COPPER", "HG=F", EVERY_MONTH),
    "PL": Market("platinum", "metals", "PLAT", "PL=F", "FJNV"),
    "PA": Market("palladium", "metals", "PALLAD", "PA=F", "HMUZ"),
    "ZC": Market("corn", "grains", "CORN", "ZC=F", "HKNUZ"),
    "ZW": Market("Chicago wheat", "grains", "WHEAT", "ZW=F", "HKNUZ"),
    "KE": Market("Kansas wheat", "grains", "REDWHEAT", "KE=F", "HKNUZ"),
    "ZS": Market("soybeans", "grains", "SOYBEAN", "ZS=F", "FHKNQUX"),
    "ZM": Market("soybean meal", "grains", "SOYMEAL", "ZM=F", "FHKNQUVZ"),
    "ZL": Market("soybean oil", "grains", "SOYOIL", "ZL=F", "FHKNQUVZ"),
    "ZO": Market("oats", "grains", "OATIES"),
    "ZR": Market("rough rice", "grains", "RICE"),
    "SB": Market("sugar", "softs", "SUGAR11", "SB=F", "HKNV"),
    "CC": Market("cocoa", "softs", "COCOA"),
    "KC": Market("coffee", "softs", None, "KC=F", "HKNUZ"),
    "CT": Market("cotton", "softs", "COTTON2", "CT=F", "HKNVZ"),
    "OJ": Market("orange juice", "softs", "OJ"),
    "LE": Market("live cattle", "livestock", "LIVECOW", "LE=F", "GJMQVZ"),
    "GF": Market("feeder cattle", "livestock", "FEEDCOW", "GF=F", "FHJKQUVX"),
    "HE": Market("lean hogs", "livestock", "LEANHOG", "HE=F", "GJKMNQVZ"),
    "DC": Market("milk", "livestock", "MILK"),
}
BY_CONTRACT = [m for m, x in MARKETS.items() if x.file]
AT_YAHOO = [m for m, x in MARKETS.items() if x.ticker]
SECTORS = list(dict.fromkeys(x.sector for x in MARKETS.values()))


@dataclass(frozen=True)
class Sample:
    start: str          # positions are opened from here on
    end: str
    run_up: str         # prices are read from here, for volatility and signals


SAMPLES = {
    "research": Sample("2001-08-01", "2019-12-31", "2000-01-01"),
    "holdout": Sample("1972-02-01", "2001-07-31", "1970-01-01"),
    "later": Sample("2020-01-01", "2024-03-28", "2018-06-01"),
}
SCORE_ONCE = ("holdout", "later")
YAHOO_FROM, YAHOO_TO = "2000-06-01", "2026-12-23"
FRONT = {
    "research": Sample("2001-08-01", "2019-12-31", YAHOO_FROM),
    "later": Sample("2020-01-01", YAHOO_TO, "2018-06-01"),
}
PAPER = Sample("1983-01-01", "2022-09-30", "1981-06-01")        # the years of Fan and Zhang (2024)

# Prices
AFTERNOON = 15                      # a day with prices from 15:00 on is closed at the last of them
HALF_YEAR, REPEATED = 125, 4        # a daily limit: the largest move of the half years around it, at least 4 times
HALFLIFE = 60                       # sessions, volatility
YEAR, MONTH = 252, 21               # sessions
SEEN, UNCHANGED = 45, 0.20          # of the last 61 sessions: prices at least, unchanged prices at most
MIN_MARKETS = 8

# Fatigue
DEPTHS, MAIN_DEPTH = (1.0, 1.5, 2.0, 3.0), 2.0      # loss limits of a position, in monthly volatilities
LIMITS = (0.05, 0.10, 0.20)                         # and in per cent, for Wöhler's curve
RUN_OUT = 252                                       # sessions after which a position counts as unbroken
HORIZONS = (21, 63)
CLOSE_ENOUGH = 3.0                                  # pp, how far the curve may be from what happened
TASKS = {"5% in a month": (0.05, 21), "10% in a quarter": (0.10, 63)}

# After a loss
LOSS = 1.0                          # monthly volatilities, from the price at which the position was opened
PAUSE = 21                          # sessions out of the market
QUICK = 12                          # sessions; a loss made within them is quick
COST_BP = {"energy": 6.0, "metals": 6.0, "grains": 8.0, "softs": 10.0, "livestock": 8.0}      # of the value, one trade

# Books
TARGET = 0.10                       # volatility a year
BOOK_LIMIT = 0.10                   # loss from the highest value at which a book is closed
BOOK_VOLS = (0.05, 0.06, 0.075, 0.10, 0.125, 0.15, 0.20)
PLANNED, TOLERATED = 0.05, 0.08     # chance to reach the limit within a year: planned, and still accepted
ALLOWED_SUMS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
ALLOWED_SUM = 0.8                   # the one that brings the four books of the research sample nearest to the plan
SHARPE = 0.5
PATH_BLOCK, PATHS = 63, 20000       # sessions in a block of a simulated year, number of years

# Exit price
STOPS = (0.05, 0.10, 0.20)
VANISHES = 0.75                     # share of the gain that has to go with the price of the exit
NEAR = 2.0                          # pp a year, how far books drawn by lot may be from the gain of a strategy
PUBLISHED = {("momentum", 0.05): 8.7, ("momentum", 0.10): 3.4, ("momentum", 0.20): 0.4,
             ("carry", 0.05): 8.5, ("carry", 0.10): 2.9, ("carry", 0.20): 0.5}      # pp a year, their table 3
RANDOM_BOOKS = 200

# Tests
LEVEL = 0.05
BLOCK, DRAWS, SEED = 12, 5000, 1    # months in a bootstrap block
SCRAMBLED = 200                     # histories with random signs, in which nothing can be remembered
MARKET_MONTHS = {"holdout": 6940, "later": 1374}        # counted before any return of these years was looked at
