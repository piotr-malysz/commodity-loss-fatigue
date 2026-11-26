import io
import re
import sys
from pathlib import Path

import pandas as pd

src, projekt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
used = set()
for f in ("sp_large.csv", "sp_holdout.csv"):
    used |= set(pd.read_csv(projekt / "dane_rynkowe" / f, usecols=["Name"])["Name"].unique())
print("spółki w A i B:", len(used))

frames = []
for n in (500, 400):
    t = pd.read_html(io.StringIO((src / f"sp{n}.html").read_text(encoding="utf-8")))[0]
    t = t[["Symbol", "Security", "GICS Sector"]].copy()
    t["indeks"] = n
    frames.append(t)
df = pd.concat(frames, ignore_index=True)
df["ticker"] = df["Symbol"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
df["firma"] = df["Security"].astype(str).map(lambda s: re.sub(r"\s*\((Class|class)\s+[A-Z]\)\s*$", "", s).strip())
print("symbole łącznie:", len(df), "| powtórzone symbole:", int(df["ticker"].duplicated().sum()))
df = df.drop_duplicates("ticker")
taken = df.groupby("firma")["ticker"].transform(lambda s: bool(set(s) & used))
multi = df[df.groupby("firma")["ticker"].transform("size") > 1]
print("spółki z kilkoma klasami akcji:\n", multi[["ticker", "Security", "indeks"]].to_string(index=False))
cand = df[~taken & ~df["ticker"].isin(used)].sort_values("ticker").drop_duplicates("firma", keep="first")
cand = cand[["ticker", "indeks", "GICS Sector", "Security"]].rename(columns={"GICS Sector": "sektor", "Security": "nazwa"})
out.parent.mkdir(parents=True, exist_ok=True)
cand.to_csv(out, index=False)
print("kandydaci:", len(cand), cand["indeks"].value_counts().to_dict())
print("symbole z myślnikiem:", cand[cand["ticker"].str.contains("-")]["ticker"].tolist())
print("nietypowe symbole:", cand[~cand["ticker"].str.fullmatch(r"[A-Z]{1,5}(-[A-Z])?")]["ticker"].tolist())
