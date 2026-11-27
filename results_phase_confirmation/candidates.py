import io
import re
import sys
from pathlib import Path

import pandas as pd

src, project, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
used = set()
for f in ("sp_large.csv", "sp_holdout.csv"):
    used |= set(pd.read_csv(project / "market_data" / f, usecols=["Name"])["Name"].unique())
print("stocks in A and B:", len(used))

frames = []
for n in (500, 400):
    t = pd.read_html(io.StringIO((src / f"sp{n}.html").read_text(encoding="utf-8")))[0]
    t = t[["Symbol", "Security", "GICS Sector"]].copy()
    t["index"] = n
    frames.append(t)
df = pd.concat(frames, ignore_index=True)
df["ticker"] = df["Symbol"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
df["company"] = df["Security"].astype(str).map(lambda s: re.sub(r"\s*\((Class|class)\s+[A-Z]\)\s*$", "", s).strip())
print("symbols in total:", len(df), "| duplicated symbols:", int(df["ticker"].duplicated().sum()))
df = df.drop_duplicates("ticker")
taken = df.groupby("company")["ticker"].transform(lambda s: bool(set(s) & used))
multi = df[df.groupby("company")["ticker"].transform("size") > 1]
print("companies with several share classes:\n", multi[["ticker", "Security", "index"]].to_string(index=False))
cand = df[~taken & ~df["ticker"].isin(used)].sort_values("ticker").drop_duplicates("company", keep="first")
cand = cand[["ticker", "index", "GICS Sector", "Security"]].rename(columns={"GICS Sector": "sector", "Security": "name"})
out.parent.mkdir(parents=True, exist_ok=True)
cand.to_csv(out, index=False)
print("candidates:", len(cand), cand["index"].value_counts().to_dict())
print("symbols with a hyphen:", cand[cand["ticker"].str.contains("-")]["ticker"].tolist())
print("unusual symbols:", cand[~cand["ticker"].str.fullmatch(r"[A-Z]{1,5}(-[A-Z])?")]["ticker"].tolist())
