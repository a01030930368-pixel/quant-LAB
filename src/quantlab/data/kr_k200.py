"""Likely KOSPI 200 additions at the June review, estimated from the exchange's daily snapshots (D-051).

The exchange picks KOSPI 200 members in June by their average market value over the year to the end of
April (with sector and buffer rules not modelled here). The app's KRX data has no member history, so a
likely addition is estimated from that ranking alone:

    each year Y, KOSPI common stocks (kr_stocks.common) are ranked by their average market value over
    the sessions from May 1 of Y-1 to April 30 of Y (at least MIN_DAYS sessions with a value);
    a candidate ranks within MAX_RANK in Y and was ranked, but beyond PREV_RANK, in Y-1
    (a stock without a rank in Y-1, such as a new listing that may already have joined, is left out).

Events (EVENT_COLUMNS of quantlab.data.dart_open):
    `k200_entry` on the first session of May of Y, one per candidate, value = its rank in Y;
    `k200_exit` on the last session before the second Thursday of June of Y (symbol: the benchmark),
    so a rule that sells on it fills at that Thursday's open, the day index funds buy at the close.
"""

from __future__ import annotations

import pandas as pd

from quantlab.data import kr_stocks

MIN_DAYS = 60       # sessions with a market value in a ranking year (the data starts in January 2010)
MAX_RANK = 200      # candidates kept in the events; the rule's max_rank (160) chooses among them
PREV_RANK = 200     # rank in the previous year must be beyond this
ENTRY, EXIT = "k200_entry", "k200_exit"
BENCHMARK = "069500"


def second_thursday(year: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=6, day=1)
    return first + pd.Timedelta(days=(3 - first.weekday()) % 7 + 7)


def ranks(snaps: pd.DataFrame, year: int) -> pd.Series:
    """Rank (1 = largest) of KOSPI common stocks by average market value, May Y-1 to April Y."""
    lo, hi = pd.Timestamp(year=year - 1, month=5, day=1), pd.Timestamp(year=year, month=4, day=30)
    d = snaps[(snaps["market"] == "KOSPI") & (snaps["date"] >= lo) & (snaps["date"] <= hi) & (snaps["mktcap"] > 0)]
    d = d[kr_stocks.common(d["code"], d["name"])]
    g = d.groupby("code")["mktcap"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_DAYS].sort_values("mean", ascending=False, kind="stable")
    return pd.Series(range(1, len(g) + 1), index=g.index, name="rank")


def events(snaps: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    cols = ["known", "symbol", "kind", "value", "officer", "director", "owner"]
    counts: dict = {"years": [], "candidates": {}}
    rows = []
    if not len(snaps):
        return pd.DataFrame(columns=cols), counts
    first, last = snaps["date"].min().year, snaps["date"].max().year
    prev = ranks(snaps, first)
    for year in range(first + 1, last + 1):
        now = ranks(snaps, year)
        may = sessions[(sessions >= pd.Timestamp(year=year, month=5, day=1)) & (sessions.month == 5) & (sessions.year == year)]
        thu = second_thursday(year)
        before = sessions[sessions < thu]
        if len(may) and len(prev) and len(before) and before[-1] > may[0] and (sessions >= thu).any():
            was = prev.reindex(now.index)
            cand = now[(now <= MAX_RANK) & was.notna() & (was > PREV_RANK)]
            counts["years"].append(year)
            counts["candidates"][str(year)] = {c: int(r) for c, r in cand.items()}
            rows += [(may[0], c, ENTRY, float(r)) for c, r in cand.items()]
            rows.append((before[-1], BENCHMARK, EXIT, 0.0))
        prev = now
    ev = pd.DataFrame(rows, columns=["known", "symbol", "kind", "value"])
    ev = ev.assign(officer=False, director=False, owner="exchange")[cols]
    ev["known"] = pd.to_datetime(ev["known"])
    counts["entries"] = int((ev["kind"] == ENTRY).sum())
    counts["first_year"] = counts["years"][0] if counts["years"] else None
    return ev.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True), counts
