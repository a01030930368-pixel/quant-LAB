"""Institutions' quarterly holdings (Form 13F) from the SEC's "Form 13F Data Sets", and CUSIP -> ticker
from the SEC's "Fails-to-Deliver Data" (both free, no key; D-049).

    https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
      one zip per filing quarter, 2013q2_form13f.zip .. 2023q4_form13f.zip, then three-month ranges
      (01jan2024-29feb2024_form13f.zip, 01mar2024-31may2024 ..); tab-separated UTF-8 tables:
        SUBMISSION  ACCESSION_NUMBER, FILING_DATE, SUBMISSIONTYPE (13F-HR, 13F-HR/A, 13F-NT ..), CIK,
                    PERIODOFREPORT
        COVERPAGE   ACCESSION_NUMBER, REPORTTYPE (holdings report, notice, combination report),
                    FILINGMANAGER_NAME
        INFOTABLE   ACCESSION_NUMBER, CUSIP, VALUE (thousands of dollars before 2023-01-03, dollars
                    after; only shares within one report are compared here), SSHPRNAMTTYPE (SH / PRN),
                    PUTCALL
      dates DD-MON-YYYY.
    https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
      cnsfailsYYYYMMa.zip / ..b.zip (half months), pipe-delimited: SETTLEMENT DATE (YYYYMMDD) | CUSIP |
      SYMBOL | QUANTITY (FAILS) | DESCRIPTION | PRICE. Most listed stocks appear every few weeks, so the
      files tell which ticker a CUSIP traded under at a time.

Both pages are read for their file links (the SEC keeps files under several folders). Each zip is parsed
right after download into a small table and the zip is deleted (the 13F zips are 35-100 MB each), so the
stored inputs are the parsed tables; their hashes go into the dataset version.

Kept per original holdings report (13F-HR, not amendments, not notices): manager CIK and name, filing
date, period, number of stock positions (shares, no options) and the largest one's CUSIP and share of
the report's value. Event (`top_events`): for each quarter, the first session after the filing deadline
(45 days after the quarter ends, moved to the next session), `f13_top` per index stock with value = the
number of managers with 20-100 positions whose largest position it is (reports filed by the deadline).
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import sec_insider

PAGES = {"13f": "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets",
         "ftd": "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"}
FILE_13F = re.compile(r"(?:(\d{4})q([1-4])|(\d{2}[a-z]{3}\d{4})-(\d{2}[a-z]{3}\d{4}))_form13f(?:_\d+)?\.zip$", re.IGNORECASE)
FILE_FTD = re.compile(r"cnsfails(\d{6})([ab])(?:_\d+)?\.zip$", re.IGNORECASE)
FIRST_FTD_MONTH = "201301"
PARSE_VERSION = 1
PAUSE_SECONDS = 0.3
DEADLINE_DAYS = 45
MIN_POSITIONS, MAX_POSITIONS = 20, 100
SYMBOL_LOOKBACK_DAYS = 365
KIND = "f13_top"


def store_dir(root: str | Path) -> Path:
    return Path(root) / "data" / "bulk" / "sec-13f"


def _links(http, headers: dict, page: str, pattern: re.Pattern, timeout: float) -> dict[str, str]:
    resp = http.get(page, headers=headers, timeout=timeout)
    time.sleep(PAUSE_SECONDS)
    if resp.status_code != 200:
        raise RuntimeError(f"SEC {page}: HTTP {resp.status_code}")
    text = resp.text if hasattr(resp, "text") else resp.content.decode("utf-8", errors="replace")
    out: dict[str, str] = {}
    for href in re.findall(r'href="([^"]+\.zip)"', text, flags=re.IGNORECASE):
        name = href.rsplit("/", 1)[-1]
        if not pattern.search(name):
            continue
        url = href if href.startswith("http") else "https://www.sec.gov" + (href if href.startswith("/") else "/" + href)
        out.setdefault(_key(name, pattern), url)
    return out


def _key(name: str, pattern: re.Pattern) -> str:
    m = pattern.search(name)
    if pattern is FILE_FTD:
        return f"{m.group(1)}{m.group(2).lower()}"
    return f"{m.group(1)}q{m.group(2)}" if m.group(1) else f"{m.group(3).lower()}-{m.group(4).lower()}"


def wanted(kind: str, key: str) -> bool:
    if kind == "ftd":
        return key[:6] >= FIRST_FTD_MONTH
    return not key[:4].isdigit() or key >= "2013q2"


def records(root: str | Path, kind: str) -> dict[str, dict]:
    out = {}
    for p in sorted((store_dir(root) / kind).glob("*.meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("parse_version") == PARSE_VERSION:
            out[m["key"]] = m
    return out


def download(root: str | Path, email: str, session=None, say=None, timeout: float = 300.0) -> dict:
    """Fetch and parse the 13F and fails-to-deliver files not stored yet. Returns {"fetched": {kind: n}}."""
    import requests

    say = say or (lambda s: None)
    http = session or requests
    headers = {"User-Agent": sec_insider.user_agent(email), "Accept-Encoding": "gzip, deflate"}
    fetched = {}
    for kind, pattern in (("13f", FILE_13F), ("ftd", FILE_FTD)):
        d = store_dir(root) / kind
        d.mkdir(parents=True, exist_ok=True)
        have = records(root, kind)
        links = _links(http, headers, PAGES[kind], pattern, timeout)
        todo = sorted(k for k in links if wanted(kind, k) and k not in have)
        what = "13F 보유 종목" if kind == "13f" else "종목 코드 대응표(FTD)"
        for i, key in enumerate(todo):
            say(f"SEC {what} 받는 중: {key} ({i + 1}/{len(todo)})")
            url = links[key]
            resp = http.get(url, headers=headers, timeout=timeout, stream=True)
            time.sleep(PAUSE_SECONDS)
            if resp.status_code != 200:
                raise RuntimeError(f"SEC {key}: HTTP {resp.status_code} ({url})")
            raw = d / f"{key}.zip.part"
            with open(raw, "wb") as f:
                f.writelines(resp.iter_content(1 << 20))
            if not zipfile.is_zipfile(raw):
                raw.unlink()
                raise RuntimeError(f"SEC {key}: 받은 파일이 zip이 아닙니다 (차단 페이지일 수 있음)")
            sha = file_sha256(raw)
            table = parse_13f(raw) if kind == "13f" else parse_ftd(raw)
            out = d / f"{key}.v{PARSE_VERSION}.parquet"
            table.to_parquet(out, index=False)
            meta = {"key": key, "url": url, "raw_sha256": sha, "bytes": raw.stat().st_size, "rows": len(table),
                    "fetched_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
                    "parse_version": PARSE_VERSION, "path": str(out), "sha256": file_sha256(out)}
            raw.unlink()
            (d / f"{key}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        fetched[kind] = len(todo)
    return {"fetched": fetched}


# --- parsing --------------------------------------------------------------------------------
def _member(z: zipfile.ZipFile, stem: str) -> str:
    names = [n for n in z.namelist() if Path(n).stem.upper() == stem and n.lower().endswith((".tsv", ".txt"))]
    if not names:
        raise ValueError(f"{stem} table missing from {z.filename}")
    return names[0]


def parse_13f(path: str | Path) -> pd.DataFrame:
    """One row per original holdings report: accession, cik, manager, filed, period, positions,
    top_cusip, top_share."""
    with zipfile.ZipFile(path) as z:
        sub = sec_insider._table(z, "SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK",
                                                   "PERIODOFREPORT"])
        cov = sec_insider._table(z, "COVERPAGE", ["ACCESSION_NUMBER", "REPORTTYPE", "FILINGMANAGER_NAME"])
        sub = sub[sub["SUBMISSIONTYPE"].str.strip().str.upper() == "13F-HR"]
        cov = cov[~cov["REPORTTYPE"].str.upper().str.contains("NOTICE")]
        sub = sub.merge(cov, on="ACCESSION_NUMBER")
        keep = set(sub["ACCESSION_NUMBER"])
        parts = []
        with z.open(_member(z, "INFOTABLE")) as fh:
            reader = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), sep="\t", dtype=str,
                                 quoting=csv.QUOTE_NONE, keep_default_na=False, on_bad_lines="skip",
                                 chunksize=500_000)
            for chunk in reader:
                chunk.columns = [c.strip().upper() for c in chunk.columns]
                c = chunk[chunk["ACCESSION_NUMBER"].isin(keep)
                          & (chunk["SSHPRNAMTTYPE"].str.strip().str.upper() == "SH")
                          & (chunk["PUTCALL"].str.strip() == "")]
                v = pd.to_numeric(c["VALUE"].str.replace(",", ""), errors="coerce")
                c = pd.DataFrame({"acc": c["ACCESSION_NUMBER"], "cusip": c["CUSIP"].str.strip().str.upper().str[:9],
                                  "value": v})
                c = c[(c["value"] > 0) & (c["cusip"].str.len() == 9)]
                parts.append(c.groupby(["acc", "cusip"], as_index=False)["value"].sum())
    cols = ["accession", "cik", "manager", "filed", "period", "positions", "top_cusip", "top_share"]
    if not parts:
        return pd.DataFrame(columns=cols)
    h = pd.concat(parts).groupby(["acc", "cusip"], as_index=False)["value"].sum()
    h = h.sort_values(["acc", "value", "cusip"], ascending=[True, False, True])
    per = h.groupby("acc").agg(positions=("cusip", "size"), total=("value", "sum"))
    top = h.drop_duplicates("acc").set_index("acc")
    per["top_cusip"] = top["cusip"]
    per["top_share"] = top["value"] / per["total"]
    s = sub.set_index("ACCESSION_NUMBER").loc[per.index]
    out = pd.DataFrame({"accession": per.index, "cik": s["CIK"].str.strip().str.lstrip("0").to_numpy(),
                        "manager": s["FILINGMANAGER_NAME"].str.strip().to_numpy(),
                        "filed": sec_insider.parse_date(s["FILING_DATE"]).to_numpy(),
                        "period": sec_insider.parse_date(s["PERIODOFREPORT"]).to_numpy(),
                        "positions": per["positions"].astype(int).to_numpy(),
                        "top_cusip": per["top_cusip"].to_numpy(), "top_share": per["top_share"].to_numpy()})
    return out.dropna(subset=["filed", "period"]).reset_index(drop=True)


def parse_ftd(path: str | Path) -> pd.DataFrame:
    """Distinct (cusip, symbol) with the first and last settlement date of the file."""
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            text = z.read(name).decode("latin-1")
            for line in text.splitlines():
                f = line.split("|")
                if len(f) < 3 or not f[0].strip().isdigit():
                    continue
                rows.append((f[0].strip(), f[1].strip().upper(), f[2].strip().upper()))
    df = pd.DataFrame(rows, columns=["date", "cusip", "symbol"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[(df["cusip"].str.len() == 9) & (df["symbol"] != "")]
    return (df.groupby(["cusip", "symbol"]).agg(first=("date", "min"), last=("date", "max")).reset_index()
            if len(df) else pd.DataFrame(columns=["cusip", "symbol", "first", "last"]))


def _load(meta: dict) -> pd.DataFrame:
    p = Path(meta["path"])
    if file_sha256(p) != meta["sha256"]:
        raise ValueError(f"SEC 13F 정리 파일이 바뀌었습니다: {p}")
    return pd.read_parquet(p)


def inputs(root: str | Path) -> dict:
    return {"parse": PARSE_VERSION,
            "13f": {k: m["sha256"] for k, m in sorted(records(root, "13f").items())},
            "ftd": {k: m["sha256"] for k, m in sorted(records(root, "ftd").items())}}


def input_hash(root: str | Path) -> str:
    return stable_hash(inputs(root))


# --- events ---------------------------------------------------------------------------------
def quarter_dates(periods, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """period -> (deadline: the first session on or after period + 45 days, known: the session after)."""
    out = []
    cal = sessions.to_numpy(dtype="datetime64[ns]")
    for p in sorted(set(pd.to_datetime(list(periods)))):
        due = np.datetime64(p + pd.Timedelta(days=DEADLINE_DAYS), "ns")
        i = int(np.searchsorted(cal, due, side="left"))
        if i + 1 >= len(cal):
            continue
        out.append((p, pd.Timestamp(cal[i]), pd.Timestamp(cal[i + 1])))
    return pd.DataFrame(out, columns=["period", "deadline", "known"])


def top_events(root: str | Path, sessions: pd.DatetimeIndex, ranges: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """`f13_top` events for the price data's tickers (`ranges`: ticker, first, last) and counts."""
    recs13, recsftd = records(root, "13f"), records(root, "ftd")
    counts: dict = {"files_13f": len(recs13), "files_ftd": len(recsftd), "reports": 0, "on_time": 0,
                    "managers_20_100": 0, "mapped": 0, "unmapped": 0, "quarters": 0,
                    "first_period": None, "last_period": None}
    cols = ["known", "symbol", "kind", "value"]
    if not recs13 or not recsftd:
        return pd.DataFrame(columns=cols), counts
    rep = pd.concat([_load(m) for _, m in sorted(recs13.items())], ignore_index=True)
    rep = rep.drop_duplicates("accession")
    rep["period"] = pd.to_datetime(rep["period"]) + pd.offsets.MonthEnd(0)   # quarter ends, whatever the day
    counts["reports"] = len(rep)
    q = quarter_dates(rep["period"].unique(), sessions)
    rep = rep.merge(q, on="period")
    rep = rep[pd.to_datetime(rep["filed"]) <= rep["deadline"]]
    counts["on_time"] = len(rep)
    rep = rep.sort_values(["cik", "period", "filed", "accession"]).drop_duplicates(["cik", "period"], keep="last")
    rep = rep[(rep["positions"] >= MIN_POSITIONS) & (rep["positions"] <= MAX_POSITIONS)]
    counts["managers_20_100"] = len(rep)
    if not len(rep):
        return pd.DataFrame(columns=cols), counts
    counts["first_period"] = f"{rep['period'].min():%Y-%m-%d}"
    counts["last_period"] = f"{rep['period'].max():%Y-%m-%d}"
    ftd = pd.concat([_load(m) for _, m in sorted(recsftd.items())], ignore_index=True)
    ftd = ftd.groupby(["cusip", "symbol"]).agg(first=("first", "min"), last=("last", "max")).reset_index()
    ftd["symbol"] = sec_insider.norm_symbol(ftd["symbol"])
    # CUSIP -> symbol at the report: traded under it within a year before the deadline, latest first
    j = rep[["accession", "top_cusip", "period", "deadline", "known"]].merge(
        ftd, left_on="top_cusip", right_on="cusip", how="left")
    ok = (j["first"] <= j["deadline"]) & (j["last"] >= j["period"] - pd.Timedelta(days=SYMBOL_LOOKBACK_DAYS))
    j = j[ok].sort_values(["accession", "last", "symbol"], ascending=[True, False, True]).drop_duplicates("accession")
    # symbol -> the price data's ticker with prices on the event day
    r = ranges.assign(base=ranges["ticker"].map(sec_insider.ticker_base))
    j = j.merge(r, left_on="symbol", right_on="base", suffixes=("", "_t"))
    j = j[(j["first_t"] <= j["known"]) & (j["last_t"] >= j["known"] - pd.Timedelta(days=5))]
    j = j.sort_values(["accession", "ticker"]).drop_duplicates("accession")
    counts["mapped"] = len(j)
    counts["unmapped"] = int(len(rep) - len(j))
    counts["quarters"] = int(rep["period"].nunique())
    ev = j.groupby(["known", "ticker"]).size().rename("value").reset_index().rename(columns={"ticker": "symbol"})
    ev["kind"] = KIND
    ev["value"] = ev["value"].astype(float)
    return ev[cols].sort_values(["known", "symbol"], kind="stable").reset_index(drop=True), counts
