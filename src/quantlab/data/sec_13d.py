"""Activist funds' first Schedule 13D on a company, from the SEC's EDGAR quarterly filing index (free, no
key; D-050).

    https://www.sec.gov/Archives/edgar/full-index/YYYY/QTRn/master.gz   (master.idx when no .gz)
      a few header lines, a dashed line, then one line per filing and company it names, pipe-delimited:
        CIK|Company Name|Form Type|Date Filed|Filename
      Date Filed is YYYY-MM-DD (YYYYMMDD in some old files); Filename is edgar/data/<cik>/<accession>.txt.
      A Schedule 13D is listed under every company it names: the subject company and each filer, all with
      the same Filename. Form types: "SC 13D" / "SC 13D/A" until 2024, "SCHEDULE 13D" / "SCHEDULE 13D/A"
      after EDGAR's structured 13D (December 2024).

Each quarter's index is parsed right after download into a small table of its 13D lines and the raw file
is deleted (an index is 20-50 MB). Only finished quarters are stored, so a stored quarter never changes.

Event (`activist_events`): for a 13D (original, not an amendment) where exactly one company it names is
an index stock with prices on the filing date (the subject; matched through the issuer links of the
insider filings) and another named company matches one of the activist funds in ACTIVISTS (fixed with the
rule, D-050), `us_13d_activist` on the filing date, value 1. A filing is not new when the same fund (any of
its names) filed a 13D or 13D/A on the same company in the previous 365 days. A 13D filed by 5:30 p.m.
Eastern carries that day's date, so the rule acts at the next session's open.
"""

from __future__ import annotations

import gzip
import json
import re
import time
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import sec_insider

BASE = "https://www.sec.gov/Archives/edgar/full-index/"
FIRST_QUARTER = "2009q1"   # the 365-day "new" check before 2010 needs 2009 filings
PARSE_VERSION = 1
PAUSE_SECONDS = 0.3
NEW_DAYS = 365
KIND = "us_13d_activist"
FORMS = {"SC 13D": False, "SCHEDULE 13D": False, "SC 13D/A": True, "SCHEDULE 13D/A": True}  # form -> amendment

# Activist funds, fixed 2026-12-24 with the rule (D-050), before any 13D was downloaded: funds whose main
# business is taking a stake and pushing a company to change. Matched as whole words in the filer name,
# upper case. The key is the fund, so its several entities count as one filer.
ACTIVISTS = {
    "ICAHN": r"\bICAHN\b",
    "ELLIOTT": r"\bELLIOTT (?:ASSOCIATES|INTERNATIONAL|INVESTMENT MANAGEMENT|MANAGEMENT|CAPITAL ADVISORS)\b|\bSINGER PAUL\b",
    "STARBOARD": r"\bSTARBOARD VALUE\b",
    "TRIAN": r"\bTRIAN (?:FUND|PARTNERS)\b|\bPELTZ NELSON\b",
    "VALUEACT": r"\bVALUEACT\b",
    "THIRD POINT": r"\bTHIRD POINT\b|\bLOEB DANIEL\b",
    "PERSHING SQUARE": r"\bPERSHING SQUARE\b|\bACKMAN WILLIAM\b",
    "JANA": r"\bJANA PARTNERS\b",
    "CORVEX": r"\bCORVEX\b",
    "SACHEM HEAD": r"\bSACHEM HEAD\b",
    "ENGAGED": r"\bENGAGED CAPITAL\b",
    "CEVIAN": r"\bCEVIAN\b",
    "LAND & BUILDINGS": r"\bLAND (?:&|AND) BUILDINGS\b",
    "LEGION": r"\bLEGION PARTNERS\b",
    "ANCORA": r"\bANCORA\b",
    "MANTLE RIDGE": r"\bMANTLE RIDGE\b",
    "GREENLIGHT": r"\bGREENLIGHT CAPITAL\b",
    "RELATIONAL": r"\bRELATIONAL INVESTORS\b",
    "BARINGTON": r"\bBARINGTON\b",
    "BLUE HARBOUR": r"\bBLUE HARBOU?R\b",
    "GLENVIEW": r"\bGLENVIEW CAPITAL\b",
    "MARCATO": r"\bMARCATO\b",
    "SANDELL": r"\bSANDELL\b",
    "HG VORA": r"\bHG VORA\b",
}
_ACT = [(k, re.compile(p)) for k, p in ACTIVISTS.items()]


def store_dir(root: str | Path) -> Path:
    return Path(root) / "data" / "bulk" / "sec-13d"


def quarter_list(first: str = FIRST_QUARTER, today: date | None = None) -> list[str]:
    """Finished quarters from `first` to the one before today's."""
    today = today or datetime.now(UTC).date()
    y, q = int(first[:4]), int(first[5])
    last = (today.year, (today.month - 1) // 3 + 1)
    out = []
    while (y, q) < last:
        out.append(f"{y}q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def records(root: str | Path) -> dict[str, dict]:
    out = {}
    for p in sorted(store_dir(root).glob("*.meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("parse_version") == PARSE_VERSION:
            out[m["quarter"]] = m
    return out


def download(root: str | Path, email: str, quarters: list[str] | None = None, session=None, say=None,
             timeout: float = 300.0) -> dict:
    """Fetch and parse the finished quarters' indexes not stored yet. Returns {"fetched": n}."""
    import requests

    say = say or (lambda s: None)
    http = session or requests
    headers = {"User-Agent": sec_insider.user_agent(email), "Accept-Encoding": "gzip, deflate"}
    d = store_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    have = records(root)
    todo = [q for q in (quarters or quarter_list()) if q not in have]
    for i, quarter in enumerate(todo):
        say(f"SEC 13D 공시 목록 받는 중: {quarter} ({i + 1}/{len(todo)})")
        folder = f"{BASE}{quarter[:4]}/QTR{quarter[5]}/"
        text, url = None, None
        for name in ("master.gz", "master.idx"):
            url = folder + name
            resp = http.get(url, headers=headers, timeout=timeout)
            time.sleep(PAUSE_SECONDS)
            if resp.status_code == 404:
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"SEC {quarter}: HTTP {resp.status_code} ({url})")
            body = resp.content
            if name.endswith(".gz") or body[:2] == b"\x1f\x8b":
                try:
                    body = gzip.decompress(body)
                except OSError:
                    pass   # already decoded by the HTTP layer
            text = body.decode("latin-1")
            break
        if text is None:
            raise RuntimeError(f"SEC {quarter}: 공시 목록 파일이 없습니다 ({folder})")
        if "|" not in text or "Form Type" not in text:
            raise RuntimeError(f"SEC {quarter}: 받은 파일이 공시 목록이 아닙니다 (차단 페이지일 수 있음)")
        table = parse_master(text)
        out = d / f"{quarter}.v{PARSE_VERSION}.parquet"
        table.to_parquet(out, index=False)
        meta = {"quarter": quarter, "url": url, "raw_sha256": stable_hash(text), "rows": len(table),
                "fetched_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
                "parse_version": PARSE_VERSION, "path": str(out), "sha256": file_sha256(out)}
        (d / f"{quarter}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {"fetched": len(todo)}


def parse_master(text: str) -> pd.DataFrame:
    """The index's 13D lines: accession, cik, name, form, amendment, filed."""
    rows = []
    started = False
    for line in text.splitlines():
        if not started:
            started = line.startswith("----")
            continue
        f = line.split("|")
        if len(f) != 5:
            continue
        form = f[2].strip().upper()
        if form not in FORMS:
            continue
        rows.append((f[4].strip().rsplit("/", 1)[-1].removesuffix(".txt"), f[0].strip().lstrip("0"),
                     f[1].strip().upper(), form, FORMS[form], f[3].strip().replace("-", "")))
    df = pd.DataFrame(rows, columns=["accession", "cik", "name", "form", "amendment", "filed"])
    df["filed"] = pd.to_datetime(df["filed"], format="%Y%m%d", errors="coerce")
    df["amendment"] = df["amendment"].astype(bool)
    return df.dropna(subset=["filed"]).reset_index(drop=True)


def _load(meta: dict) -> pd.DataFrame:
    p = Path(meta["path"])
    if file_sha256(p) != meta["sha256"]:
        raise ValueError(f"SEC 13D 정리 파일이 바뀌었습니다: {p}")
    return pd.read_parquet(p)


def input_hash(root: str | Path) -> str:
    return stable_hash({"parse": PARSE_VERSION, "activists": ACTIVISTS,
                        "quarters": {q: m["sha256"] for q, m in sorted(records(root).items())}})


def activist(name: str) -> str | None:
    for key, pat in _ACT:
        if pat.search(name):
            return key
    return None


def activist_events(root: str | Path, links: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """`us_13d_activist` events for the price data's tickers (`links`: issuer_cik, ticker, first_t,
    last_t from the insider filings) and counts."""
    recs = records(root)
    counts: dict = {"quarters": len(recs), "first_quarter": min(recs) if recs else None,
                    "last_quarter": max(recs) if recs else None, "filings": 0, "subject_found": 0,
                    "two_index_companies": 0, "activist_filings": 0, "new": 0, "events": 0}
    cols = ["known", "symbol", "kind", "value"]
    if not recs:
        return pd.DataFrame(columns=cols), counts
    df = pd.concat([_load(m) for _, m in sorted(recs.items())], ignore_index=True)
    df = df.drop_duplicates(["accession", "cik"])
    counts["filings"] = int(df["accession"].nunique())
    # which named company is an index stock with prices on the filing date
    lk = links[["issuer_cik", "ticker", "first_t", "last_t"]].rename(columns={"issuer_cik": "cik"})
    j = df.merge(lk, on="cik")
    pad = pd.Timedelta(days=5)
    j = j[(j["filed"] >= j["first_t"] - pad) & (j["filed"] <= j["last_t"] + pad)]
    j = j.sort_values(["accession", "cik", "ticker"]).drop_duplicates(["accession", "cik"])
    n = j.groupby("accession")["cik"].nunique()
    counts["two_index_companies"] = int((n > 1).sum())
    subj = j[j["accession"].isin(n[n == 1].index)][["accession", "cik", "ticker"]]
    subj = subj.rename(columns={"cik": "subject_cik"})
    counts["subject_found"] = len(subj)
    # the fund among the other named companies
    f = df.merge(subj, on="accession")
    f = f[f["cik"] != f["subject_cik"]]
    f = f.assign(fund=f["name"].map(activist)).dropna(subset=["fund"])
    f = f.sort_values(["accession", "fund"]).drop_duplicates(["accession", "fund"])
    counts["activist_filings"] = int(f["accession"].nunique())
    # new: an original 13D with no 13D or 13D/A by the same fund on the same company in the year before
    f = f.sort_values(["fund", "subject_cik", "filed", "accession"]).reset_index(drop=True)
    prev = f.groupby(["fund", "subject_cik"])["filed"].shift(1)
    new = ~f["amendment"].astype(bool) & (prev.isna() | ((f["filed"] - prev) > pd.Timedelta(days=NEW_DAYS)))
    f = f[new]
    counts["new"] = len(f)
    ev = f.drop_duplicates(["filed", "ticker"])[["filed", "ticker"]].rename(columns={"filed": "known", "ticker": "symbol"})
    ev["kind"] = KIND
    ev["value"] = 1.0
    counts["events"] = len(ev)
    counts["first_event"] = f"{ev['known'].min():%Y-%m-%d}" if len(ev) else None
    return ev[cols].sort_values(["known", "symbol"], kind="stable").reset_index(drop=True), counts
