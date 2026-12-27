"""Korean companies' main statement lines from OpenDART's multi-company "major accounts" (D-052).

    GET https://opendart.fss.or.kr/api/fnlttMultiAcnt.json
        crtfc_key, corp_code (up to 100 8-digit codes, comma-separated), bsns_year (2015 on),
        reprt_code (11013 Q1, 11012 half year, 11014 Q3, 11011 annual report)
    -> {"status": "000", "list": [{rcept_no, bsns_year, corp_code, stock_code, reprt_code, account_nm,
        fs_div (CFS consolidated / OFS separate), sj_div (BS / IS), thstrm_amount, ...}, ...]}
       amounts are won, as text with thousands separators; status 013 = nothing filed.

The layout was taken from public clients of the API (OpenDartReader's finstate); the first download on
the user's PC is the real format check, and the dataset build stops when nothing usable comes back.
One file per business year, report and batch of companies, stored gzip-compressed as received; a period
is asked again on later runs until FINAL_DAYS after its filing deadline (late filers, corrections).

Kept per company and report (consolidated when the report has consolidated lines, else separate):
total assets (자산총계), total equity (자본총계) and, from annual reports only, operating income
(영업이익). `rcept_no` starts with the receipt date (YYYYMMDD); a value is known the day after.
The period end is taken from the business year and report (Mar 31, Jun 30, Sep 30, Dec 31), which is
off for the few companies whose fiscal year does not end in December.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import dart_open

ENDPOINT = "fnlttMultiAcnt.json"
FIRST_YEAR = 2015
BATCH = 100
PAUSE_SECONDS = 0.05
FINAL_DAYS = 60
PARSE_VERSION = 1
REPORTS = {"11013": ("03-31", 45), "11012": ("06-30", 45), "11014": ("09-30", 45), "11011": ("12-31", 90)}
ACCOUNTS = {"자산총계": "assets", "자본총계": "equity", "영업이익": "operating_income", "영업이익(손실)": "operating_income"}


def store_dir(root: str | Path) -> Path:
    return dart_open.store_dir(root) / "fin"


def period_end(year: int, reprt: str) -> pd.Timestamp:
    return pd.Timestamp(f"{year}-{REPORTS[reprt][0]}")


def deadline(year: int, reprt: str) -> pd.Timestamp:
    return period_end(year, reprt) + pd.Timedelta(days=REPORTS[reprt][1])


def _path(root, year: int, reprt: str, corps: list[str]) -> Path:
    return store_dir(root) / f"{year}_{reprt}_{stable_hash(corps)[:12]}.json.gz"


def _read(p: Path) -> dict:
    with gzip.open(p, "rb") as g:
        return json.loads(g.read().decode("utf-8"))


def download(root: str | Path, key: str, codes, today=None, session=None, say=None, timeout: float = 60.0) -> dict:
    """Fetch the periods whose filing deadline has passed for the companies of `codes` (6-digit stock
    codes). Returns {"fetched", "left" (periods never stored), "stopped", "unmapped"}."""
    import requests

    say = say or (lambda s: None)
    http = session or requests.Session()
    today = pd.Timestamp(today or pd.Timestamp.now(tz="Asia/Seoul").date())
    mapping = dart_open.corp_codes(root, key, session=http)
    corps = sorted({mapping[c] for c in codes if c in mapping})
    unmapped = sorted(c for c in codes if c not in mapping)
    batches = [corps[i:i + BATCH] for i in range(0, len(corps), BATCH)]

    def due(year, reprt, batch) -> bool:
        p = _path(root, year, reprt, batch)
        if not p.exists():
            return True
        return pd.Timestamp(_read(p)["asked"]) < deadline(year, reprt) + pd.Timedelta(days=FINAL_DAYS)

    todo = [(y, r, b) for y in range(FIRST_YEAR, today.year + 1) for r in REPORTS for b in batches
            if deadline(y, r) < today and due(y, r, b)]
    fetched, stopped = 0, None
    for i, (y, r, b) in enumerate(todo):
        if i % 10 == 0:
            say(f"DART 재무제표 받는 중: {i + 1}/{len(todo)}")
        try:
            resp = http.get(dart_open.API + ENDPOINT, params={"crtfc_key": key, "corp_code": ",".join(b),
                                                                "bsns_year": str(y), "reprt_code": r}, timeout=timeout)
            time.sleep(PAUSE_SECONDS)
            if resp.status_code != 200:
                raise dart_open.DartError(f"DART {ENDPOINT}: HTTP {resp.status_code}: {resp.content[:200]!r}")
            try:
                doc = json.loads(resp.content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise dart_open.DartError(f"DART {ENDPOINT}: 응답을 읽을 수 없습니다 {resp.content[:200]!r}") from e
            rows = dart_open._check(doc, ENDPOINT)
        except dart_open.DailyLimit as err:
            stopped = str(err)
            break
        p = _path(root, y, r, b)
        p.parent.mkdir(parents=True, exist_ok=True)
        dart_open._write(p, {"asked": f"{today:%Y-%m-%d}", "bsns_year": y, "reprt_code": r, "corps": b, "list": rows})
        fetched += 1
    left = sum(1 for y, r, b in todo if not _path(root, y, r, b).exists())   # a re-ask never blocks a run
    return {"fetched": fetched, "left": left, "stopped": stopped, "unmapped": unmapped}


def inputs(root: str | Path) -> dict:
    return {"parse": PARSE_VERSION, "files": {p.name: file_sha256(p) for p in sorted(store_dir(root).glob("*.json.gz"))}}


def _amount(s) -> float:
    t = str(s if s is not None else "").replace(",", "").strip()
    try:
        return float(t)
    except ValueError:
        return float("nan")


def facts(root: str | Path, stock_of: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Statement lines (stock, fact, value, period end, known) and counts. `stock_of`: corp_code -> stock code."""
    rows = []
    counts = {"files": 0, "rows": 0, "kept": 0, "first_year": None, "companies": 0}
    for p in sorted(store_dir(root).glob("*.json.gz")):
        doc = _read(p)
        counts["files"] += 1
        for r in doc.get("list", []):
            counts["rows"] += 1
            fact = ACCOUNTS.get(str(r.get("account_nm", "")).replace(" ", ""))
            reprt = str(r.get("reprt_code") or doc["reprt_code"])
            if fact is None or reprt not in REPORTS or (fact == "operating_income" and reprt != "11011"):
                continue
            stock = str(r.get("stock_code") or "").strip() or stock_of.get(str(r.get("corp_code", "")), "")
            rcept = str(r.get("rcept_no", ""))[:8]
            if len(stock) != 6 or not rcept.isdigit():
                continue
            rows.append((stock, int(r.get("bsns_year") or doc["bsns_year"]), reprt, str(r.get("fs_div", "")).upper(),
                         fact, _amount(r.get("thstrm_amount")), rcept))
    df = pd.DataFrame(rows, columns=["stock", "year", "reprt", "fs", "fact", "value", "rcept"])
    cols = ["stock", "fact", "value", "end", "known"]
    if not len(df):
        return pd.DataFrame(columns=cols), counts
    # consolidated lines when the report has any, else separate
    has_cfs = df[df["fs"] == "CFS"].groupby(["stock", "year", "reprt"]).size().rename("cfs").reset_index()
    df = df.merge(has_cfs, on=["stock", "year", "reprt"], how="left")
    df = df[(df["fs"] == "CFS") | df["cfs"].isna()]
    df = df.dropna(subset=["value"]).drop_duplicates(["stock", "year", "reprt", "fact"], keep="last")
    df["end"] = [period_end(y, r) for y, r in zip(df["year"], df["reprt"])]
    df["known"] = pd.to_datetime(df["rcept"], format="%Y%m%d", errors="coerce") + pd.Timedelta(days=1)
    df = df.dropna(subset=["known"])
    counts["kept"] = len(df)
    counts["first_year"] = int(df["year"].min()) if len(df) else None
    counts["companies"] = int(df["stock"].nunique())
    return df[cols].sort_values(["known", "stock", "fact"], kind="stable").reset_index(drop=True), counts
