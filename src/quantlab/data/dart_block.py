"""Korean 5% holding reports (대량보유 상황보고) from OpenDART's filing list, as events (D-047, D-048).

Anyone who comes to hold 5% or more of a listed company's shares, and then every change of 1%p or more,
must report it. Institutions (pension funds, asset managers, banks, insurers) holding for investment may
file the short form (약식), due by the 10th of the month after the change, so the news can be up to
about six weeks old when it is filed; owners, companies and activists file the general form (일반)
within five days.

The first real run (build-97, 2026-12-15) showed majorstock.json serves only about two years of reports
(the earliest 2024-12), so the history comes from the filing list instead, per company (the user's DART
key, about 20,000 calls a day; 100 filings a call):

    GET /api/list.json?crtfc_key=..&corp_code=..&bgn_de=19990101&end_de=..&pblntf_ty=D
        &pblntf_detail_ty=D001&page_no=..&page_count=100
    -> {"status": "000", "total_page": n, "list": [{corp_code, corp_name, stock_code, report_nm
        ("주식등의대량보유상황보고서(약식)"), rcept_no, flr_nm (the filer), rcept_dt (YYYYMMDD), rm}, ...]}

The list has no holding in %, so a new stake is read from the order of the reports: a short-form report
by a filer with no report of any form by the same filer for the company in the previous `GAP_DAYS`
(its first report, or the first after a stake ran down and was rebuilt). Corrections (정정) never count.
Answers are stored apart from the KRDART files (data/bulk/dart-block/list/), so those datasets keep their
versions; the manifest keeps the counts and the first and last receipt dates.

Event, known on the receipt date: `kr_block_first`, value 0 (the list gives no size), owner = the filer.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import dart_open

ENDPOINT = "list.json"
PARSE_VERSION = 2
SHORT_FORM = "약식"
FIRST_DAY = "19990101"
GAP_DAYS = 365
KINDS = ("kr_block_first",)


def store_dir(root: str | Path) -> Path:
    return Path(root) / "data" / "bulk" / "dart-block"


def _path(root, corp: str) -> Path:
    return store_dir(root) / "list" / f"{corp}.json.gz"


def _get(http, key: str, corp: str, end: pd.Timestamp, timeout: float) -> list[dict]:
    import time

    rows, page, pages = [], 1, 1
    while page <= pages:
        params = {"crtfc_key": key, "corp_code": corp, "bgn_de": FIRST_DAY, "end_de": f"{end:%Y%m%d}",
                  "pblntf_ty": "D", "pblntf_detail_ty": "D001", "page_no": page, "page_count": 100}
        resp = http.get(dart_open.API + ENDPOINT, params=params, timeout=timeout)
        time.sleep(dart_open.PAUSE_SECONDS)
        if resp.status_code != 200:
            raise dart_open.DartError(f"DART list: HTTP {resp.status_code}: {resp.content[:200]!r}")
        try:
            doc = json.loads(resp.content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise dart_open.DartError(f"DART list: 응답을 읽을 수 없습니다 {resp.content[:200]!r}") from e
        rows += dart_open._check(doc, "list")
        try:
            pages = int(doc.get("total_page") or 1)
        except (TypeError, ValueError):
            pages = 1
        page += 1
    return rows


def download(root: str | Path, key: str, codes, today=None, session=None, say=None, timeout: float = 30.0) -> dict:
    """The 5% reports of the companies of `codes` (6-digit stock codes) not stored yet.
    Returns {"fetched", "left", "stopped", "unmapped"}."""
    import requests

    say = say or (lambda s: None)
    http = session or requests.Session()
    today = pd.Timestamp(today or pd.Timestamp.now(tz="Asia/Seoul").date())
    mapping = dart_open.corp_codes(root, key, session=http)
    corps = sorted({mapping[c] for c in codes if c in mapping})
    todo = [c for c in corps if not _path(root, c).exists()]
    fetched, stopped = 0, None
    for i, c in enumerate(todo):
        if i % 50 == 0:
            say(f"DART 5% 대량보유 공시 목록 받는 중: {i + 1}/{len(todo)}")
        try:
            rows = _get(http, key, c, today, timeout)
        except dart_open.DailyLimit as err:
            stopped = str(err)
            break
        p = _path(root, c)
        p.parent.mkdir(parents=True, exist_ok=True)
        dart_open._write(p, {"asked": f"{today:%Y-%m-%d}", "corp_code": c, "list": rows})
        fetched += 1
    left = sum(1 for c in todo if not _path(root, c).exists())
    return {"fetched": fetched, "left": left, "stopped": stopped,
            "unmapped": sorted(c for c in codes if c not in mapping)}


def _read(p: Path) -> list[dict]:
    with gzip.open(p, "rb") as g:
        return json.loads(g.read().decode("utf-8"))["list"]


def _filer(name) -> str:
    return re.sub(r"\s|\(주\)|㈜|주식회사", "", str(name or ""))


def events(root: str | Path, codes) -> tuple[pd.DataFrame, dict]:
    """Events of `codes` (dart_open.EVENT_COLUMNS) and counts of what was read."""
    stored = dart_open.store_dir(root) / "corpCode.json.gz"
    mapping = dart_open.corp_codes(root, key="") if stored.exists() else {}
    by_corp: dict[str, str] = {}
    for code in codes:
        if code in mapping:
            by_corp.setdefault(mapping[code], code)
    rows = []
    counts = {"companies": 0, "reports": 0, "short_form": 0, "general_form": 0, "other_form": 0,
              "corrections": 0, "first": 0, "no_date": 0, "first_day": None, "last_day": None}
    days = []
    for corp, code in by_corp.items():
        p = _path(root, corp)
        if not p.exists():
            continue
        counts["companies"] += 1
        dated = []
        for r in _read(p):
            counts["reports"] += 1
            name = str(r.get("report_nm") or "")
            if SHORT_FORM in name:
                counts["short_form"] += 1
            elif "일반" in name:
                counts["general_form"] += 1
            else:
                counts["other_form"] += 1
            if "정정" in name:
                counts["corrections"] += 1
            day = dart_open._day(r.get("rcept_dt")) or dart_open._day(str(r.get("rcept_no", ""))[:8])
            if day is None:
                counts["no_date"] += 1
                continue
            dated.append((day, str(r.get("rcept_no", "")), name, str(r.get("flr_nm") or "").strip()))
        last: dict[str, pd.Timestamp] = {}
        for day, _no, name, filer in sorted(dated):
            days.append(day)
            who = _filer(filer)
            before = last.get(who)
            last[who] = day
            if SHORT_FORM not in name or "정정" in name or not who:
                continue
            if before is not None and (day - before).days < GAP_DAYS:
                continue
            counts["first"] += 1
            rows.append((day, code, KINDS[0], 0.0, False, False, filer))
    if days:
        counts["first_day"], counts["last_day"] = f"{min(days):%Y-%m-%d}", f"{max(days):%Y-%m-%d}"
    ev = pd.DataFrame(rows, columns=dart_open.EVENT_COLUMNS)
    ev["known"] = pd.to_datetime(ev["known"])
    ev = ev.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True)
    counts["mapped"] = len(by_corp)
    return ev, counts


def inputs(root: str | Path) -> str:
    files = {p.name: file_sha256(p) for p in sorted((store_dir(root) / "list").glob("*.json.gz"))}
    return stable_hash({"parse": PARSE_VERSION, "files": files})
