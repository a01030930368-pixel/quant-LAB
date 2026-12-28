"""Korean ETFs from the Korea Exchange's KRX Open API: one snapshot of every listed ETF per session, with
its net asset value (NAV), since 2010 (D-053).

    GET https://data-dbg.krx.co.kr/svc/apis/etp/etf_bydd_trd?basDd=YYYYMMDD
    header AUTH_KEY: <key>            (the user's KRX key; the "ETF 일별매매정보" service needs its own approval)
    -> {"OutBlock_1": [{BAS_DD, ISU_CD, ISU_NM, TDD_CLSPRC, CMPPREVDD_PRC, FLUC_RT, NAV, TDD_OPNPRC, TDD_HGPRC,
                        TDD_LWPRC, ACC_TRDVOL, ACC_TRDVAL, MKTCAP, INVSTASST_NETASST_TOTAMT, LIST_SHRS,
                        IDX_IND_NM, OBJ_STKPRC_IDX, CMPPREVDD_IDX, FLUC_RT_IDX}, ...]}

The layout was taken from a public client of the API (the krx-rs crate's EtfDailyRecord); the first
download on the user's PC is the real format check, and `quantlab.data.etf_dataset` stops when the NAV
column is missing or does not move with the same day's price. Files are stored as received, one per
session, like `quantlab.data.krx_open`, and share its daily call limit.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data.krx_open import (
    DailyLimit,
    KrxError,
    _num,
    _rows,
    sessions,
    store_dir,
)

URL = "https://data-dbg.krx.co.kr/svc/apis/etp/etf_bydd_trd"
MARKET = "ETF"
FIRST_DAY = "2010-01-04"
PAUSE_SECONDS = 0.05
RECENT_DAYS = 10
PARSE_VERSION = 1
NUMERIC = {"TDD_OPNPRC": "open", "TDD_HGPRC": "high", "TDD_LWPRC": "low", "TDD_CLSPRC": "close",
           "CMPPREVDD_PRC": "change", "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "MKTCAP": "mktcap",
           "LIST_SHRS": "shares", "NAV": "nav"}
COLUMNS = ["date", "code", "name", "index_name", "open", "high", "low", "close", "change", "volume", "value",
           "mktcap", "shares", "nav"]


def _empty() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    df["date"] = pd.Series(dtype="datetime64[ns]")
    for c in ("code", "name", "index_name"):
        df[c] = pd.Series(dtype="object")
    return df


def _path(root, day: pd.Timestamp) -> Path:
    return store_dir(root) / MARKET / f"{day.year}" / f"{day:%Y%m%d}.json.gz"


def stored(root) -> dict[pd.Timestamp, Path]:
    return {pd.Timestamp(p.name[:8]): p for p in sorted((store_dir(root) / MARKET).glob("*/*.json.gz"))}


def _get(http, day: pd.Timestamp, key: str, timeout: float) -> list[dict]:
    resp = http.get(URL, params={"basDd": f"{day:%Y%m%d}"}, headers={"AUTH_KEY": key, "Accept": "application/json"},
                    timeout=timeout)
    time.sleep(PAUSE_SECONDS)
    text = resp.content[:400].decode("utf-8", errors="replace")
    if resp.status_code == 429 or "limit" in text.lower() and resp.status_code != 200:
        raise DailyLimit("KRX 하루 호출 한도에 닿았습니다. 내일 다시 실행하면 이어서 받습니다.")
    if resp.status_code in (401, 403):
        raise KrxError("KRX Open API가 ETF 자료 요청을 거절했습니다. openapi.krx.co.kr 마이페이지에서 "
                       f"'ETF 일별매매정보' 서비스가 승인됐는지 확인해 주세요. ({resp.status_code}: {text[:120]})")
    if resp.status_code != 200:
        raise KrxError(f"KRX ETF {day.date()}: HTTP {resp.status_code}: {text[:200]}")
    return _rows(resp.content)


def download(root, key: str, end, start: str = FIRST_DAY, session=None, say=None, timeout: float = 30.0,
             today=None) -> dict:
    """Fetch every XKRX session from `start` to `end` not stored yet. Returns {"fetched", "left", "stopped"}."""
    import requests

    say = say or (lambda s: None)
    http = session or requests.Session()
    today = pd.Timestamp(today or pd.Timestamp.now(tz="Asia/Seoul").date())
    todo = [d for d in sessions(start, end) if not _path(root, d).exists()]
    fetched, stopped = 0, None
    for i, d in enumerate(todo):
        if i % 50 == 0:
            say(f"한국거래소 ETF 자료 받는 중: {i + 1}/{len(todo)} ({d:%Y-%m-%d})")
        try:
            rows = _get(http, d, key, timeout)
        except DailyLimit as e:
            stopped = str(e)
            break
        if not rows and (today - d).days <= RECENT_DAYS:
            continue
        p = _path(root, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        with gzip.open(tmp, "wb") as g:
            g.write(json.dumps({"OutBlock_1": rows}, ensure_ascii=False).encode("utf-8"))
        tmp.replace(p)
        fetched += 1
    left = sum(1 for d in todo if not _path(root, d).exists())
    return {"fetched": fetched, "left": left, "stopped": stopped}


def missing_sessions(root, start, end) -> list[str]:
    return [str(d.date()) for d in sessions(start, end) if not _path(root, d).exists()]


def parse_day(path) -> pd.DataFrame:
    with gzip.open(path, "rb") as g:
        rows = _rows(g.read())
    day = pd.Timestamp(Path(path).name[:8])
    if not rows:
        return _empty()
    df = pd.DataFrame(rows)
    if "ISU_CD" not in df or "TDD_CLSPRC" not in df:
        raise KrxError(f"KRX ETF {day.date()}: 종목코드·종가 열이 없습니다 (형식이 바뀐 것 같습니다)")
    out = pd.DataFrame({"date": day}, index=df.index)
    code = df["ISU_CD"].astype(str).str.strip()
    out["code"] = np.where(code.str.len() == 12, code.str[3:9], code)
    out["name"] = df.get("ISU_NM", pd.Series("", index=df.index)).fillna("").astype(str)
    out["index_name"] = df.get("IDX_IND_NM", pd.Series("", index=df.index)).fillna("").astype(str)
    for src, dst in NUMERIC.items():
        out[dst] = _num(df[src]) if src in df else np.nan
    return out[COLUMNS]


def load(root, start=None, end=None, say=None) -> tuple[pd.DataFrame, dict]:
    """Every stored ETF snapshot as one long table (COLUMNS) and the input record; years cached."""
    say = say or (lambda s: None)
    files = stored(root)
    parts, inputs = [], {}
    years = sorted({d.year for d in files if (start is None or d >= pd.Timestamp(start))
                    and (end is None or d <= pd.Timestamp(end))})
    for y in years:
        fs = {d: p for d, p in files.items() if d.year == y}
        inputs[f"{MARKET}/{y}"] = stable_hash({f"{d:%Y%m%d}": file_sha256(p) for d, p in sorted(fs.items())})
        cache = store_dir(root) / MARKET / f"{y}.v{PARSE_VERSION}.{inputs[f'{MARKET}/{y}'][:16]}.parquet"
        if cache.exists():
            parts.append(pd.read_parquet(cache))
            continue
        say(f"한국거래소 ETF 자료 정리 중: {y}")
        frames = [f for f in (parse_day(p) for _, p in sorted(fs.items())) if len(f)]
        year = pd.concat(frames, ignore_index=True) if frames else _empty()
        year["date"] = pd.to_datetime(year["date"])
        for c in NUMERIC.values():
            year[c] = pd.to_numeric(year[c], errors="coerce").astype("float64")
        year.to_parquet(cache, index=False)
        parts.append(year)
    parts = [p for p in parts if len(p)]
    df = pd.concat(parts, ignore_index=True) if parts else _empty()
    if len(df):
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True), inputs
