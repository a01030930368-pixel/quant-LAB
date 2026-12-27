"""Index dataset KRTOP300: Korean stocks from the exchange's daily snapshots on the session calendar of
the KODEX 200 (069500) dataset (D-038). Same layout as the S&P 500 datasets (quantlab.data.index_dataset,
which also loads it): stocks.parquet, members.parquet, events.parquet (empty, or with `dart=True` the
OpenDART filings of the members, D-040; with `caps=True` also each member's market value at the close of
every month's last session, kind `kr_mktcap`, D-044).
"""

from __future__ import annotations

import json

import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import (
    dart_block,
    dart_fin,
    dart_open,
    index_dataset,
    kr_k200,
    kr_stocks,
    krx_open,
)

PROCESSING_VERSION = 1
INDEX = "KRTOP300"
BENCHMARK = "069500"
MAX_MISSING_SHARE = 0.005    # sessions without a snapshot (either market); above this the dataset is unusable
MIN_COVERAGE = 0.995         # member-sessions with a close
MIN_BASKET_CORR = 0.80       # equal-weight member basket vs KODEX 200, daily returns
MIN_DART_SHARE = 0.80        # members with a DART company code; fewer is a warning (delisted names may lack one)
EVENT_COLUMNS = dart_open.EVENT_COLUMNS


def build(store, base_version: str, root, start: str, say=None, dart: bool = False,
          caps: bool = False, block: bool = False, k200: bool = False, fin: bool = False) -> tuple[str, dict]:
    say = say or (lambda s: None)
    base, base_manifest = store.load_dataset(base_version)
    sessions = base.calendar[base.calendar >= pd.Timestamp(start)]
    snaps, inputs_raw = krx_open.load(root, sessions[0], sessions[-1], say=say)
    if len(snaps):  # the KODEX 200 prices can run a session ahead of the exchange's published snapshots
        sessions = sessions[sessions <= snaps["date"].max()]
    inputs = {"processing": PROCESSING_VERSION, "kind": "index", "index": INDEX, "start": str(start),
              "base_dataset": base_version, "krx": inputs_raw, "top_n": kr_stocks.TOP_N,
              "min_value": kr_stocks.MIN_VALUE}
    if dart:
        inputs["dart"] = dart_open.inputs(root)
    if caps:
        inputs["caps"] = 1
    if block:
        inputs["block"] = dart_block.inputs(root)
    if fin:  # statement lines from OpenDART (D-052)
        inputs["fin"] = dart_fin.inputs(root)
    if k200:  # likely KOSPI 200 additions, from the same snapshots (D-051)
        inputs["k200"] = [kr_k200.MIN_DAYS, kr_k200.MAX_RANK, kr_k200.PREV_RANK]
    version = stable_hash(inputs)
    done = store.proc_dir / version[:16] / "manifest.json"
    if done.exists():
        return version, json.loads(done.read_text(encoding="utf-8"))
    say("한국 주식 종목 정하는 중")
    missing = krx_open.missing_sessions(root, sessions[0], sessions[-1])
    have_days = set(snaps["date"].unique()) if len(snaps) else set()
    members = kr_stocks.membership(snaps, sessions)
    say("한국 주식 가격 정리 중")
    frames, counts = kr_stocks.adjusted(snaps, sessions, members.columns)
    members = members.loc[:, [c for c in members.columns if c in frames]]
    frames = {c: frames[c] for c in members.columns}
    names = snaps.drop_duplicates("code", keep="last").set_index("code")["name"].reindex(members.columns)

    say("품질 검사 중")
    fatal, warnings = list(base_manifest.get("qc_fatal", [])), list(base_manifest.get("qc_warnings", []))
    for m, days in missing.items():
        share = len(days) / max(len(sessions), 1)
        if share > MAX_MISSING_SHARE:
            fatal.append(f"KRX {m}: {len(days)} of {len(sessions)} sessions not downloaded yet "
                         f"(first {days[:3]}); run again to continue")
        elif days:
            warnings.append(f"KRX {m}: {len(days)} sessions without a snapshot ({days[:5]})")
    empty = [str(d.date()) for d in sessions if d not in have_days]
    if empty and len(empty) <= MAX_MISSING_SHARE * len(sessions):
        warnings.append(f"KRX: {len(empty)} sessions with no rows ({empty[:5]})")
    cov = kr_stocks.coverage(members, frames)
    if cov["share"] < MIN_COVERAGE:
        fatal.append(f"KRTOP300: only {cov['share']:.2%} of member-sessions have a price")
    if not len(members.columns):
        fatal.append("KRTOP300: no members (no snapshots?)")
    for k in ("duplicates", "bad_price"):
        if counts[k]:
            warnings.append(f"KRX: {counts[k]} price rows dropped ({k})")
    if counts["beyond_limit"]:
        warnings.append(f"KRX: {counts['beyond_limit']} daily returns beyond the price limit "
                        "(listing days, delisting trades or a base-price reset)")
    corr = index_dataset._basket_corr(frames, members, base, store_benchmark=BENCHMARK)
    if corr is not None and corr < MIN_BASKET_CORR:
        warnings.append(f"KRTOP300 member basket vs {BENCHMARK} daily correlation {corr:.3f} (min {MIN_BASKET_CORR})")

    out = store.proc_dir / version[:16]
    out.mkdir(parents=True, exist_ok=True)
    stocks = pd.concat({c: f[["open", "high", "low", "close"]] for c, f in frames.items()}, names=["ticker", "date"])
    stocks = stocks.dropna(subset=["close"]).reset_index()
    stocks.to_parquet(out / "stocks.parquet", index=False)
    members.to_parquet(out / "members.parquet")
    events = pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "known" else "object") for c in EVENT_COLUMNS})
    dart_counts = None
    if dart:
        say("DART 공시 정리 중")
        raw = snaps[snaps["code"].isin(set(members.columns))]
        closes = kr_stocks._wide(raw, "close", sessions, list(members.columns))
        values = kr_stocks._wide(raw, "mktcap", sessions, list(members.columns))
        events, dart_counts = dart_open.events(root, list(members.columns), closes, values)
        share = dart_counts["mapped"] / max(len(members.columns), 1)
        dart_counts["mapped_share"] = share
        if not len(events):
            fatal.append("DART: no filings for any member (download not finished?)")
        elif share < MIN_DART_SHARE:
            warnings.append(f"DART: only {share:.0%} of members have a company code (delisted names may lack one)")
        if dart_counts["no_date"]:
            warnings.append(f"DART: {dart_counts['no_date']} filings without a receipt date dropped")
    if caps:
        raw = snaps[snaps["code"].isin(set(members.columns))]
        ends = pd.Series(sessions, index=sessions).groupby([sessions.year, sessions.month]).max()
        wide = kr_stocks._wide(raw, "mktcap", pd.DatetimeIndex(ends.to_numpy()), list(members.columns))
        long = wide.stack().rename("value").reset_index()
        long.columns = ["known", "symbol", "value"]
        long = long[long["value"] > 0]
        cap_ev = long.assign(kind="kr_mktcap", officer=False, director=False, owner="exchange")[EVENT_COLUMNS]
        events = pd.concat([events, cap_ev], ignore_index=True) if len(events) else cap_ev
        events["known"] = pd.to_datetime(events["known"])
        events = events.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True)
        if not len(cap_ev):
            fatal.append("KRX: no market values for the members")
    block_counts = None
    if block:
        say("DART 5% 대량보유 공시 정리 중")
        block_ev, block_counts = dart_block.events(root, list(members.columns))
        if not block_counts["reports"]:
            fatal.append("DART: no 5% holding reports for any member (download not finished?)")
        elif not block_counts["short_form"]:
            fatal.append(f"DART: no short-form (약식) 5% reports among {block_counts['reports']}: the report_nm layout differs")
        elif block_counts["first_day"] > "2011-01-01":
            fatal.append(f"DART: 5% reports only from {block_counts['first_day']}: no history for 2010-2019")
        if len(block_ev):
            events = pd.concat([events, block_ev], ignore_index=True) if len(events) else block_ev
            events["known"] = pd.to_datetime(events["known"])
            events = events.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True)
    fin_counts = None
    if fin:
        say("DART 재무제표 정리 중")
        codes = dart_open.corp_codes(root, None) if (dart_open.store_dir(root) / "corpCode.json.gz").exists() else {}
        lines, fin_counts = dart_fin.facts(root, {corp: stock for stock, corp in codes.items()})
        lines = lines[lines["stock"].isin(set(members.columns))]
        fin_ev = pd.DataFrame({"known": lines["known"], "symbol": lines["stock"], "kind": "fact_" + lines["fact"],
                               "value": lines["value"].astype(float), "period_end": lines["end"]})
        raw = snaps[snaps["code"].isin(set(members.columns))]
        ends = pd.Series(sessions, index=sessions).groupby([sessions.year, sessions.month]).max()
        wide = kr_stocks._wide(raw, "mktcap", pd.DatetimeIndex(ends.to_numpy()), list(members.columns))
        cap = wide.stack().rename("value").reset_index()
        cap.columns = ["known", "symbol", "value"]
        cap = cap[cap["value"] > 0].assign(kind="fact_float", period_end=lambda d: d["known"])
        fin_ev = pd.concat([fin_ev, cap[["known", "symbol", "kind", "value", "period_end"]]], ignore_index=True)
        fin_ev = fin_ev.assign(officer=False, director=False, owner="dart")
        fin_counts["members_with_equity"] = int(lines.loc[lines["fact"] == "equity", "stock"].nunique())
        fin_counts["members"] = int(len(members.columns))
        if not fin_counts["kept"]:
            fatal.append("DART: no statement lines for any member (download not finished, or the layout differs?)")
        elif fin_counts["first_year"] > 2015:
            fatal.append(f"DART: statements only from {fin_counts['first_year']}: no history for 2016-2019")
        elif not (lines["fact"] == "operating_income").any():
            fatal.append("DART: no operating income line (영업이익) in any annual report: the account names differ")
        if fin_counts["kept"] and fin_counts["members_with_equity"] < 0.5 * fin_counts["members"]:
            warnings.append(f"DART: only {fin_counts['members_with_equity']} of {fin_counts['members']} members have statements")
        events = pd.concat([events, fin_ev], ignore_index=True) if len(events) else fin_ev
        events["known"] = pd.to_datetime(events["known"])
        events["period_end"] = pd.to_datetime(events["period_end"])
        events = events.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True)
    k200_counts = None
    if k200:
        say("코스피200 편입 후보 정리 중")
        k_ev, k200_counts = kr_k200.events(snaps, sessions)
        k200_counts["members_among_entries"] = int(sum(
            1 for _, r in k_ev[k_ev["kind"] == kr_k200.ENTRY].iterrows()
            if r["symbol"] in members.columns and bool(members[r["symbol"]].reindex([r["known"]]).fillna(False).iloc[0])))
        if not k200_counts["years"]:
            fatal.append("KOSPI 200: no review year with a ranking for the year before (data too short?)")
        elif k200_counts["first_year"] > 2011:
            fatal.append(f"KOSPI 200: first review year {k200_counts['first_year']}: no history for 2011-2019")
        elif not k200_counts["entries"]:
            fatal.append("KOSPI 200: no likely additions in any year (market column or ranking failed?)")
        if len(k_ev):
            events = pd.concat([events, k_ev], ignore_index=True) if len(events) else k_ev
            events["known"] = pd.to_datetime(events["known"])
            events = events.sort_values(["known", "symbol", "kind"], kind="stable").reset_index(drop=True)
    events.to_parquet(out / "events.parquet", index=False)
    manifest = {"dataset_version": version, "processing_version": PROCESSING_VERSION, "kind": "index",
                "index": INDEX, "inputs": inputs, "symbols": base_manifest["symbols"], "base_dataset": base_version,
                "files": {n: file_sha256(out / n) for n in ("stocks.parquet", "members.parquet", "events.parquet")},
                "bundle_source": kr_stocks.SOURCE, "stocks": len(frames),
                "sessions": [str(sessions[0].date()), str(sessions[-1].date())], "coverage": cov,
                "price_counts": counts, "names": {c: str(n) for c, n in names.items()},
                "missing_sessions": {m: len(v) for m, v in missing.items()},
                "basket_corr_benchmark": corr, "dart": dart_counts, "block": block_counts, "k200": k200_counts, "fin": fin_counts,
                "qc_fatal": fatal, "qc_warnings": warnings}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    if store.registry is not None:
        store.registry.register_dataset(version, json.loads(json.dumps(manifest, default=str)))
    return version, manifest


def latest_day(today=None) -> pd.Timestamp:
    """The last session whose snapshot should be out: the exchange publishes the previous session at
    about 08:00 KST."""
    now = pd.Timestamp.now(tz="Asia/Seoul") if today is None else pd.Timestamp(today).tz_localize("Asia/Seoul")
    end = now.normalize().tz_localize(None) - pd.Timedelta(days=1)
    days = krx_open.sessions(end - pd.Timedelta(days=14), end)
    return days[-1] if len(days) else end

