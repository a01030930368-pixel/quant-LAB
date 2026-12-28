"""Index dataset KRETF: Korean ETFs on domestic stocks and bonds with their daily discount to NAV (D-053).
Same layout as the other index datasets (stocks.parquet, members.parquet, events.parquet), loaded by
`quantlab.data.index_dataset.load`, on the session calendar of the base dataset (KODEX 200 and the park).

ETFs kept (by every name and underlying-index name each one had):
    not on foreign assets, commodities or currencies (FOREIGN): their NAV is struck on markets closed
    during Seoul's session, so a gap at the Seoul close is mostly stale NAV, not a mispricing;
    not leveraged or inverse (GEARED);
    not one of the base dataset's symbols (KODEX 200 and the park are loaded from there).
Membership (a session): kept, traded that session (volume > 0) with a NAV, and median traded value over
the last 20 sessions at least MIN_VALUE won. Known at that session's close.

Events, kind `etf_gap`, known on the session itself: close / NAV - 1 for every kept ETF that traded and had
a NAV that session (members or not, so a held ETF's gap is visible after it leaves the membership). Gaps
beyond MAX_GAP are taken as bad rows and dropped.
Prices: traded prices adjusted with the exchange's base price, as `quantlab.data.kr_stocks.adjusted`.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from quantlab.core.hashing import file_sha256, stable_hash
from quantlab.data import kr_stocks, krx_etf

PROCESSING_VERSION = 1
INDEX = "KRETF"
GAP = "etf_gap"
MIN_VALUE = 1e8                 # won per day, median of 20 sessions
MAX_GAP = 0.10                  # |close / NAV - 1| above this is a bad row
MAX_MISSING_SHARE = 0.005
MIN_NAV_CORR = 0.90             # same-session NAV change vs price change, kept ETFs pooled
FOREIGN = re.compile(
    r"미국|나스닥|다우|S&P|NASDAQ|DOW|중국|차이나|CHINA|CSI|항셍|HSCEI|홍콩|일본|니케이|NIKKEI|TOPIX|인도|INDIA|"
    r"베트남|VIETNAM|유럽|유로|EURO|STOXX|독일|영국|프랑스|글로벌|GLOBAL|선진|신흥|이머징|EMERGING|ACWI|WORLD|"
    r"브라질|러시아|대만|TAIWAN|라틴|아시아|ASIA|호주|캐나다|멕시코|인도네시아|필리핀|태국|싱가포르|FTSE|"
    r"원자재|원유|WTI|브렌트|골드|GOLD|금선물|금현물|은선물|구리|금속|농산물|곡물|천연가스|달러|USD|엔화|엔선물|"
    r"위안|\(H\)|해외|리츠|REIT", re.IGNORECASE)
GEARED = re.compile(r"레버리지|인버스|곱버스|2X|3X|LEVERAGE|INVERSE|BEAR|BULL", re.IGNORECASE)


def classify(snaps: pd.DataFrame) -> pd.DataFrame:
    """One row per code: foreign / geared flags from every name and index name it had."""
    text = (snaps["name"].astype(str) + " " + snaps["index_name"].astype(str)).groupby(snaps["code"]).agg(" ".join)
    out = pd.DataFrame({"text": text})
    out["foreign"] = out["text"].str.contains(FOREIGN)
    out["geared"] = out["text"].str.contains(GEARED)
    return out


def build(store, base_version: str, root, start: str, say=None) -> tuple[str, dict]:
    say = say or (lambda s: None)
    base, base_manifest = store.load_dataset(base_version)
    sessions = base.calendar[base.calendar >= pd.Timestamp(start)]
    snaps, inputs_raw = krx_etf.load(root, sessions[0], sessions[-1], say=say)
    if len(snaps):
        sessions = sessions[sessions <= snaps["date"].max()]
    base_symbols = list(base_manifest["symbols"])
    inputs = {"processing": PROCESSING_VERSION, "kind": "index", "index": INDEX, "start": str(start),
              "base_dataset": base_version, "krx_etf": inputs_raw, "min_value": MIN_VALUE, "max_gap": MAX_GAP,
              "foreign": FOREIGN.pattern, "geared": GEARED.pattern}
    version = stable_hash(inputs)
    done = store.proc_dir / version[:16] / "manifest.json"
    if done.exists():
        return version, json.loads(done.read_text(encoding="utf-8"))

    fatal, warnings = list(base_manifest.get("qc_fatal", [])), list(base_manifest.get("qc_warnings", []))
    missing = krx_etf.missing_sessions(root, sessions[0], sessions[-1])
    if len(missing) > MAX_MISSING_SHARE * len(sessions):
        fatal.append(f"KRX ETF: {len(missing)} of {len(sessions)} sessions not downloaded yet (first {missing[:3]}); "
                     "run again to continue")
    elif missing:
        warnings.append(f"KRX ETF: {len(missing)} sessions without a snapshot ({missing[:5]})")
    say("ETF 고르는 중")
    d = snaps[snaps["date"].isin(sessions)].copy()
    kinds = classify(d) if len(d) else pd.DataFrame(columns=["text", "foreign", "geared"])
    keep = kinds.index[~kinds["foreign"] & ~kinds["geared"] & ~kinds.index.isin(base_symbols)]
    d = d[d["code"].isin(set(keep))]
    if not len(snaps) or snaps["nav"].notna().sum() == 0:
        fatal.append("KRX ETF: no NAV column in the snapshots (the layout differs?)")
    traded = (d["volume"] > 0) & (d["nav"] > 0) & (d["close"] > 0)
    codes = sorted(d["code"].unique())
    value = kr_stocks._wide(d.assign(value=d["value"].where(d["volume"] > 0)), "value", sessions, codes)
    med = value.rolling(20, min_periods=10).median()
    ok = kr_stocks._wide(d.assign(t=traded.astype(float)), "t", sessions, codes).fillna(0.0) > 0
    members = (ok & (med >= MIN_VALUE)).astype(bool)
    members = members.loc[:, members.any(axis=0)]

    say("ETF 가격 정리 중")
    frames, counts = kr_stocks.adjusted(d, sessions, list(members.columns))
    members = members.loc[:, [c for c in members.columns if c in frames]]
    frames = {c: frames[c] for c in members.columns}
    names = d.drop_duplicates("code", keep="last").set_index("code")["name"].reindex(members.columns)

    say("괴리율 계산 중")
    g = d[traded].copy()
    g["gap"] = g["close"] / g["nav"] - 1
    bad = g["gap"].abs() > MAX_GAP
    g = g[~bad]
    events = pd.DataFrame({"known": pd.to_datetime(g["date"]), "symbol": g["code"].astype(str), "kind": GAP,
                           "value": g["gap"].astype(float), "officer": False, "director": False, "owner": "exchange"})
    events = events[events["symbol"].isin(set(members.columns))]
    events = events.sort_values(["known", "symbol"], kind="stable").reset_index(drop=True)

    # NAV must be the same session's: its daily change follows the price's (a NAV a day late would not)
    nav_corr = lag_corr = None
    if len(g):
        w_nav = kr_stocks._wide(g, "nav", sessions, list(members.columns))
        w_px = kr_stocks._wide(g, "close", sessions, list(members.columns))
        rn, rp = w_nav.pct_change(fill_method=None), w_px.pct_change(fill_method=None)
        both = pd.DataFrame({"n": rn.stack(), "p": rp.stack()}).dropna()
        both = both[(both["n"].abs() < 0.3) & (both["p"].abs() < 0.3)]
        lag = pd.DataFrame({"n": rn.shift(1).stack(), "p": rp.stack()}).dropna()
        lag = lag[(lag["n"].abs() < 0.3) & (lag["p"].abs() < 0.3)]
        nav_corr = float(both["n"].corr(both["p"])) if len(both) > 100 else None
        lag_corr = float(lag["n"].corr(lag["p"])) if len(lag) > 100 else None
        if nav_corr is not None and nav_corr < MIN_NAV_CORR:
            fatal.append(f"KRX ETF: NAV changes follow same-day price changes with correlation {nav_corr:.2f} "
                         f"(min {MIN_NAV_CORR}; a day earlier {lag_corr}): the NAV may be another day's")
    if not len(members.columns):
        fatal.append("KRETF: no ETFs left (no snapshots, or every name looked foreign or geared?)")
    if int(bad.sum()):
        warnings.append(f"KRX ETF: {int(bad.sum())} rows with |close/NAV - 1| > {MAX_GAP:.0%} dropped")
    for k in ("duplicates", "bad_price"):
        if counts.get(k):
            warnings.append(f"KRX ETF: {counts[k]} price rows dropped ({k})")
    cov = kr_stocks.coverage(members, frames)
    mem_gap = events.merge(members.stack().rename("m").reset_index().set_axis(["known", "symbol", "m"], axis=1),
                           on=["known", "symbol"], how="left")
    mem_gap = mem_gap[mem_gap["m"].fillna(False).astype(bool)]
    gaps = {"member_days": len(mem_gap),
            "median": float(mem_gap["value"].median()) if len(mem_gap) else None,
            "share_le_-0.3%": float((mem_gap["value"] <= -0.003).mean()) if len(mem_gap) else None,
            "share_le_-0.5%": float((mem_gap["value"] <= -0.005).mean()) if len(mem_gap) else None,
            "share_le_-1.0%": float((mem_gap["value"] <= -0.01).mean()) if len(mem_gap) else None}
    top = (d.groupby("code")["value"].sum().reindex(members.columns).sort_values(ascending=False)
           .index[:30] if len(members.columns) else [])
    out_names = kinds[kinds["foreign"] | kinds["geared"]]
    dropped_top = (snaps[snaps["code"].isin(set(out_names.index))].groupby("code")["value"].sum()
                   .sort_values(ascending=False).index[:30] if len(out_names) else [])
    last_name = snaps.drop_duplicates("code", keep="last").set_index("code")["name"] if len(snaps) else pd.Series(dtype=str)
    etfs = {"all": len(kinds), "foreign": int(kinds["foreign"].sum()) if len(kinds) else 0,
            "geared": int((kinds["geared"] & ~kinds["foreign"]).sum()) if len(kinds) else 0,
            "kept": len(keep), "members": len(members.columns),
            "top_kept": {c: str(names.get(c, "")) for c in top},
            "top_dropped": {c: str(last_name.get(c, "")) for c in dropped_top}}

    out = store.proc_dir / version[:16]
    out.mkdir(parents=True, exist_ok=True)
    if frames:
        stocks = pd.concat({c: f[["open", "high", "low", "close"]] for c, f in frames.items()}, names=["ticker", "date"])
        stocks = stocks.dropna(subset=["close"]).reset_index()
    else:
        stocks = pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close"])
    stocks.to_parquet(out / "stocks.parquet", index=False)
    members.to_parquet(out / "members.parquet")
    events.to_parquet(out / "events.parquet", index=False)
    manifest = {"dataset_version": version, "processing_version": PROCESSING_VERSION, "kind": "index",
                "index": INDEX, "inputs": inputs, "symbols": base_manifest["symbols"], "base_dataset": base_version,
                "files": {n: file_sha256(out / n) for n in ("stocks.parquet", "members.parquet", "events.parquet")},
                "bundle_source": {"provider": "krx-open-api", "universe": INDEX}, "stocks": len(frames),
                "sessions": [str(sessions[0].date()), str(sessions[-1].date())], "coverage": cov,
                "price_counts": counts, "names": {c: str(n) for c, n in names.items()},
                "missing_sessions": {krx_etf.MARKET: len(missing)}, "etfs": etfs, "gaps": gaps,
                "nav_corr": {"same_day": nav_corr, "day_before": lag_corr},
                "qc_fatal": fatal, "qc_warnings": warnings}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    if store.registry is not None:
        store.registry.register_dataset(version, json.loads(json.dumps(manifest, default=str)))
    return version, manifest

