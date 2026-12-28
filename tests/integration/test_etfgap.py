"""D-053: Korean ETFs below NAV (ETFGAP-KR) — the ETF download, the KRETF dataset and the rule end to end on
synthetic exchange snapshots."""

import itertools

import numpy as np
import pandas as pd
import pytest
from kr_fixtures import Resp
from test_kr2x import FakeResponse, naver_text

from quantlab.backtesting.engine import run_backtest
from quantlab.data import etf_dataset, kr_dataset, krx_etf, providers
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.etfgap import validate_etfgap
from quantlab.strategies.spec import load_spec

START, END = "2011-11-01", "2023-06-30"
SPEC = builtin_path("specs", "ETFGAP-KR.qls.yaml")
# code -> (name, index name, daily traded value in won)
ETFS = {
    "091170": ("KODEX 은행", "KRX Banks", 5e9),
    "102110": ("TIGER 200", "코스피 200", 9e9),
    "148070": ("KOSEF 국고채10년", "KTB 10Y", 2e9),
    "229200": ("KODEX 코스닥150", "코스닥 150", 4e9),
    "300000": ("작은ETF 중소형", "KRX 중소형", 3e7),           # too thin: never a member
    "360750": ("TIGER 미국S&P500", "S&P 500", 9e9),            # foreign
    "132030": ("KODEX 골드선물(H)", "S&P GSCI Gold", 3e9),      # commodity
    "122630": ("KODEX 레버리지", "코스피 200", 9e9),             # geared
    "114260": ("KODEX 국고채3년", "KTB 3Y", 5e9),               # the park: loaded from the base dataset
}
DISCOUNTED = "091170"
REAL_DOWNLOAD = krx_etf.download


def snapshots(start=START, end=END, seed=11):
    days = krx_etf.sessions(start, end)
    rng = np.random.default_rng(seed)
    out = {d: [] for d in days}
    for k, (code, (name, idx, value)) in enumerate(ETFS.items()):
        r = rng.normal(0.0002, 0.01, len(days))
        nav = 10000.0 * (1 + 0.2 * k) * np.cumprod(1 + r)
        gap = rng.normal(0.0, 0.001, len(days))
        if code == DISCOUNTED:   # every 25th session closes 1% below NAV; next day back to par
            gap[::25] = -0.01
        close = np.round(nav * (1 + gap))
        prev = close[0]
        for i, d in enumerate(days):
            vol = int(value / close[i])
            out[d].append({"BAS_DD": f"{d:%Y%m%d}", "ISU_CD": f"KR7{code}00{k}", "ISU_NM": name,
                           "TDD_CLSPRC": f"{close[i]:,.0f}", "CMPPREVDD_PRC": f"{close[i] - prev:,.0f}",
                           "FLUC_RT": "0", "NAV": f"{nav[i]:,.2f}",
                           "TDD_OPNPRC": f"{np.round(prev * (1 + rng.normal(0, 0.002))):,.0f}",
                           "TDD_HGPRC": f"{close[i] * 1.01:,.0f}", "TDD_LWPRC": f"{close[i] * 0.99:,.0f}",
                           "ACC_TRDVOL": str(vol), "ACC_TRDVAL": str(int(vol * close[i])),
                           "MKTCAP": str(int(close[i] * 1e6)), "LIST_SHRS": "1000000", "IDX_IND_NM": idx})
            prev = close[i]
    return out


class FakeKrxEtf:
    def __init__(self, snaps, key="good-key", limit=None):
        self.snaps, self.key, self.limit, self.calls = snaps, key, limit, []

    def get(self, url, params=None, headers=None, timeout=None):
        assert url == krx_etf.URL
        if headers.get("AUTH_KEY") != self.key:
            return Resp(401, {"respCode": "401", "respMsg": "Unauthorized Key"})
        if self.limit is not None and len(self.calls) >= self.limit:
            return Resp(429, {"respMsg": "daily call limit exceeded"})
        day = pd.Timestamp(params["basDd"])
        self.calls.append(day)
        return Resp(200, {"OutBlock_1": self.snaps.get(day, [])})


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"min_gap": 0.005}
    assert x.spec["rules"]["etfgap"] == {"exit_gap": 0.001, "max_hold": 5, "slots": 10, "park": "114260"}
    assert validate_etfgap({"exit_gap": 0.2, "max_hold": 0, "slots": 10, "park": "X"}, ["114260"])


def test_download_stops_at_the_limit_resumes_and_rejects_an_unapproved_key(tmp_path, monkeypatch):
    monkeypatch.setattr(krx_etf, "PAUSE_SECONDS", 0.0)
    snaps = snapshots("2012-01-02", "2012-03-30")
    http = FakeKrxEtf(snaps, limit=20)
    out = krx_etf.download(tmp_path, "good-key", "2012-03-30", start="2012-01-02", session=http, today="2026-12-28")
    assert out["fetched"] == 20 and out["left"] > 0 and out["stopped"]
    http.limit = None
    out = krx_etf.download(tmp_path, "good-key", "2012-03-30", start="2012-01-02", session=http, today="2026-12-28")
    assert out["left"] == 0 and krx_etf.missing_sessions(tmp_path, "2012-01-02", "2012-03-30") == []
    with pytest.raises(krx_etf.KrxError, match="ETF 일별매매정보"):
        krx_etf.download(tmp_path / "x", "bad", "2012-01-31", start="2012-01-02", session=http, today="2026-12-28")
    df, _ = krx_etf.load(tmp_path)
    row = df[(df["code"] == "091170")].iloc[0]
    assert row["nav"] > 0 and row["index_name"] == "KRX Banks" and row["close"] > 0


def test_foreign_commodity_and_geared_names_are_dropped():
    df = pd.DataFrame([{"code": c, "name": n, "index_name": i} for c, (n, i, _) in ETFS.items()])
    k = etf_dataset.classify(df)
    assert set(k.index[k["foreign"]]) == {"360750", "132030"}
    assert set(k.index[k["geared"]]) == {"122630"}
    extra = pd.DataFrame([{"code": "1", "name": "KODEX 금융", "index_name": "KRX 금융"},
                          {"code": "2", "name": "KODEX KOFR금리액티브(합성)", "index_name": "KOFR"},
                          {"code": "3", "name": "ACE 미국30년국채액티브", "index_name": "국채"},
                          {"code": "4", "name": "KODEX 200선물인버스2X", "index_name": "코스피 200 선물"}])
    k = etf_dataset.classify(extra)
    assert list(k["foreign"] | k["geared"]) == [False, False, True, True]


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    snaps = snapshots()
    text = naver_text("069500", 0)
    mp = pytest.MonkeyPatch()
    import requests

    mp.setattr(requests, "get", lambda url, params=None, headers=None, timeout=None: FakeResponse(text))
    mp.setattr(providers, "get_api_key", lambda provider="tiingo": {"krx": "good-key"}.get(provider))
    mp.setattr(kr_dataset, "latest_day", lambda today=None: pd.Timestamp(END))
    mp.setattr(krx_etf, "PAUSE_SECONDS", 0.0)
    http = FakeKrxEtf(snaps)
    real = REAL_DOWNLOAD
    mp.setattr(krx_etf, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2023-07-03"})))
    lab = Lab(tmp_path_factory.mktemp("etfgap") / "QL")
    yield lab
    lab.close()
    mp.undo()


def test_buys_discounts_and_sells_when_the_gap_closes(lab):
    bt = lab.quick_backtest(SPEC)
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and lab.registry.holdout_ledger() == []
    data, manifest = lab.load_dataset(e["dataset_version"])
    assert manifest["qc_fatal"] == [], manifest["qc_fatal"]
    assert manifest["nav_corr"]["same_day"] > 0.9
    assert set(manifest["names"]) == {"091170", "102110", "148070", "229200"}
    assert manifest["etfs"]["foreign"] == 2 and manifest["etfs"]["geared"] == 1
    t = bt.result.trades.assign(date=lambda x: pd.to_datetime(x["date"]))
    assert t["date"].max() <= pd.Timestamp("2021-12-31") and t["date"].min() >= pd.Timestamp("2012-01-01")
    buys = t[(t["symbol"] == DISCOUNTED) & (t["qty"] > 0)]
    sells = t[(t["symbol"] == DISCOUNTED) & (t["qty"] < 0)]
    assert len(buys) > 50
    cal = data.calendar
    ev = data.events[(data.events["symbol"] == DISCOUNTED)].set_index("known")["value"]
    for d in buys["date"]:
        prev = cal[cal.get_indexer([d])[0] - 1]
        assert ev.loc[prev] <= -0.005                          # signalled at the previous close
    for d in buys["date"]:                                     # sold the session after the gap closed
        nxt = sells["date"][sells["date"] > d]
        assert len(nxt) == 0 or cal.get_indexer([nxt.min()])[0] - cal.get_indexer([d])[0] <= 5
    sh = run_backtest(load_spec(SPEC).factory(), data).shares
    assert ((sh.drop(columns=["114260", "069500"], errors="ignore") > 0).sum(axis=1) <= 10).all()


def test_neighbours_and_park(lab):
    loaded = load_spec(SPEC)
    _, policy = lab.policy_for(loaded)
    data, _ = lab.load_dataset(lab.ensure_spec_dataset(loaded, policy))
    wide = run_backtest(loaded.factory(min_gap=0.003), data).trades
    narrow = run_backtest(loaded.factory(min_gap=0.012), data).trades
    assert set(narrow["symbol"]) <= {"114260"}                 # no gap reaches 1.2% here
    assert len(wide) > 0 and "114260" in set(wide["symbol"])


def test_a_nav_from_another_day_stops_the_build(tmp_path, monkeypatch):
    snaps = snapshots(START, "2013-06-28")
    days = sorted(snaps)
    shifted = {days[0]: snaps[days[0]]}
    for a, b in itertools.pairwise(days):
        old = {r["ISU_CD"]: r["NAV"] for r in snaps[a]}
        shifted[b] = [r | {"NAV": old[r["ISU_CD"]]} for r in snaps[b]]
    import requests

    monkeypatch.setattr(requests, "get", lambda url, params=None, headers=None, timeout=None:
                        FakeResponse(naver_text("069500", 0)))
    monkeypatch.setattr(providers, "get_api_key", lambda provider="tiingo": {"krx": "good-key"}.get(provider))
    monkeypatch.setattr(kr_dataset, "latest_day", lambda today=None: pd.Timestamp("2013-06-28"))
    monkeypatch.setattr(krx_etf, "PAUSE_SECONDS", 0.0)
    http = FakeKrxEtf(shifted)
    real = REAL_DOWNLOAD
    monkeypatch.setattr(krx_etf, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2013-07-05"})))
    lab = Lab(tmp_path / "QL")
    try:
        loaded = load_spec(SPEC)
        _, policy = lab.policy_for(loaded)
        _, manifest = lab.load_dataset(lab.ensure_spec_dataset(loaded, policy))
    finally:
        lab.close()
    assert any("NAV may be another day" in f for f in manifest["qc_fatal"]), (manifest["qc_fatal"], manifest["nav_corr"], manifest["etfs"])
    assert manifest["nav_corr"]["same_day"] < 0.5
