"""D-051: likely KOSPI 200 additions (K200-ENTRY-KR): ranking, events and the rule end to end on synthetic
exchange snapshots."""

import numpy as np
import pandas as pd
import pytest
from kr_fixtures import FakeKrx, snapshots
from test_kr2x import FakeResponse, naver_text

from quantlab.data import kr_dataset, kr_k200, krx_open, providers
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.k200 import validate_k200
from quantlab.strategies.spec import load_spec

END = "2021-12-30"
SPEC = builtin_path("specs", "K200-ENTRY-KR.qls.yaml")


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"max_rank": 160} and x.spec["rules"]["k200"] == {"slots": 10, "park": "069500"}
    assert validate_k200({"slots": 0, "park": "X", "y": 1}, ["069500"])
    assert validate_k200({"slots": 10, "park": "069500"}, ["069500"]) == []
    assert (kr_k200.MIN_DAYS, kr_k200.MAX_RANK, kr_k200.PREV_RANK) == (60, 200, 200)


def test_second_thursday_of_june():
    assert kr_k200.second_thursday(2019) == pd.Timestamp("2019-06-13")
    assert kr_k200.second_thursday(2011) == pd.Timestamp("2011-06-09")
    assert kr_k200.second_thursday(2017) == pd.Timestamp("2017-06-08")   # June 1 is a Thursday


def long_table():
    days = pd.bdate_range("2010-01-04", "2012-12-31")
    rows = []
    for i in range(230):
        code = f"{100000 + i * 10:06d}"
        cap = np.where(days >= "2010-05-01", 2000.0, 1000.0 - i) if i == 225 else np.full(len(days), 1000.0 - i)
        rows.append(pd.DataFrame({"date": days, "market": "KOSPI", "code": code, "name": f"회사{i}", "mktcap": cap}))
    late = days[days >= "2010-11-01"]
    rows.append(pd.DataFrame({"date": late, "market": "KOSPI", "code": "900000", "name": "새상장", "mktcap": 1500.0}))
    rows.append(pd.DataFrame({"date": days, "market": "KOSPI", "code": "900005", "name": "큰회사우", "mktcap": 5000.0}))
    rows.append(pd.DataFrame({"date": days, "market": "KOSDAQ", "code": "800000", "name": "코스닥큰회사", "mktcap": 5000.0}))
    rows.append(pd.DataFrame({"date": days, "market": "KOSPI", "code": "700000", "name": "하나스팩", "mktcap": 5000.0}))
    return pd.concat(rows, ignore_index=True), days


def test_candidates_jump_into_the_ranking_from_beyond_200():
    snaps, days = long_table()
    r10, r11 = kr_k200.ranks(snaps, 2010), kr_k200.ranks(snaps, 2011)
    x = f"{100000 + 225 * 10:06d}"
    assert r10[x] == 226 and r11[x] == 1 and r11["900000"] == 2 and "900000" not in r10
    assert not {"900005", "800000", "700000"} & set(r11.index)          # preferred, KOSDAQ, SPAC
    ev, counts = kr_k200.events(snaps, days)
    entry, exit_ = ev[ev["kind"] == kr_k200.ENTRY], ev[ev["kind"] == kr_k200.EXIT]
    assert list(entry["symbol"]) == [x] and entry["value"].tolist() == [1.0]
    assert entry["known"].tolist() == [pd.Timestamp("2011-05-02")]      # first session of May
    assert exit_["known"].tolist() == [pd.Timestamp("2011-06-08"), pd.Timestamp("2012-06-13")]
    assert set(exit_["symbol"]) == {"069500"}
    assert counts["years"] == [2011, 2012] and counts["entries"] == 1 and counts["first_year"] == 2011


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    snaps = snapshots(end=END)[0]
    text = naver_text("069500", 0)
    mp = pytest.MonkeyPatch()
    import requests

    mp.setattr(requests, "get", lambda url, params=None, headers=None, timeout=None: FakeResponse(text))
    mp.setattr(providers, "get_api_key", lambda provider="tiingo": {"krx": "good-key"}.get(provider))
    mp.setattr(kr_dataset, "latest_day", lambda today=None: pd.Timestamp(END))
    mp.setattr(krx_open, "PAUSE_SECONDS", 0.0)
    mp.setattr(kr_k200, "PREV_RANK", 3)        # the synthetic market has 8 KOSPI common stocks
    mp.setattr(kr_k200, "MAX_RANK", 8)
    http = FakeKrx(snaps)
    real = krx_open.download
    mp.setattr(krx_open, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2022-06-01"})))
    lab = Lab(tmp_path_factory.mktemp("k200") / "QL")
    yield lab
    lab.close()
    mp.undo()


def test_buys_candidates_in_may_and_sells_on_the_second_thursday_of_june(lab):
    bt = lab.quick_backtest(SPEC)
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and lab.registry.holdout_ledger() == []
    data, manifest = lab.load_dataset(e["dataset_version"])
    assert manifest["qc_fatal"] == [] and manifest["inputs"]["k200"] == [60, 8, 3]
    assert manifest["k200"]["first_year"] == 2011 and manifest["k200"]["entries"] > 0
    entry = data.events[data.events["kind"] == kr_k200.ENTRY]
    cal = data.calendar
    tr = bt.result.trades.assign(date=lambda d: pd.to_datetime(d["date"]))
    stock = tr[tr["symbol"] != "069500"]
    buys, sells = stock[stock["qty"] > 0], stock[stock["qty"] < 0]
    assert len(buys)
    for r in buys.itertuples():
        i = cal.get_indexer([r.date])[0]
        assert ((entry["symbol"] == r.symbol) & (entry["known"] == cal[i - 1])).any()   # session after 1 May
        assert cal[i - 1].month == 5 and cal[i - 2].month == 4
        out = sells[(sells["symbol"] == r.symbol) & (sells["date"] > r.date)]["date"].min()
        thu = kr_k200.second_thursday(r.date.year)
        if pd.isna(out):                                                             # delisted before it
            assert r.date.year <= 2019 and not data.members[r.symbol].loc[thu:].any()
        elif r.date.year <= 2019:
            assert out == thu                                                        # that day's open
    sh = bt.result.shares.drop(columns="069500")
    live = data.members.reindex(index=sh.index, columns=sh.columns).fillna(False).astype(bool)
    held = ((sh > 0) & live).sum(axis=1)     # a delisted name stays at its last close (engine, not this rule)
    assert held.max() <= 10 and not held[(held.index.month >= 7) | (held.index.month <= 4)].any()
    assert tr["date"].max() <= pd.Timestamp("2019-12-31")


def test_dataset_versions_of_other_korean_rules_do_not_change(lab):
    loaded = load_spec(builtin_path("specs", "AUTO-KRSTK.qls.yaml"))
    _, policy = lab.policy_for(loaded)
    _, manifest = lab.load_dataset(lab.ensure_spec_dataset(loaded, policy))
    assert "k200" not in manifest["inputs"] and manifest["k200"] is None
