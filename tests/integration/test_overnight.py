"""D-054: Korean stocks with the weakest overnight returns (OVN-LOW-KR) end to end on synthetic exchange
snapshots."""

import pandas as pd
import pytest
from kr_fixtures import FakeKrx, snapshots
from test_kr2x import FakeResponse, naver_text

from quantlab.backtesting.engine import BacktestConfig, run_backtest
from quantlab.data import kr_dataset, krx_open, providers
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.overnight import validate_overnight
from quantlab.strategies.spec import load_spec

END = "2021-12-30"
SPEC = builtin_path("specs", "OVN-LOW-KR.qls.yaml")


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"top_n": 30}
    assert x.spec["rules"]["overnight"] == {"months": list(range(1, 13)), "window": 20, "park": "069500"}
    assert validate_overnight({"months": [0], "window": 7, "park": "X"}, ["069500"])
    assert validate_overnight({"months": [1], "window": 20, "park": "069500"}, ["069500"]) == []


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
    http = FakeKrx(snaps)
    real = krx_open.download
    mp.setattr(krx_open, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2022-06-01"})))
    lab = Lab(tmp_path_factory.mktemp("ovn") / "QL")
    yield lab
    lab.close()
    mp.undo()


def test_holds_the_weakest_overnight_members_each_month(lab):
    bt = lab.quick_backtest(SPEC)                  # 30 picks: more than this test index has, so park only
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and lab.registry.holdout_ledger() == []
    assert set(bt.result.trades["symbol"]) == {"069500"}
    assert pd.Timestamp(bt.result.trades["date"].max()) <= pd.Timestamp("2019-12-31")
    data, manifest = lab.load_dataset(e["dataset_version"])
    assert manifest["qc_fatal"] == []
    res = run_backtest(load_spec(SPEC).factory(top_n=3), data, BacktestConfig(initial_cash=1e9))
    t = res.trades.assign(date=lambda x: pd.to_datetime(x["date"]))
    buys = t[(t["symbol"] != "069500") & (t["qty"] > 0)]
    cal = data.calendar
    # independent score: mean of open / previous close - 1 over the last 20 sessions
    syms = [s for s in data.members.columns if s in data.frames]
    o = pd.DataFrame({s: data.frames[s]["open"] for s in syms})
    c = pd.DataFrame({s: data.frames[s]["close"] for s in syms})
    score = (o / c.ffill().shift(1) - 1).rolling(20, min_periods=15).mean()
    days = sorted(set(buys["date"]))
    assert len(days) > 50
    for d in days[1:]:
        sig = cal[cal.get_indexer([d])[0] - 1]
        assert sig.month != cal[cal.get_indexer([d])[0]].month                # picked at a month's last close
        ok = data.members.loc[sig].reindex(syms).fillna(False).astype(bool) & score.loc[sig].notna() & c.loc[sig].notna()
        want = set(score.loc[sig][ok].sort_values(kind="stable").index[:3])
        held = res.shares.loc[d].drop("069500")
        assert set(held[held > 0].index) == want
    assert (res.shares.drop(columns="069500").gt(0).sum(axis=1) <= 3).all()
