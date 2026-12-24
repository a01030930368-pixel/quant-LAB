"""D-026: S&P 500 history + SEC insider filings → INS-CLUSTER, end to end on synthetic sources."""

import numpy as np
import pandas as pd
import pytest

from quantlab.core.market_data import MarketData
from quantlab.data import sec_earnings, sec_facts, sec_insider
from quantlab.data.quality import exchange_sessions
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.insider import InsiderClusterStrategy
from quantlab.strategies.spec import load_spec
from quantlab.backtesting.engine import run_backtest
from insider_fixtures import (bundle_frames, facts_doc, store_bundle, store_facts, store_sec, store_submissions,
                              write_quarter_zip)
from synthetic import frame

SPEC = builtin_path("specs", "INS-CLUSTER.qls.yaml")
STOCKS = [f"A{i:02d}" for i in range(1, 12)]
CIK = {t: str(1000 + i) for i, t in enumerate(STOCKS)}
CIK.update({"META": "1326801", "DEAD-201506": "2001"})


def cluster(acc, day, cik, symbol, owners, value=50_000, doc="4", rel="Officer"):
    """One filing per owner, all on `day`."""
    out = []
    for j, o in enumerate(owners):
        out.append({"acc": f"{acc}-{j}", "date": day, "doc": doc, "cik": cik, "symbol": symbol,
                    "owners": [(o, rel)], "trans": [("P", "A", value / 10, 10)]})
    return out


def make_filings(sessions):
    rng = np.random.default_rng(11)
    filings = []
    n = 0
    days = sessions[(sessions >= "2010-02-01") & (sessions <= "2021-03-31")]
    for k in range(160):  # clusters: insider 1 on day d, insider 2 three days later
        d = days[int(rng.integers(len(days) - 5))]
        t = STOCKS[int(rng.integers(len(STOCKS)))]
        n += 1
        filings += cluster(f"C{n}", d, CIK[t], t, [f"{t}-o1"])
        filings += cluster(f"D{n}", d + pd.Timedelta(days=3), CIK[t], t, [f"{t}-o2"])
    # renamed issuer: filings under the old symbol FB reach the ticker META through the CIK
    filings += cluster("FB1", "2012-06-04", CIK["META"], "FB", ["fb-1", "fb-2"])
    filings += cluster("MT1", "2021-03-01", CIK["META"], "META", ["fb-3"])
    # delisted member, and an unrelated later company reusing its symbol (different CIK)
    filings += cluster("DD1", "2013-05-06", CIK["DEAD-201506"], "DEAD", ["d-1", "d-2"])
    filings += cluster("RC1", "2019-05-06", "9999", "DEAD", ["r-1", "r-2"])
    # noise: amendment, sales, tiny purchases
    filings += cluster("AM1", "2011-03-01", CIK["A01"], "A01", ["a-1", "a-2"], doc="4/A")
    filings.append({"acc": "S1", "date": "2011-04-01", "cik": CIK["A02"], "symbol": "A02",
                    "owners": [("s-1", "Director")], "trans": [("S", "D", 1000, 50)]})
    filings += cluster("TINY", "2011-05-02", CIK["A03"], "A03", ["t-1", "t-2"], value=500)
    return filings


def earnings_calendar(sessions):
    """Quarterly 8-K item 2.02 filings per company (some on weekends), noise filings, and which
    announcements get a +8% reaction."""
    rng = np.random.default_rng(21)
    companies, jumps = {}, []
    for t, cik in CIK.items():
        rows = []
        for q in pd.date_range("2009-07-20", "2021-10-31", freq="QS-JAN"):
            day = q + pd.Timedelta(days=int(rng.integers(15, 40)))
            rows.append((str(day.date()), "8-K", "2.02,9.01"))
            rows.append((str((day + pd.Timedelta(days=1)).date()), "8-K/A", "2.02"))   # amendment: ignored
            rows.append((str((day + pd.Timedelta(days=9)).date()), "8-K", "7.01"))     # other item: ignored
            last = {"DEAD-201506": pd.Timestamp("2015-06-01")}.get(t, sessions[-1])
            if rng.random() < 0.3 and day < last - pd.Timedelta(days=10):
                jumps.append((t, day))
        companies[cik] = rows
    return companies, jumps


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ins")
    lab = Lab(tmp / "QL")
    sessions = exchange_sessions("2009-06-01", "2021-12-31")
    rng = np.random.default_rng(5)
    for sym in ("SPY", "BIL"):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, {"SPY": 0.01, "BIL": 0.0003}[sym], len(sessions))))
        df = frame(close, close)
        df.index = sessions
        p = tmp / f"{sym}.csv"
        df.rename_axis("date").reset_index().to_csv(p, index=False, date_format="%Y-%m-%d")
        lab.import_csv(sym, p)
    spans = {t: ("2009-06-01", "2021-12-31") for t in STOCKS + ["META", "NOTM"]}
    spans["DEAD-201506"] = ("2009-06-01", "2015-06-30")
    spans["DEAD"] = ("2018-01-02", "2021-12-31")
    prices = bundle_frames(sessions, spans, crsp=("DEAD-201506",))
    companies, jumps = earnings_calendar(sessions)
    for t, day in jumps:  # the market's reaction: +8% from the first session after the filing date
        nxt = sessions[sessions > day][0]
        m = (prices["ticker"] == t) & (prices["date"] >= nxt)
        prices.loc[m, ["open", "high", "low", "close", "adj_close"]] *= 1.08
    first = STOCKS[:10] + ["META", "DEAD-201506"]
    members = pd.concat([pd.DataFrame({"date": pd.Timestamp("2009-12-31"), "ticker": first}),
                         pd.DataFrame({"date": pd.Timestamp("2015-07-01"),
                                       "ticker": STOCKS + ["META"]})], ignore_index=True)
    store_bundle(lab.ws.root, prices, members)
    store_sec(lab.ws.root, make_filings(sessions))
    store_submissions(lab.ws.root, companies)
    store_facts(lab.ws.root, {cik: facts_doc(cik, range(2008, 2021), assets=lambda y, k=k: 1000.0 + 10 * k,
                                             equity=lambda y, k=k: 100.0 + 40 * k, gross=lambda y, k=k: 500.0 - 30 * k,
                                             float_=lambda y, k=k: 2000.0 + 100 * (y % 3) + k)
                              for k, cik in enumerate(sorted(CIK.values()))})
    lab.set_sec_email("someone@example.com")
    saved = sec_insider.download, sec_earnings.download, sec_facts.download
    sec_insider.download = lambda *a, **k: {"fetched": [], "missing": []}  # no network in tests
    sec_earnings.download = lambda *a, **k: {"fetched": [], "missing": []}
    sec_facts.download = lambda *a, **k: {"fetched": [], "missing": []}
    yield lab
    sec_insider.download, sec_earnings.download, sec_facts.download = saved
    lab.close()


@pytest.fixture(scope="module")
def built(lab):
    loaded = load_spec(SPEC)
    _, policy = lab.policy_for(loaded)
    version = lab.ensure_spec_dataset(loaded, policy)
    data, manifest = lab.load_dataset(version)
    return version, data, manifest


def test_dataset_links_filings_to_tickers_point_in_time(built):
    version, data, m = built
    assert m["kind"] == "index" and m["qc_fatal"] == [], m["qc_fatal"]
    assert m["coverage"]["share"] > 0.999
    assert set(data.members.columns) == set(STOCKS + ["META", "DEAD-201506"])  # NOTM never a member
    assert data.events["known"].is_monotonic_increasing
    ev = data.events[data.events["kind"] == "insider_buy"]
    # FB filings (2012) reach META through the issuer's CIK
    assert ((ev["symbol"] == "META") & (ev["known"] == "2012-06-04")).sum() == 2
    # the delisted member keeps its own filings; the later company reusing "DEAD" maps to nothing here
    dead = ev[ev["symbol"] == "DEAD-201506"]
    assert len(dead) == 2 and dead["known"].max() < pd.Timestamp("2015-07-01")
    assert not (ev["owner"].isin(["r-1", "r-2"])).any()
    # amendments and sales are not purchases; tiny purchases stay (the rule filters by value)
    assert not ev["owner"].isin(["a-1", "a-2", "s-1"]).any()
    assert ev.loc[ev["owner"] == "t-1", "value"].iloc[0] == 500
    # CRSP-style rows without an open trade at that day's close
    dead_px = data.frames["DEAD-201506"].dropna()
    assert (dead_px["open"] == dead_px["close"]).all()


def test_backtest_uses_dev_data_and_trades_only_members(lab, built):
    bt = lab.quick_backtest(SPEC)
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and e["metrics"]["window"][1] == "2019-12-31"
    assert e["metrics"]["trades"]["n"] > 20
    tr = bt.result.trades
    traded = set(tr["symbol"]) - {"SPY"}
    assert traded <= set(STOCKS + ["META", "DEAD-201506"])
    assert lab.registry.holdout_ledger() == []
    _, data, _ = built
    # every stock entry fills on the session after a filing that completed a cluster, while a member
    buys = tr[(tr["qty"] > 0) & (tr["symbol"] != "SPY")]
    ev = data.events
    for _, b in buys.head(30).iterrows():
        prev = data.calendar[data.calendar.get_loc(b["date"]) - 1]
        assert data.members.loc[prev, b["symbol"]]
        e_sym = ev[(ev["symbol"] == b["symbol"]) & (ev["known"] <= prev) & (ev["known"] > prev - pd.Timedelta(days=30))]
        assert e_sym["owner"].nunique() >= 2


def test_final_evaluation_reads_holdout_once(lab):
    out = lab.quick_final(SPEC)
    assert out.gates[0].verdict == "PASS", out.gates[0].reasons
    assert out.overall in ("PASS", "HOLD", "FAIL")
    assert len(lab.registry.holdout_ledger()) == (1 if any(g.gate == "GATE3" for g in out.gates) else 0)


def test_sec_email_is_required_and_checked(tmp_path):
    lab = Lab(tmp_path / "QL")
    try:
        assert lab.needs_sec_email(SPEC)
        with pytest.raises(ValueError):
            lab.set_sec_email("not an email")
        lab.set_sec_email("me@example.com")
        assert not lab.needs_sec_email(SPEC) and lab.sec_email() == "me@example.com"
        assert not lab.needs_sec_email(builtin_path("specs", "OSR-SECT3X.qls.yaml"))
    finally:
        lab.close()


# --- the rule itself ---------------------------------------------------------------------------
RULES = {"insider": {"roles": ["officer", "director"], "min_value": 10000, "min_insiders": 2, "window_days": 30,
                     "hold_days": 5, "slots": 2, "park": "SPY"}}


def small_market(events, members_off=()):
    idx = pd.bdate_range("2020-01-01", periods=60)
    frames = {}
    for s in ("SPY", "X", "Y", "Z"):
        c = np.linspace(100, 110, len(idx))
        f = frame(c, c)
        f.index = idx
        frames[s] = f
    members = pd.DataFrame(True, index=idx, columns=["X", "Y", "Z"])
    for s in members_off:
        members[s] = False
    ev = pd.DataFrame(events, columns=["known", "symbol", "owner", "value", "officer", "director"])
    ev["known"] = pd.to_datetime(ev["known"])
    ev["kind"] = "insider_buy"
    return MarketData(idx, frames, members, ev.sort_values("known", kind="stable").reset_index(drop=True))


def entries(data):
    res = run_backtest(InsiderClusterStrategy(spec_id="T", spec_version_str="1", rules=RULES), data)
    t = res.trades
    return t[(t["symbol"] != "SPY")]


def test_signal_fires_once_when_the_second_insider_files_and_exits_after_hold():
    data = small_market([("2020-01-06", "X", "o1", 20000, True, False),
                         ("2020-01-09", "X", "o2", 20000, False, True),
                         ("2020-01-13", "X", "o3", 20000, True, False)])   # third insider: no new signal
    t = entries(data)
    assert list(t["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-10", "2020-01-17"]
    assert t["qty"].iloc[0] > 0 and t["qty"].iloc[1] < 0  # held 5 sessions open to open


def test_filters_value_role_membership_and_slots():
    data = small_market([("2020-01-06", "X", "o1", 5000, True, False),      # too small
                         ("2020-01-07", "X", "o2", 20000, True, False),
                         ("2020-01-06", "Y", "p1", 20000, False, False),     # neither officer nor director
                         ("2020-01-07", "Y", "p2", 20000, True, False),
                         ("2020-01-06", "Z", "q1", 20000, True, False),      # not a member
                         ("2020-01-07", "Z", "q2", 20000, True, False)], members_off=("Z",))
    assert entries(data).empty


def test_more_signals_than_slots_take_larger_value_first():
    data = small_market([("2020-01-06", s, f"{s}{i}", v, True, False)
                         for s, v in (("X", 20000), ("Y", 90000), ("Z", 50000)) for i in (1, 2)])
    buys = entries(data)
    assert set(buys.loc[buys["qty"] > 0, "symbol"]) == {"Y", "Z"}


def test_events_after_the_bar_are_invisible():
    from quantlab.validation.engine import leak_test

    data = small_market([("2020-01-06", "X", "o1", 20000, True, False), ("2020-01-09", "X", "o2", 20000, True, False),
                         ("2020-02-03", "Y", "p1", 20000, True, False), ("2020-02-04", "Y", "p2", 20000, True, False)])
    make = lambda **p: InsiderClusterStrategy(spec_id="T", spec_version_str="1", rules=RULES)  # noqa: E731
    assert leak_test(make, {}, data, cutpoints=4, seed=1) == []


# --- post-earnings drift (D-027) --------------------------------------------------------------
PEAD = builtin_path("specs", "PEAD-SP500.qls.yaml")


def test_earnings_events_come_from_original_8k_item_202(built):
    _, data, m = built
    e = data.events[data.events["kind"] == "earnings"]
    assert m["earnings"]["events"] == len(e) > 0
    assert m["earnings"]["member_years_with_3"] > 0.9
    per = e.groupby([e["symbol"], e["known"].dt.to_period("Q")]).size()
    assert per.max() == 1  # amendments and other 8-K items are not announcements
    assert "META" in set(e["symbol"]) and "DEAD-201506" in set(e["symbol"])
    assert e.loc[e["symbol"] == "DEAD-201506", "known"].max() <= pd.Timestamp("2015-06-30")
    # insider rows are unchanged by the earnings rows
    assert not data.events.loc[data.events["kind"] == "insider_buy", "officer"].isna().any()


def test_pead_backtest_reports_return_over_spy(lab, built):
    bt = lab.quick_backtest(PEAD)
    e = lab.registry.experiment(bt.experiment_id)
    t = e["metrics"]["trades"]
    assert e["metrics"]["window"][1] == "2019-12-31" and t["n"] > 30
    assert {"mean_excess", "t_excess_day_clustered", "mean_bench"} <= set(t)
    _, data, _ = built
    tr = bt.result.trades
    buys = tr[(tr["qty"] > 0) & (tr["symbol"] != "SPY")]
    ev = data.events[data.events["kind"] == "earnings"]
    for _, b in buys.iterrows():
        i = data.calendar.get_loc(b["date"])
        signal, before = data.calendar[i - 1], data.calendar[i - 2]
        # an announcement filed on the session before the signal, or between it and the signal session
        assert ((ev["symbol"] == b["symbol"]) & (ev["known"] >= before) & (ev["known"] < signal)).any()
        assert data.members.loc[signal, b["symbol"]]
    # SPY parking moves less money than the positions do (cash from exits waits for park_band slots)
    spy_notional = tr.loc[tr["symbol"] == "SPY", "notional"].abs().sum()
    assert spy_notional < tr.loc[tr["symbol"] != "SPY", "notional"].abs().sum()
    assert lab.registry.holdout_ledger() == [] or all(r["strategy_family"] != "PEAD-SP500"
                                                     for r in lab.registry.holdout_ledger())


EARN = {"earnings": {"min_abnormal": 0.05, "hold_days": 5, "slots": 2, "park": "SPY", "park_band": 2}}


def earn_market(filings, jump_after=None):
    from quantlab.strategies.earnings import EarningsDriftStrategy  # noqa: F401

    idx = pd.bdate_range("2020-01-01", periods=60)
    frames = {}
    for s in ("SPY", "X", "Y"):
        c = np.full(len(idx), 100.0)
        if s in (jump_after or {}):
            c[idx > pd.Timestamp(jump_after[s])] *= 1.10
        f = frame(c, c)
        f.index = idx
        frames[s] = f
    members = pd.DataFrame(True, index=idx, columns=["X", "Y"])
    ev = pd.DataFrame({"known": pd.to_datetime([d for d, _ in filings]), "symbol": [s for _, s in filings],
                       "kind": "earnings"}).sort_values("known", kind="stable").reset_index(drop=True)
    return MarketData(idx, frames, members, ev)


def earn_buys(data):
    from quantlab.strategies.earnings import EarningsDriftStrategy

    res = run_backtest(EarningsDriftStrategy(spec_id="T", spec_version_str="1", rules=EARN), data)
    t = res.trades
    return t[t["symbol"] != "SPY"]


def test_earnings_signal_reads_the_two_session_reaction_and_fills_next_open():
    # filed Tue 2020-01-07 after the close; +10% on Wed; signal at Wed close, buy Thu open, sell 5 sessions later
    t = earn_buys(earn_market([("2020-01-07", "X")], {"X": "2020-01-07"}))
    assert list(t["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-09", "2020-01-16"]
    # filed on Saturday 2020-01-11, +10% on Monday: one-session window, buy Tuesday
    t = earn_buys(earn_market([("2020-01-11", "Y")], {"Y": "2020-01-10"}))
    assert list(t["date"].dt.strftime("%Y-%m-%d"))[:1] == ["2020-01-14"]


def test_earnings_signal_needs_the_abnormal_move_and_ignores_later_news():
    assert earn_buys(earn_market([("2020-01-07", "X")])).empty                       # no reaction
    assert earn_buys(earn_market([("2020-01-07", "X")], {"X": "2020-01-20"})).empty  # move weeks later
    both = earn_market([("2020-01-07", "X")], {"X": "2020-01-07", "SPY": "2020-01-07"})
    assert earn_buys(both).empty                                                    # the market moved too


def test_earnings_events_after_the_bar_are_invisible():
    from quantlab.strategies.earnings import EarningsDriftStrategy
    from quantlab.validation.engine import leak_test

    data = earn_market([("2020-01-07", "X"), ("2020-02-04", "Y")], {"X": "2020-01-07", "Y": "2020-02-04"})
    make = lambda **p: EarningsDriftStrategy(spec_id="T", spec_version_str="1", rules=EARN)  # noqa: E731
    assert leak_test(make, {}, data, cutpoints=4, seed=1) == []


def test_auto_search_on_index_stocks_runs_on_dev_data_only(lab, built):
    """D-028: the AUTO-SP500 group runs on the index dataset, judges trades against SPY and never
    reads the holdout."""
    from quantlab.services import autosearch as A

    auto = lab.auto_search()
    seen = []
    real = A.trial_metrics

    def spy(factory, params, dev, policy):
        seen.append(dev.calendar[-1])
        return real(factory, params, dev, policy)

    A.trial_metrics = spy
    try:
        out = auto.run("AUTO-SP500", workers=1, limit=3)
    finally:
        A.trial_metrics = real
    assert out["grid"] == 41850 and out["done"] >= 3 and out["failed"] == 0
    assert max(seen) <= pd.Timestamp("2019-12-31")
    assert out["family_trials"] >= 3 + 2  # INS-CLUSTER and PEAD-SP500 count as prior trials
    m = next(v["metrics"] for v in auto.trials("AUTO-SP500").values() if v["metrics"] and v["metrics"]["n"])
    assert "excess" in m


def test_research_factory_searches_catalog_3_on_dev_data_and_logs_each_run(lab, built, monkeypatch):
    """D-033: one factory run of AUTO-SP500X on the index dataset."""
    from quantlab.services import autosearch as A
    from quantlab.services import factory as F
    from quantlab.strategies import stock_combo as sc

    seen = []
    real = A.trial_metrics

    def spy(factory, params, dev, policy):
        seen.append((dev.calendar[-1], params["entry"]))
        return real(factory, params, dev, policy)

    monkeypatch.setattr(A, "trial_metrics", spy)
    monkeypatch.setattr(F, "low_priority", lambda: None)
    f = lab.factory()
    f.set_enabled(True)
    assert f.run(max_runs=1, limit=3, workers=1) == "max_runs"
    assert max(d for d, _ in seen) <= pd.Timestamp("2019-12-31")
    assert not any(sc.already_tried(p, 3) for p in (v["params"] for v in lab.auto_search().trials("AUTO-SP500X").values()))
    row = f.log()[-1]
    assert row["tried"] == 3 and row["grid"] == 540594 - 41850
    out = lab.auto_search().summary("AUTO-SP500X")
    assert out["family_trials"] >= 3 + 41853
    f.set_enabled(False)


GAP = builtin_path("specs", "GAP-EARN-SP500.qls.yaml")


def test_gap_earn_rule_holds_five_stocks_and_counts_the_search_trials(lab, built):
    """D-029: the pre-fixed rule from AUTO-SP500's near misses, 20% per stock."""
    bt = lab.quick_backtest(GAP)
    e = lab.registry.experiment(bt.experiment_id)
    assert e["metrics"]["window"][1] == "2019-12-31" and e["metrics"]["trades"]["n"] > 5
    sh = bt.result.shares.drop(columns=["SPY", "BIL"], errors="ignore")
    assert (sh.gt(0).sum(axis=1) <= 5).all()
    out = lab.quick_final(GAP)
    assert out.gates[0].verdict == "PASS", out.gates[0].reasons
    if any(g.gate == "GATE3" for g in out.gates):
        assert out.metrics["holdout"]["dsr_trials"] >= 41853
        assert lab.auto_search().holdout_reads("AUTO-SP500") == 1


VALQ = builtin_path("specs", "VALQ-SP500.qls.yaml")


def test_value_rule_builds_its_own_dataset_with_statements(lab, built):
    loaded = load_spec(VALQ)
    _, policy = lab.policy_for(loaded)
    version = lab.ensure_spec_dataset(loaded, policy)
    data, manifest = lab.load_dataset(version)
    assert version != built[0] and built[2]["facts"] is None            # other rules keep their dataset
    assert "fact_assets" not in set(built[1].events["kind"])
    f = data.events[data.events["kind"].astype(str).str.startswith("fact_")]
    assert len(f) and manifest["facts"]["rows"] == len(f) and manifest["facts"]["members_with_assets_and_float"] > 0.8
    assert (f["known"] > f["period_end"]).all()
    # the dataset with statements has the same prices and other events as the one without
    other = data.events[~data.events["kind"].astype(str).str.startswith("fact_")]
    assert len(other) == len(built[1].events)
    bt = lab.quick_backtest(VALQ)                       # 50 picks: more than this test index has, so SPY only
    assert set(bt.result.trades["symbol"]) == {"SPY"}
    t = run_backtest(loaded.factory(top_n=5), data).trades
    picked = t[(t["symbol"] != "SPY") & (t["qty"] > 0)]
    # the first float dated after the data starts (2010-06-30) is filed with the 10-K of 2011-02-20
    assert len(set(picked["symbol"])) >= 5 and picked["date"].min() == pd.Timestamp("2011-02-23")


F13 = builtin_path("specs", "F13-TOP-SP500.qls.yaml")


def test_f13_rule_buys_managers_favourites_after_each_deadline(lab, built, monkeypatch):
    """D-049 end to end: 13F reports and the CUSIP map go through the app's download, dataset and rule."""
    from test_f13 import FakeSec, zip13f, zipftd
    from quantlab.data import sec_13f

    rng = np.random.default_rng(13)
    cusip = {t: f"{1000 + k:06d}AB{k % 10}" for k, t in enumerate(STOCKS)}
    files13, ftd, n = {}, {}, 0
    for period in pd.date_range("2013-06-30", "2019-12-31", freq="QE"):
        reports = []
        for fund in range(8):
            top = STOCKS[int(rng.integers(6))]
            hold = {cusip[top]: 9000} | {f"{k:06d}ZZ{k % 10}": 100 + k for k in range(25)}
            n += 1
            reports.append((f"r{n}", str(200 + fund), str((period + pd.Timedelta(days=30)).date()), str(period.date()),
                            "13F-HR", "13F HOLDINGS REPORT", hold))
        files13[f"{period.year}q{(period.month - 1) // 3 + 1}_form13f.zip"] = zip13f(reports)
        ftd[f"cnsfails{period:%Y%m}a.zip"] = zipftd([(f"{period:%Y%m}15", c, t) for t, c in cusip.items()])
    monkeypatch.setattr(sec_13f, "PAUSE_SECONDS", 0)
    real = sec_13f.download
    monkeypatch.setattr(sec_13f, "download", lambda root, email, **k: real(root, email, session=FakeSec(files13, ftd)))
    loaded = load_spec(F13)
    _, policy = lab.policy_for(loaded)
    version = lab.ensure_spec_dataset(loaded, policy)
    data, manifest = lab.load_dataset(version)
    assert manifest["qc_fatal"] == [] and manifest["f13"]["quarters"] == 27 and manifest["f13"]["first_period"] == "2013-06-30"
    assert manifest["f13"]["mapped"] == manifest["f13"]["managers_20_100"] == 27 * 8
    assert "f13" in manifest["inputs"] and "f13" not in built[2]["inputs"] and built[2].get("f13") is None
    ev = data.events[data.events["kind"] == "f13_top"]
    assert ev.groupby("known")["value"].sum().eq(8).all() and ev["known"].nunique() == 27
    bt = lab.quick_backtest(F13)
    t = bt.result.trades
    buys = t[(t["symbol"] != "SPY") & (t["qty"] > 0)]
    days = set(data.calendar.get_indexer(ev["known"]) + 1)
    assert len(buys) and set(data.calendar.get_indexer(buys["date"])) <= days     # the session after each event
    assert buys["date"].min() == data.calendar[data.calendar.get_indexer([ev["known"].min()])[0] + 1]
    assert bt.result.trades["date"].max() <= pd.Timestamp("2019-12-31")          # dev span only


ACT13D = builtin_path("specs", "ACT13D-SP500.qls.yaml")


def test_13d_rule_buys_after_activists_filings_and_holds_120_sessions(lab, built, monkeypatch):
    """D-050 end to end: the filing index goes through the app's download, dataset and rule."""
    import gzip
    from datetime import date
    from test_13d import FakeEdgar, master
    from quantlab.data import sec_13d

    sessions = built[1].calendar
    rng = np.random.default_rng(50)
    funds = [("801", "ICAHN CARL C"), ("802", "STARBOARD VALUE LP"), ("803", "TRIAN FUND MANAGEMENT, L.P."),
             ("804", "PLAIN HOLDINGS LLC")]
    by_q, n = {}, 0
    for year in range(2010, 2020):
        days = sessions[(sessions >= f"{year}-01-15") & (sessions <= f"{year}-11-30")]
        for k in range(4):
            day = days[int(rng.integers(len(days)))]
            t, fund = STOCKS[int(rng.integers(10))], funds[k]
            n += 1
            q = f"{day.year}q{(day.month - 1) // 3 + 1}"
            by_q.setdefault(q, []).append((f"0009-{n:04d}", "SC 13D", f"{day:%Y-%m-%d}", [(CIK[t], t), fund]))
    quarters = sec_13d.quarter_list(today=date(2020, 1, 2))
    files = {f"{q[:4]}/QTR{q[5]}/master.gz": gzip.compress(master(by_q.get(q, [])).encode()) for q in quarters}
    monkeypatch.setattr(sec_13d, "PAUSE_SECONDS", 0)
    real = sec_13d.download
    monkeypatch.setattr(sec_13d, "download",
                        lambda root, email, **k: real(root, email, quarters=quarters, session=FakeEdgar(files)))
    loaded = load_spec(ACT13D)
    _, policy = lab.policy_for(loaded)
    version = lab.ensure_spec_dataset(loaded, policy)
    data, manifest = lab.load_dataset(version)
    assert manifest["qc_fatal"] == [] and manifest["d13"]["quarters"] == 44
    assert manifest["d13"]["first_quarter"] == "2009q1" and manifest["d13"]["activist_filings"] == 30
    assert "d13" in manifest["inputs"] and "d13" not in built[2]["inputs"] and built[2].get("d13") is None
    ev = data.events[data.events["kind"] == sec_13d.KIND]
    assert 0 < len(ev) <= 30 and set(ev["symbol"]) <= set(STOCKS[:10])
    bt = lab.quick_backtest(ACT13D)
    t = bt.result.trades
    buys = t[(t["symbol"] != "SPY") & (t["qty"] > 0)]
    sells = t[(t["symbol"] != "SPY") & (t["qty"] < 0)]
    signal_days = set(data.calendar.get_indexer(ev["known"]) + 1)
    assert len(buys) and set(data.calendar.get_indexer(buys["date"])) <= signal_days   # next session's open
    first = buys.sort_values("date").iloc[0]
    out = sells[(sells["symbol"] == first["symbol"]) & (sells["date"] > first["date"])]["date"].min()
    held = data.calendar.get_indexer([out])[0] - data.calendar.get_indexer([first["date"]])[0]
    assert held in (120, 240)                         # a new filing on the exit day keeps it another 120
    assert t["date"].max() <= pd.Timestamp("2019-12-31")
