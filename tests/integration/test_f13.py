"""D-049: fund managers' largest 13F positions (F13-TOP-SP500): download, CUSIP map, events, rule."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from synthetic import frame

from quantlab.backtesting.engine import run_backtest
from quantlab.core.market_data import MarketData
from quantlab.data import sec_13f
from quantlab.services.lab import builtin_path
from quantlab.strategies.f13 import FundTopStrategy, validate_f13
from quantlab.strategies.spec import load_spec
from quantlab.validation.engine import leak_test

SPEC = builtin_path("specs", "F13-TOP-SP500.qls.yaml")
CUSIP = {"AAA": "000000AA1", "BBB": "000000BB2", "CCC": "000000CC3", "OLD": "000000DD4", "ETF": "000000EE5"}


def _tsv(cols, rows) -> str:
    return "\t".join(cols) + "\n" + "".join("\t".join(str(x) for x in r) + "\n" for r in rows)


def zip13f(reports) -> bytes:
    """reports: (accession, cik, filed, period, type, report_type, holdings {cusip: value}, extra rows)."""
    sub, cov, info = [], [], []
    for acc, cik, filed, period, typ, rtype, hold in reports:
        d = lambda x: pd.Timestamp(x).strftime("%d-%b-%Y").upper()
        sub.append((acc, d(filed), typ, cik, d(period)))
        cov.append((acc, rtype, f"Fund {cik}"))
        for k, (cusip, value) in enumerate(hold.items()):
            info.append((acc, k, "ISSUER", "COM", cusip, value, 100, "SH", "", "SOLE"))
        info.append((acc, 999, "ISSUER", "COM", CUSIP["AAA"], 10 ** 9, 100, "SH", "Call", "SOLE"))   # options: ignored
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", _tsv(["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"], sub))
        z.writestr("COVERPAGE.tsv", _tsv(["ACCESSION_NUMBER", "REPORTTYPE", "FILINGMANAGER_NAME"], cov))
        z.writestr("INFOTABLE.tsv", _tsv(["ACCESSION_NUMBER", "INFOTABLE_SK", "NAMEOFISSUER", "TITLEOFCLASS", "CUSIP",
                                          "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL", "INVESTMENTDISCRETION"], info))
    return buf.getvalue()


def zipftd(rows) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("cnsfails.txt", "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n"
                   + "".join(f"{d}|{c}|{s}|100|X|1.0\n" for d, c, s in rows) + "Trailer record count 2\n")
    return buf.getvalue()


def holdings(top: str, n: int = 30) -> dict:
    out = {CUSIP[top]: 5000}
    for k in range(n - 1):
        out[f"{k:06d}XX{k % 10}"] = 100 + k
    return out


class Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content
        self.text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else ""

    def iter_content(self, n):
        yield self.content


class FakeSec:
    def __init__(self, files13: dict, ftd: dict):
        self.files = {f"/files/structureddata/data/form-13f-data-sets/{k}": v for k, v in files13.items()}
        self.files |= {f"/files/data/fails-deliver-data/{k}": v for k, v in ftd.items()}
        self.got = []

    def get(self, url, headers=None, timeout=0, stream=False):
        assert headers["User-Agent"].endswith("someone@example.com")
        self.got.append(url)
        if url == sec_13f.PAGES["13f"] or url == sec_13f.PAGES["ftd"]:
            want = "form13f" if url == sec_13f.PAGES["13f"] else "cnsfails"
            links = "".join(f'<a href="{p}">x</a>' for p in self.files if want in p)
            return Resp(200, f"<html>{links}<a href='/x/other.zip'>o</a></html>".encode())
        path = url.replace("https://www.sec.gov", "")
        return Resp(200, self.files[path]) if path in self.files else Resp(404)


def reports_2014():
    q4 = "2013-12-31"
    rep = [("a1", "101", "2014-02-10", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("AAA")),
           ("a2", "102", "2014-02-14", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("AAA")),
           ("a3", "103", "2014-02-12", q4, "13F-HR", "13F COMBINATION REPORT", holdings("OLD")),
           ("a4", "104", "2014-02-11", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("OLD")),
           ("a5", "105", "2014-02-11", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("BBB")),
           ("a6", "106", "2014-02-18", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("BBB")),     # late
           ("a7", "107", "2014-02-11", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("CCC", 300)),  # index-like
           ("a8", "108", "2014-02-11", q4, "13F-HR/A", "13F HOLDINGS REPORT", holdings("CCC")),   # amendment
           ("a9", "109", "2014-02-11", q4, "13F-NT", "13F NOTICE", {}),
           ("a10", "110", "2014-02-11", q4, "13F-HR", "13F HOLDINGS REPORT", holdings("ETF"))]     # not a member
    nxt = [("b1", "101", "2014-05-01", "2014-03-31", "13F-HR", "13F HOLDINGS REPORT", holdings("CCC")),
           ("b2", "102", "2014-05-02", "2014-03-31", "13F-HR", "13F HOLDINGS REPORT", holdings("CCC")),
           ("b3", "103", "2014-05-02", "2014-03-31", "13F-HR", "13F HOLDINGS REPORT", holdings("BBB"))]
    return {"2014q1_form13f.zip": zip13f(rep), "01apr2014-31may2014_form13f_0.zip": zip13f(nxt)}


def ftd_files():
    return {"cnsfails201309a.zip": zipftd([("20130905", CUSIP["AAA"], "AAA"), ("20130905", CUSIP["OLD"], "OLD.A")]),
            "cnsfails201401b_0.zip": zipftd([("20140120", CUSIP["BBB"], "BBB"), ("20140121", CUSIP["CCC"], "CCC"),
                                             ("20140121", CUSIP["ETF"], "ETF")]),
            "cnsfails201212a.zip": zipftd([("20121205", CUSIP["AAA"], "ZZZ")])}   # before 2013: not fetched


@pytest.fixture
def stored(tmp_path, monkeypatch):
    monkeypatch.setattr(sec_13f, "PAUSE_SECONDS", 0)
    http = FakeSec(reports_2014(), ftd_files())
    out = sec_13f.download(tmp_path, "someone@example.com", session=http)
    return tmp_path, http, out


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"top_n": 20} and x.spec["rules"]["f13"] == {"min_funds": 2, "park": "SPY"}
    assert validate_f13({"min_funds": 0, "park": "X", "y": 1}, ["SPY"])
    assert validate_f13({"min_funds": 2, "park": "SPY"}, ["SPY"]) == []


def test_download_parses_keeps_tables_not_zips_and_resumes(stored):
    root, _http, out = stored
    assert out == {"fetched": {"13f": 2, "ftd": 2}}
    assert not any(p.suffix == ".zip" or p.name.endswith(".part") for p in sec_13f.store_dir(root).rglob("*"))
    assert set(sec_13f.records(root, "13f")) == {"2014q1", "01apr2014-31may2014"}
    assert set(sec_13f.records(root, "ftd")) == {"201309a", "201401b"}
    t = pd.read_parquet(sec_13f.records(root, "13f")["2014q1"]["path"])
    assert set(t["accession"]) == {"a1", "a2", "a3", "a4", "a5", "a6", "a7", "a10"}   # no amendment, no notice
    a1 = t.set_index("accession").loc["a1"]
    assert a1["positions"] == 30 and a1["top_cusip"] == CUSIP["AAA"] and a1["cik"] == "101"
    again = FakeSec(reports_2014(), ftd_files())
    assert sec_13f.download(root, "someone@example.com", session=again) == {"fetched": {"13f": 0, "ftd": 0}}
    assert again.got == list(sec_13f.PAGES.values())
    assert sec_13f.input_hash(root) != sec_13f.input_hash(root / "empty")


def test_events_count_managers_whose_largest_position_it_is(stored):
    root, *_ = stored
    sessions = pd.bdate_range("2013-12-02", "2014-12-31")
    ranges = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "OLD-A-201406"],
                           "first": pd.Timestamp("2010-01-04"), "last": pd.Timestamp("2014-12-31")})
    ranges.loc[3, "last"] = pd.Timestamp("2014-06-30")
    ev, counts = sec_13f.top_events(root, sessions, ranges)
    got = {(f"{r.known:%Y-%m-%d}", r.symbol, r.value) for r in ev.itertuples()}
    # Q4 2013: deadline 2014-02-14 (Fri), known the next session; a6 filed late, a7 holds 300 stocks,
    # a10's top is not in the price data. Q1 2014: deadline 2014-05-15, known 05-16.
    assert got == {("2014-02-17", "AAA", 2.0), ("2014-02-17", "OLD-A-201406", 2.0), ("2014-02-17", "BBB", 1.0),
                   ("2014-05-16", "CCC", 2.0), ("2014-05-16", "BBB", 1.0)}
    assert counts["on_time"] == 10 and counts["managers_20_100"] == 9 and counts["mapped"] == 8
    assert counts["first_period"] == "2013-12-31" and counts["quarters"] == 2


def market(events, n=200):
    idx = pd.bdate_range("2014-01-01", periods=n)
    syms = ["AAA", "BBB", "CCC", "DDD"]
    frames = {}
    for s in ["SPY", "BIL"] + syms:
        c = np.full(n, 100.0)
        f = frame(c, c)
        f.index = idx
        frames[s] = f
    members = pd.DataFrame(True, index=idx, columns=syms)
    members.loc[:, "DDD"] = False
    ev = pd.DataFrame(events, columns=["known", "symbol", "kind", "value"])
    ev["known"] = pd.to_datetime(ev["known"])
    return MarketData(idx, frames, members, ev)


def strategy(**p):
    return FundTopStrategy(spec_id="T", spec_version_str="1", rules={"f13": {"min_funds": 2, "park": "SPY"}}, **p)


def test_buys_the_most_chosen_members_after_the_deadline_and_holds_a_quarter():
    ev = [("2014-02-17", "AAA", "f13_top", 3.0), ("2014-02-17", "BBB", "f13_top", 2.0),
          ("2014-02-17", "CCC", "f13_top", 1.0), ("2014-02-17", "DDD", "f13_top", 9.0),   # one fund; not a member
          ("2014-05-16", "CCC", "f13_top", 4.0), ("2014-05-16", "AAA", "f13_top", 2.0)]
    data = market(ev)
    res = run_backtest(strategy(top_n=3), data)
    t = res.trades
    first = t[t["date"] == pd.Timestamp("2014-02-18")]
    assert set(first.loc[first["qty"] > 0, "symbol"]) == {"AAA", "BBB"}
    assert set(t.loc[t["date"] < pd.Timestamp("2014-02-18"), "symbol"]) == {"SPY"}
    second = t[t["date"] == pd.Timestamp("2014-05-19")]
    assert "CCC" in set(second.loc[second["qty"] > 0, "symbol"]) and "BBB" in set(second.loc[second["qty"] < 0, "symbol"])
    assert set(t.loc[(t["date"] > pd.Timestamp("2014-02-18")) & (t["date"] < pd.Timestamp("2014-05-19")), "symbol"]) == set()
    sh = res.shares
    day = sh.loc["2014-03-03"]
    assert day["AAA"] > 0 and day["BBB"] > 0 and day["SPY"] > 0 and day["CCC"] == 0
    assert day["SPY"] == pytest.approx(day["AAA"], rel=0.05)   # one of three slots empty: a third in SPY
    assert leak_test(lambda **p: strategy(**p), {"top_n": 2}, data, 4, 7) == []
