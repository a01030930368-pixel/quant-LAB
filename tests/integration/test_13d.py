"""D-050: activist funds' first 13D on an S&P 500 company (ACT13D-SP500): filing index, events, rule."""

import gzip
from datetime import date

import pandas as pd
import pytest

from quantlab.data import sec_13d
from quantlab.services.lab import _reads_13d, builtin_path
from quantlab.strategies.block import validate_block
from quantlab.strategies.spec import load_spec

SPEC = builtin_path("specs", "ACT13D-SP500.qls.yaml")
HEAD = ("Description:           Master Index of EDGAR Dissemination Feed\nLast Data Received:    March 31, 2014\n"
        "Comments:              webmaster@sec.gov\nAnonymous FTP:         ftp://ftp.sec.gov/edgar/\n\n\n\n\n"
        "CIK|Company Name|Form Type|Date Filed|Filename\n"
        "--------------------------------------------------------------------------------\n")


def master(rows, dashes_date=True) -> str:
    """rows: (accession, form, date, [(cik, name), ...]): one line per company the filing names."""
    out = []
    for acc, form, day, names in rows:
        d = day if dashes_date else day.replace("-", "")
        for cik, name in names:
            out.append(f"{cik}|{name}|{form}|{d}|edgar/data/{cik}/{acc}.txt")
    out.append("1999|NOISE CO|10-K|2014-01-02|edgar/data/1999/0000000000-14-000001.txt")
    return HEAD + "\n".join(out) + "\n"


class Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content


class FakeEdgar:
    def __init__(self, files: dict):
        self.files = {sec_13d.BASE + k: v for k, v in files.items()}
        self.got = []

    def get(self, url, headers=None, timeout=0):
        assert headers["User-Agent"].endswith("someone@example.com")
        self.got.append(url)
        return Resp(200, self.files[url]) if url in self.files else Resp(404)


A, B, C, OTHER = "11", "12", "13", "77"
LINKS = pd.DataFrame({"issuer_cik": [A, B, C], "ticker": ["AAA", "BBB", "CCC"],
                      "first_t": pd.to_datetime(["2009-01-02"] * 3), "last_t": pd.to_datetime(["2026-12-01"] * 3),
                      "symbol": ["AAA", "BBB", "CCC"]})


def filings():
    icahn, starboard = ("901", "ICAHN CARL C"), ("902", "STARBOARD VALUE LP")
    return {
        "2014q1": [("0001-14-1", "SC 13D", "2014-03-03", [(A, "AAA CORP"), icahn]),
                   ("0001-14-2", "SC 13D", "2014-03-03", [(B, "BBB INC"), starboard]),
                   ("0001-14-3", "SC 13D", "2014-03-04", [(C, "CCC CO"), ("903", "BIG HOLDINGS LP")]),  # not an activist
                   ("0001-14-4", "SC 13D", "2014-03-05", [(OTHER, "SMALL CO"), ("904", "ELLIOTT ASSOCIATES, L.P.")]),
                   ("0001-14-5", "SC 13D", "2014-03-06", [(A, "AAA CORP"), (B, "BBB INC"), ("905", "TRIAN FUND MANAGEMENT, L.P.")]),
                   ("0001-14-6", "SC 13D", "2014-03-07", [(C, "CCC CO"), ("906", "ELLIOTT JOHN")])],       # a person, not the fund
        "2014q2": [("0001-14-7", "SC 13D/A", "2014-06-02", [(A, "AAA CORP"), icahn])],
        "2014q3": [("0001-14-8", "SC 13D", "2014-09-02", [(A, "AAA CORP"), ("907", "ICAHN ENTERPRISES L.P.")])],  # same fund, < 1 year
        "2016q1": [("0001-16-1", "SC 13D", "2016-01-04", [(A, "AAA CORP"), icahn])],                      # > 1 year later
        "2025q1": [("0001-25-1", "SCHEDULE 13D", "2025-02-03", [(C, "CCC CO"), ("908", "JANA PARTNERS LLC")])],
    }


@pytest.fixture
def stored(tmp_path, monkeypatch):
    monkeypatch.setattr(sec_13d, "PAUSE_SECONDS", 0)
    f = filings()
    files = {"2014/QTR1/master.gz": gzip.compress(master(f["2014q1"]).encode("latin-1")),
             "2014/QTR2/master.idx": master(f["2014q2"], dashes_date=False).encode(),   # no .gz: .idx, old dates
             "2014/QTR3/master.gz": gzip.compress(master(f["2014q3"]).encode()),
             "2016/QTR1/master.gz": gzip.compress(master(f["2016q1"]).encode()),
             "2025/QTR1/master.gz": gzip.compress(master(f["2025q1"]).encode())}
    http = FakeEdgar(files)
    quarters = ["2014q1", "2014q2", "2014q3", "2016q1", "2025q1"]
    out = sec_13d.download(tmp_path, "someone@example.com", quarters=quarters, session=http)
    return tmp_path, http, out


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"hold_days": 120}
    assert x.spec["rules"]["block"] == {"kinds": ["us_13d_activist"], "min_change": 0.0, "slots": 10, "park": "SPY"}
    assert validate_block(x.spec["rules"]["block"], ["SPY", "BIL"]) == []
    assert _reads_13d(x.spec["rules"]) and not _reads_13d({"block": {"kinds": ["kr_block_first"]}})
    assert sec_13d.activist("ELLIOTT ASSOCIATES, L.P.") == "ELLIOTT" and sec_13d.activist("ELLIOTT JOHN") is None
    assert sec_13d.activist("ICAHN ENTERPRISES L.P.") == sec_13d.activist("ICAHN CARL C") == "ICAHN"


def test_quarter_list_stops_before_the_unfinished_quarter():
    q = sec_13d.quarter_list(today=date(2026, 12, 24))
    assert q[0] == "2009q1" and q[-1] == "2026q3" and len(q) == 18 * 4 - 1


def test_download_stores_13d_lines_only_and_resumes(stored):
    root, http, out = stored
    assert out == {"fetched": 5}
    assert sec_13d.BASE + "2014/QTR2/master.gz" in http.got and sec_13d.BASE + "2014/QTR2/master.idx" in http.got
    recs = sec_13d.records(root)
    assert sorted(recs) == ["2014q1", "2014q2", "2014q3", "2016q1", "2025q1"]
    q1 = pd.read_parquet(recs["2014q1"]["path"])
    assert len(q1) == 13 and set(q1["form"]) == {"SC 13D"} and q1["accession"].iloc[0] == "0001-14-1"
    q2 = pd.read_parquet(recs["2014q2"]["path"])
    assert q2["amendment"].all() and q2["filed"].iloc[0] == pd.Timestamp("2014-06-02")
    assert not list(sec_13d.store_dir(root).glob("*.gz")) and not list(sec_13d.store_dir(root).glob("*.idx"))
    again = sec_13d.download(root, "someone@example.com", quarters=sorted(recs), session=http)
    assert again == {"fetched": 0}


def test_blocked_page_is_not_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(sec_13d, "PAUSE_SECONDS", 0)
    http = FakeEdgar({"2014/QTR1/master.gz": b"<html>Request Rate Threshold Exceeded</html>"})
    with pytest.raises(RuntimeError, match="공시 목록이 아닙니다"):
        sec_13d.download(tmp_path, "someone@example.com", quarters=["2014q1"], session=http)
    assert sec_13d.records(tmp_path) == {}


def test_events_are_activists_first_13d_on_index_stocks(stored):
    root, _, _ = stored
    ev, counts = sec_13d.activist_events(root, LINKS)
    got = [(f"{k:%Y-%m-%d}", s) for k, s in zip(ev["known"], ev["symbol"])]
    assert got == [("2014-03-03", "AAA"), ("2014-03-03", "BBB"), ("2016-01-04", "AAA"), ("2025-02-03", "CCC")]
    assert set(ev["kind"]) == {sec_13d.KIND} and (ev["value"] == 1.0).all()
    assert counts["two_index_companies"] == 1 and counts["first_quarter"] == "2014q1" and counts["events"] == 4
    assert counts["filings"] == 10 and counts["activist_filings"] == 6 and counts["new"] == 4


def test_ticker_must_have_prices_on_the_filing_day(stored):
    root, _, _ = stored
    links = LINKS.assign(last_t=pd.to_datetime(["2015-01-01", "2026-12-01", "2026-12-01"]))
    ev, _ = sec_13d.activist_events(root, links)
    assert ("AAA" in set(ev.loc[ev["known"] == "2014-03-03", "symbol"])
            and not ((ev["symbol"] == "AAA") & (ev["known"] == "2016-01-04")).any())


def test_amendment_never_counts_even_after_an_empty_quarter(tmp_path, monkeypatch):
    """An empty quarter's table has no typed columns; the amendment flag must stay a real bool."""
    monkeypatch.setattr(sec_13d, "PAUSE_SECONDS", 0)
    rows = [("0002-15-1", "SC 13D/A", "2015-02-02", [(A, "AAA CORP"), ("901", "ICAHN CARL C")])]
    http = FakeEdgar({"2014/QTR4/master.gz": gzip.compress(master([]).encode()),
                      "2015/QTR1/master.gz": gzip.compress(master(rows).encode())})
    sec_13d.download(tmp_path, "someone@example.com", quarters=["2014q4", "2015q1"], session=http)
    ev, counts = sec_13d.activist_events(tmp_path, LINKS)
    assert counts["activist_filings"] == 1 and counts["new"] == 0 and ev.empty
