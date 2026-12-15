"""D-047/D-048: institutions' 5% holding reports from OpenDART's filing list (BLOCK5-KR) — download, events and the rule end
to end on synthetic exchange snapshots and reports."""

import io
import zipfile
import zlib

import numpy as np
import pandas as pd
import pytest
from kr_fixtures import STOCKS, FakeKrx, Resp, corp, snapshots
from test_kr2x import FakeResponse, naver_text

from quantlab.data import dart_block, dart_open, kr_dataset, krx_open, providers
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.block import validate_block
from quantlab.strategies.spec import load_spec

END = "2021-12-30"
SPEC = builtin_path("specs", "BLOCK5-KR.qls.yaml")


def report(day: str, form: str = "약식", who: str = "국민연금공단", fix: bool = False) -> dict:
    no = f"{day.replace('-', '')}{zlib.crc32(f'{form}{who}{fix}'.encode()) % 1000000:06d}"
    return {"corp_code": "", "corp_name": "", "stock_code": "", "corp_cls": "Y",
            "report_nm": f"{'[기재정정]' if fix else ''}주식등의대량보유상황보고서({form})", "rcept_no": no,
            "flr_nm": who, "rcept_dt": day.replace("-", ""), "rm": ""}


class FakeBlockDart:
    """Answers like OpenDART: corpCode.xml and list.json (pblntf_detail_ty D001, 3 filings a page here)
    from `reports` {corp_code: rows}; `limit` list calls, then status 020."""

    PAGE = 3

    def __init__(self, reports: dict, key: str = "dart-key", limit: int | None = None) -> None:
        self.reports, self.key, self.limit, self.calls = reports, key, limit, []

    def get(self, url, params=None, headers=None, timeout=None):
        if params.get("crtfc_key") != self.key:
            return Resp(200, {"status": "010", "message": "등록되지 않은 키입니다."})
        if url.endswith("corpCode.xml"):
            items = "".join(f"<list><corp_code>{corp(c)}</corp_code><corp_name>{n}</corp_name>"
                            f"<stock_code>{c}</stock_code></list>" for c, (n, *_r) in STOCKS.items() if c != "123450")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("CORPCODE.xml", f'<?xml version="1.0" encoding="UTF-8"?><result>{items}</result>')
            r = Resp(200, {})
            r.content = buf.getvalue()
            return r
        assert url.endswith(dart_block.ENDPOINT)
        assert params["pblntf_detail_ty"] == "D001" and params["bgn_de"] == "19990101"
        if self.limit is not None and len(self.calls) >= self.limit:
            return Resp(200, {"status": "020", "message": "사용한도를 초과하였습니다."})
        self.calls.append(params["corp_code"])
        rows = sorted(self.reports.get(params["corp_code"], []), key=lambda r: r["rcept_no"], reverse=True)
        if not rows:
            return Resp(200, {"status": "013", "message": "조회된 데이타가 없습니다."})
        page = int(params["page_no"])
        pages = -(-len(rows) // self.PAGE)
        return Resp(200, {"status": "000", "message": "정상", "page_no": page, "total_page": pages,
                          "total_count": len(rows), "list": rows[(page - 1) * self.PAGE: page * self.PAGE]})


def test_rule_is_fixed_before_any_run():
    loaded = load_spec(SPEC)
    assert loaded.version == "1.1.0" and loaded.default_params == {"hold_days": 20}
    assert loaded.spec["rules"]["block"] == {"kinds": ["kr_block_first"], "min_change": 0.0, "slots": 10,
                                             "park": "069500"}
    assert validate_block({"kinds": ["x"], "min_change": -1, "slots": 0, "park": "X"}, ["069500"])
    assert validate_block({"kinds": ["kr_block_first"], "min_change": 0, "slots": 5, "park": "069500", "y": 1},
                          ["069500"])


def test_download_pages_resumes_and_events_are_new_short_form_stakes(tmp_path):
    samsung, hynix = corp("005930"), corp("000660")
    reports = {samsung: [report("2001-05-10"),                                # first ever: new
                         report("2001-07-10"),                                # same filer again: nothing
                         report("2001-07-12", fix=True),                      # correction: nothing
                         report("2003-02-10"),                                # 19 months later: new again
                         report("2003-03-10", "일반", "삼성생명보험주식회사"),  # general form: nothing
                         report("2015-03-10", who="블랙록 (주)"),               # another filer: new
                         report("2015-04-10", who="블랙록(주)"),                # the same filer spelled apart
                         report("", "약식", "x") | {"rcept_no": "x"}],      # no date
               hynix: [report("2018-02-09", who="BlackRock Fund Advisors")]}
    codes = sorted(STOCKS)
    out = dart_block.download(tmp_path, "dart-key", codes, today="2022-01-10", session=FakeBlockDart(reports, limit=3))
    assert out["fetched"] <= 3 and out["left"] == len(STOCKS) - 1 - out["fetched"] and "한도" in out["stopped"]
    assert out["unmapped"] == ["123450"]
    rest = FakeBlockDart(reports)
    out = dart_block.download(tmp_path, "dart-key", codes, today="2022-01-10", session=rest)
    assert out["left"] == 0 and rest.calls.count(samsung) in (0, 3)   # 9 filings, 3 a page
    again = FakeBlockDart(reports)
    assert dart_block.download(tmp_path, "dart-key", codes, today="2022-01-10", session=again)["fetched"] == 0
    assert again.calls == []
    assert not list(dart_open.store_dir(tmp_path).glob("*/*.json.gz"))   # apart from the KRDART files
    ev, counts = dart_block.events(tmp_path, codes)
    assert counts["reports"] == 9 and counts["short_form"] == 8 and counts["general_form"] == 1
    assert counts["corrections"] == 1 and counts["no_date"] == 1 and counts["first"] == 4
    assert counts["first_day"] == "2001-05-10" and counts["last_day"] == "2018-02-09"
    got = {(f"{r.known:%Y-%m-%d}", r.symbol, r.kind, r.owner) for r in ev.itertuples()}
    assert got == {("2001-05-10", "005930", "kr_block_first", "국민연금공단"),
                   ("2003-02-10", "005930", "kr_block_first", "국민연금공단"),
                   ("2015-03-10", "005930", "kr_block_first", "블랙록 (주)"),
                   ("2018-02-09", "000660", "kr_block_first", "BlackRock Fund Advisors")}
    assert dart_block.inputs(tmp_path) != dart_block.inputs(tmp_path / "empty")


def synthetic_reports(seed: int = 8) -> dict:
    """New stakes by different filers in the members at random sessions 2011-2021, some on the same day,
    after one old report each (2005) that is not new by 2011."""
    rng = np.random.default_rng(seed)
    days = krx_open.sessions("2011-01-03", "2021-11-30")
    out: dict[str, list] = {}
    for c in STOCKS:
        if c in ("123450", "005935", "319400"):
            continue
        out[corp(c)] = [report("2005-06-10", who="옛기관")]
        for k, d in enumerate(rng.choice(days, 14, replace=False)):
            out[corp(c)].append(report(f"{pd.Timestamp(d):%Y-%m-%d}", who=f"기관{k}"))
    shared = days[600]
    for c in list(STOCKS)[:12]:
        if corp(c) in out:
            out[corp(c)].append(report(f"{shared:%Y-%m-%d}", who="같은날기관"))
    return out


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    snaps = snapshots(end=END)[0]
    text = naver_text("069500", 0)
    mp = pytest.MonkeyPatch()
    import requests

    mp.setattr(requests, "get", lambda url, params=None, headers=None, timeout=None: FakeResponse(text))
    keys = {"krx": "good-key", "dart": "dart-key"}
    mp.setattr(providers, "get_api_key", lambda provider="tiingo": keys.get(provider))
    mp.setattr(kr_dataset, "latest_day", lambda today=None: pd.Timestamp(END))
    mp.setattr(krx_open, "PAUSE_SECONDS", 0.0)
    mp.setattr(dart_open, "PAUSE_SECONDS", 0.0)
    http = FakeKrx(snaps)
    real = krx_open.download
    mp.setattr(krx_open, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2022-06-01"})))
    dart = FakeBlockDart(synthetic_reports())
    real_block = dart_block.download
    mp.setattr(dart_block, "download", lambda *a, **k: real_block(*a, **(k | {"session": dart, "today": "2022-06-01"})))
    lab = Lab(tmp_path_factory.mktemp("block5") / "QL")
    yield lab
    lab.close()
    mp.undo()


def test_buys_after_each_new_report_and_holds_twenty_sessions(lab):
    bt = lab.quick_backtest(SPEC)
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and lab.registry.holdout_ledger() == []
    data, manifest = lab.load_dataset(e["dataset_version"])
    assert manifest["qc_fatal"] == [] and "block" in manifest["inputs"] and "dart" not in manifest["inputs"]
    assert manifest["block"]["first"] > 0 and manifest["block"]["short_form"] == manifest["block"]["reports"]
    assert manifest["block"]["first_day"] == "2005-06-10"
    new = data.events[data.events["kind"] == "kr_block_first"]
    assert len(new) and set(data.events["kind"]) == {"kr_block_first"}
    cal = data.calendar
    tr = bt.result.trades.assign(date=lambda d: pd.to_datetime(d["date"]))
    stock = tr[tr["symbol"] != "069500"]
    buys, sells = stock[stock["qty"] > 0], stock[stock["qty"] < 0]
    assert len(buys) > 20
    known = {(s, cal.get_indexer([k])[0]) for s, k in zip(new["symbol"], new["known"])}
    for r in buys.itertuples():
        i = cal.get_indexer([r.date])[0]
        assert (r.symbol, i - 1) in known                     # the session after the report
        assert data.members.at[cal[i - 1], r.symbol]          # a member that day
        later = sells[(sells["symbol"] == r.symbol) & (sells["date"] > r.date)]
        if len(later) and i + 20 < len(cal):
            out = i + 20
            while (r.symbol, out - 1) in known:                # a new report on the exit day renews it
                out += 20
            assert cal.get_indexer([later["date"].iloc[0]])[0] == out
    held = (bt.result.shares.drop(columns="069500") > 0).sum(axis=1)
    assert held.max() <= 10
    first = tr["date"].min()
    assert tr.loc[tr["symbol"] == "069500", "date"].min() == first   # parked until the first report
    # the same rule without 5% reports would need another dataset
    assert manifest["inputs"]["block"] == dart_block.inputs(lab.ws.root)


def test_dataset_versions_of_other_korean_rules_do_not_change(lab):
    loaded = load_spec(builtin_path("specs", "AUTO-KRSTK.qls.yaml"))
    assert "block" not in loaded.spec["rules"]
    _, policy = lab.policy_for(loaded)
    version = lab.ensure_spec_dataset(loaded, policy)
    _, manifest = lab.load_dataset(version)
    assert "block" not in manifest["inputs"] and manifest["block"] is None
