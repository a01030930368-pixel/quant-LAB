"""D-052: cheap and profitable Korean stocks (KRVALQ-KR) — OpenDART statements, events and the rule end to
end on synthetic exchange snapshots and statements."""

import io
import zipfile

import pandas as pd
import pytest
from kr_fixtures import STOCKS, FakeKrx, Resp, corp, snapshots
from test_kr2x import FakeResponse, naver_text

from quantlab.backtesting.engine import run_backtest
from quantlab.data import dart_fin, kr_dataset, krx_open, providers
from quantlab.services.lab import Lab, builtin_path
from quantlab.strategies.krvalue import validate_krvalue
from quantlab.strategies.spec import load_spec

END = "2021-12-30"
SPEC = builtin_path("specs", "KRVALQ-KR.qls.yaml")
NEGATIVE = "096770"     # equity below zero: never ranked
NO_CFS = "035420"       # separate statements only


def rows_for(code: str, year: int, reprt: str, k: int) -> list[dict]:
    day = dart_fin.deadline(year, reprt) - pd.Timedelta(days=3)
    rc = f"{day:%Y%m%d}{k:06d}"
    eq = -500 if code == NEGATIVE else 1000 + 300 * k
    out = []
    for fs in (["OFS"] if code == NO_CFS else ["CFS", "OFS"]):
        bump = 1 if fs == "CFS" else 2           # separate lines differ: the consolidated ones must win
        base = {"rcept_no": rc, "bsns_year": str(year), "corp_code": corp(code), "stock_code": code,
                "reprt_code": reprt, "fs_div": fs, "fs_nm": "연결재무제표" if fs == "CFS" else "재무제표",
                "currency": "KRW"}
        out += [base | {"sj_div": "BS", "account_nm": "자산총계", "thstrm_amount": f"{10_000 * bump:,}"},
                base | {"sj_div": "BS", "account_nm": "자본총계", "thstrm_amount": f"{eq * bump:,}"},
                base | {"sj_div": "BS", "account_nm": "부채총계", "thstrm_amount": "-"},
                base | {"sj_div": "IS", "account_nm": "영업이익", "thstrm_amount": f"{(50 + 40 * k) * bump * (1 if reprt == '11011' else 7):,}"}]
    return out


class FakeFinDart:
    def __init__(self, key="dart-key", limit=None):
        self.key, self.limit, self.calls = key, limit, []
        self.k = {c: i for i, c in enumerate(STOCKS)}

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
        assert url.endswith(dart_fin.ENDPOINT)
        if self.limit is not None and len(self.calls) >= self.limit:
            return Resp(200, {"status": "020", "message": "사용한도를 초과하였습니다."})
        corps = params["corp_code"].split(",")
        assert len(corps) <= dart_fin.BATCH
        self.calls.append((params["bsns_year"], params["reprt_code"], len(corps)))
        rows = []
        for c in corps:
            code = c[2:]
            if code in STOCKS:
                rows += rows_for(code, int(params["bsns_year"]), params["reprt_code"], self.k[code])
        return Resp(200, {"status": "000", "message": "정상", "list": rows} if rows else
                    {"status": "013", "message": "조회된 데이타가 없습니다."})


def test_rule_is_fixed_before_any_run():
    x = load_spec(SPEC)
    assert x.default_params == {"top_n": 20}
    assert x.spec["rules"]["krvalue"] == {"months": [4, 6, 9, 12], "park": "069500"}
    assert validate_krvalue({"months": [13], "park": "X"}, ["069500"])
    assert validate_krvalue({"months": [4, 6, 9, 12], "park": "069500"}, ["069500"]) == []


def test_download_batches_companies_skips_unfiled_periods_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(dart_fin, "PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(dart_fin, "BATCH", 5)
    codes = [c for c in STOCKS if c != "123450"] + ["123450"]
    http = FakeFinDart(limit=10)
    out = dart_fin.download(tmp_path, "dart-key", codes, today="2017-04-10", session=http)
    assert out["fetched"] == 10 and out["left"] > 0 and out["stopped"] and out["unmapped"] == ["123450"]
    http.limit = None
    out = dart_fin.download(tmp_path, "dart-key", codes, today="2017-04-10", session=http)
    asked = {(y, r) for y, r, _ in http.calls}
    assert ("2016", "11011") in asked and ("2017", "11013") not in asked      # Q1 2017 is due 15 May
    assert all(n <= 5 for _, _, n in http.calls) and out["left"] == 0
    # 2016's annual report is asked again until 60 days after its deadline; 2015's is final
    n = len(http.calls)
    out = dart_fin.download(tmp_path, "dart-key", codes, today="2017-04-20", session=http)
    again = {(y, r) for y, r, _ in http.calls[n:]}
    assert ("2016", "11011") in again and ("2015", "11011") not in again


def test_facts_prefer_consolidated_lines_and_annual_operating_income(tmp_path, monkeypatch):
    monkeypatch.setattr(dart_fin, "PAUSE_SECONDS", 0.0)
    dart_fin.download(tmp_path, "dart-key", list(STOCKS), today="2016-06-30", session=FakeFinDart())
    lines, counts = dart_fin.facts(tmp_path, {})
    assert counts["first_year"] == 2015 and set(lines["fact"]) == {"assets", "equity", "operating_income"}
    sam = lines[lines["stock"] == "005930"]
    assert (sam.loc[sam["fact"] == "assets", "value"] == 10_000).all()                 # CFS, not OFS
    oi = sam[sam["fact"] == "operating_income"]
    assert len(oi) == 1 and oi["end"].iloc[0] == pd.Timestamp("2015-12-31") and oi["value"].iloc[0] == 50
    assert oi["known"].iloc[0] == pd.Timestamp("2016-03-28")                          # receipt 03-27, +1 day
    nav = lines[lines["stock"] == NO_CFS]
    assert (nav.loc[nav["fact"] == "assets", "value"] == 20_000).all()                 # separate only
    q1 = sam[(sam["end"] == pd.Timestamp("2016-03-31")) & (sam["fact"] == "equity")]
    assert len(q1) == 1 and q1["known"].iloc[0] == pd.Timestamp("2016-05-13")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    snaps = snapshots(end=END)[0]
    text = naver_text("069500", 0)
    mp = pytest.MonkeyPatch()
    import requests

    mp.setattr(requests, "get", lambda url, params=None, headers=None, timeout=None: FakeResponse(text))
    mp.setattr(providers, "get_api_key", lambda provider="tiingo": {"krx": "good-key", "dart": "dart-key"}.get(provider))
    mp.setattr(kr_dataset, "latest_day", lambda today=None: pd.Timestamp(END))
    mp.setattr(krx_open, "PAUSE_SECONDS", 0.0)
    mp.setattr(dart_fin, "PAUSE_SECONDS", 0.0)
    http = FakeKrx(snaps)
    real = krx_open.download
    mp.setattr(krx_open, "download", lambda *a, **k: real(*a, **(k | {"session": http, "today": "2022-06-01"})))
    fin = FakeFinDart()
    real_fin = dart_fin.download
    mp.setattr(dart_fin, "download", lambda *a, **k: real_fin(*a, **(k | {"session": fin, "today": "2022-06-01"})))
    lab = Lab(tmp_path_factory.mktemp("krvalq") / "QL")
    yield lab
    lab.close()
    mp.undo()


def test_picks_cheap_profitable_members_after_each_deadline(lab):
    bt = lab.quick_backtest(SPEC)                    # 20 picks: more than this test index has, so park only
    e = lab.registry.experiment(bt.experiment_id)
    assert e["kind"] == "exploratory" and lab.registry.holdout_ledger() == []
    assert set(bt.result.trades["symbol"]) == {"069500"}
    data, manifest = lab.load_dataset(e["dataset_version"])
    assert manifest["qc_fatal"] == [] and "fin" in manifest["inputs"] and manifest["fin"]["first_year"] == 2015
    kinds = set(data.events["kind"])
    assert {"fact_assets", "fact_equity", "fact_operating_income", "fact_float"} <= kinds
    loaded = load_spec(SPEC)
    t = run_backtest(loaded.factory(top_n=4), data).trades
    t = t.assign(date=pd.to_datetime(t["date"]))
    buys = t[(t["symbol"] != "069500") & (t["qty"] > 0)]
    cal = data.calendar
    first = buys["date"].min()
    assert first == cal[cal.searchsorted(pd.Timestamp("2016-03-28")) + 1]     # the session after it is known
    later = buys[buys["date"] > first]
    for d in sorted(set(later["date"])):
        i = cal.get_indexer([d])[0]
        assert cal[i - 1].month in (4, 6, 9, 12) and cal[i - 2].month != cal[i - 1].month   # day after the 1st session
    assert NEGATIVE not in set(buys["symbol"])
    sh = run_backtest(loaded.factory(top_n=4), data).shares.drop(columns="069500")
    assert ((sh > 0).sum(axis=1) <= 4).all()
    assert pd.Timestamp(bt.result.trades["date"].max()) <= pd.Timestamp("2019-12-31")                     # the app's run: dev span only


def test_other_korean_rules_do_not_read_statements(lab):
    loaded = load_spec(builtin_path("specs", "K200-ENTRY-KR.qls.yaml"))
    _, policy = lab.policy_for(loaded)
    _, manifest = lab.load_dataset(lab.ensure_spec_dataset(loaded, policy))
    assert "fin" not in manifest["inputs"] and manifest["fin"] is None
