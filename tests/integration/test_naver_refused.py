"""Naver refusing the chart request (HTTP 403, 2026-12-31): the dated list serves the prices, and a lab
whose prices are already stored keeps working when both refuse."""

import pytest
from test_kr2x import FakeResponse, naver_text

from quantlab.data import providers
from quantlab.services.lab import Lab


class Refused(FakeResponse):
    status_code = 403


def dated(full: str) -> str:
    older = providers.parse_naver(full)
    rows = ",\n".join(f'["{d:%Y%m%d}", {r.open:.0f}, {r.high:.0f}, {r.low:.0f}, {r.close:.0f}, 1000, 0.0]'
                      for d, r in older.iterrows())
    return f"[['날짜', '시가', '고가', '저가', '종가', '거래량', '외국인소진율'],\n{rows}]"


def test_a_refused_chart_falls_back_to_the_dated_list(monkeypatch):
    import requests

    full = naver_text("069500", 0)
    seen = []

    def get(url, params=None, headers=None, timeout=None):
        seen.append((url, headers))
        return Refused("") if url == providers.NAVER_URL else FakeResponse(dated(full))

    monkeypatch.setattr(requests, "get", get)
    frame, raw = providers.fetch_naver("069500", "2012-01-01", "2020-12-31")
    want = providers.parse_naver(full).loc["2012-01-01":"2020-12-31", "close"]
    assert frame["close"].equals(want) and raw
    assert [u for u, _ in seen] == [providers.NAVER_URL, providers.NAVER_RANGE_URL]
    assert all(h["Referer"].startswith("https://finance.naver.com") and "Chrome" in h["User-Agent"] for _, h in seen)
    monkeypatch.setattr(requests, "get", lambda url, **k: Refused("blocked"))
    with pytest.raises(providers.ProviderError, match="403"):
        providers.fetch_naver("069500", "2012-01-01")


def test_stored_prices_are_used_when_the_source_refuses(tmp_path, monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda url, **k: FakeResponse(naver_text("069500", 0)))
    lab = Lab(tmp_path / "QL")
    try:
        first = lab.ensure_dataset(["069500"], "2012-01-01")
        real = lab.data.raw_records
        monkeypatch.setattr(lab.data, "raw_records",
                            lambda s: [r | {"fetched_at": "20261230T000000Z"} for r in real(s)])
        monkeypatch.setattr(requests, "get", lambda url, **k: Refused("blocked"))
        said = []
        again = lab.ensure_dataset(["069500"], "2012-01-01", say=said.append)
        assert again == first and any("저장된 자료" in m for m in said)
        with pytest.raises(providers.ProviderError):            # nothing stored for an earlier start
            lab.ensure_dataset(["069500"], "2005-01-01")
    finally:
        lab.close()
