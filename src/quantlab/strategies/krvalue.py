"""Cheap and profitable Korean stocks, changed four times a year (rules block `krvalue`, D-052).

    universe:
      market: KR_STOCK
      index: KRTOP300            # needs the statement events (kr_dataset fin=True)
      symbols: ["069500"]
    rules:
      kind: declarative
      krvalue:
        months: [4, 6, 9, 12]    # picked at the close of the first session of these months
        park: "069500"           # held until the first pick
    parameters:
      top_n: {default: 20}

Score as VALQ-SP500 (quantlab.strategies.valueq): percentile rank of book-to-market plus percentile
rank of profit to assets, among members with both. For Korea (quantlab.data.dart_fin):
    book-to-market    = total equity of the latest report / market value
    market value      = the exchange's market value at the last month end x the price change since
    profit to assets  = operating income / total assets, both of the latest annual report
Values are known the day after DART received the report. The first session of April, June, September
and December comes right after the annual (end of March) and quarterly (mid May, August, November)
filing deadlines.
"""

from __future__ import annotations

from typing import Any

from quantlab.strategies.base import MarketView
from quantlab.strategies.valueq import ValueQualityStrategy, panels_for, validate_value

KINDS = ("fact_assets", "fact_equity", "fact_operating_income", "fact_float")


def validate_krvalue(cfg: Any, symbols: list[str]) -> list[str]:
    return [e.replace("rules.value", "rules.krvalue") for e in validate_value(cfg, symbols)]


def kr_panels(data) -> dict:
    return panels_for(data, KINDS)


class KrValueStrategy(ValueQualityStrategy):
    panels = staticmethod(kr_panels)

    def __init__(self, *, spec_id: str, spec_version_str: str, rules: dict, **params: Any) -> None:
        super().__init__(spec_id=spec_id, spec_version_str=spec_version_str, rules={"value": rules["krvalue"]},
                         **({"top_n": 20} | params))
        self.cfg = dict(rules["krvalue"])
        self.params = dict(params)

    def describe(self) -> dict:
        return {"strategy_id": self.strategy_id, "version": self.version, "params": self.params,
                "rules": {"krvalue": self.cfg}}

    def _due(self, view: MarketView) -> bool:
        prev = view.previous_session()
        return view.now.month in self.cfg["months"] and (prev is None or prev.month != view.now.month)
