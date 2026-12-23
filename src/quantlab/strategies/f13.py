"""Buy the stocks that the most fund managers hold as their largest position (rules block `f13`, D-049).

    universe:
      market: US_STOCK
      index: SP500
      symbols: [SPY, BIL]
    rules:
      kind: declarative
      f13:
        min_funds: 2            # a stock needs at least this many managers holding it as their largest
        park: SPY               # weight not in a stock (before the first pick, or too few picks)
    parameters:
      top_n: {default: 20}      # how many stocks are held, 1/top_n each

The events (`f13_top`, quantlab.data.sec_13f) are dated the first session after each quarter's 13F
filing deadline; value = how many managers with 20-100 positions reported the stock as their largest.
At the close of that session the index members with a close and at least `min_funds` managers are
ranked by that count (then the symbol, for a fixed order); the best `top_n` are held at 1/top_n each
from the next open, everything else is sold, and what is left goes to `park`. The basket is kept until
the next quarter's event session; a stock that leaves the index is kept until then.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from quantlab.strategies.base import MarketView, PartialWeights, Strategy

KEYS = ("min_funds", "park")
KIND = "f13_top"


def validate_f13(cfg: Any, symbols: list[str]) -> list[str]:
    if not isinstance(cfg, dict):
        return ["rules.f13 must be a mapping"]
    errs = []
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        errs.append(f"rules.f13 needs {missing}")
    extra = set(cfg) - set(KEYS)
    if extra:
        errs.append(f"rules.f13: unknown keys {sorted(extra)}")
    v = cfg.get("min_funds")
    if "min_funds" in cfg and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
        errs.append("rules.f13.min_funds must be a whole number >= 1")
    if cfg.get("park") is not None and cfg.get("park") not in symbols:
        errs.append("rules.f13.park must be one of universe.symbols")
    return errs


class FundTopStrategy(Strategy):
    def __init__(self, *, spec_id: str, spec_version_str: str, rules: dict, **params: Any) -> None:
        super().__init__(**params)
        self.strategy_id, self.version = spec_id, spec_version_str
        self.cfg = dict(rules["f13"])
        self.top_n = int(params.get("top_n", 20))
        if self.top_n < 1:
            raise ValueError("f13 top_n must be >= 1")
        self.park_symbol = self.cfg.get("park")
        self.excess_benchmark = self.park_symbol
        self.held: set[str] = set()
        self.started = False

    def describe(self) -> dict:
        return {"strategy_id": self.strategy_id, "version": self.version, "params": self.params,
                "rules": {"f13": self.cfg}}

    def _pick(self, view: MarketView) -> list[str] | None:
        ev = view.event_columns(1, ("symbol", "kind", "value"))
        if not len(ev["known"]) or "kind" not in ev:
            return None
        today = (ev["known"] == np.datetime64(view.now, "ns")) & (ev["kind"] == KIND)
        if not today.any():
            return None
        best: dict[str, float] = {}
        for s, v in zip(ev["symbol"][today], ev["value"][today].astype(float)):
            best[s] = max(best.get(s, 0.0), v)
        ok = []
        for s, v in best.items():
            if v < int(self.cfg["min_funds"]) or s not in view.symbols or not view.is_member(s):
                continue
            px = view.tail_values(s, 1)
            if len(px) and np.isfinite(px[-1, 3]) and px[-1, 3] > 0:
                ok.append((v, s))
        return [s for _, s in sorted(ok, key=lambda x: (-x[0], x[1]))[:self.top_n]]

    def on_bar(self, view: MarketView):
        w = PartialWeights()
        park = self.park_symbol
        if not self.started and park:
            w[park] = 1.0
        self.started = True
        picks = self._pick(view)
        if picks is None:
            return w or None
        for s in self.held - set(picks):
            w[s] = 0.0
        for s in picks:
            w[s] = 1.0 / self.top_n
        if park:
            w[park] = 1.0 - len(picks) / self.top_n
        self.held = set(picks)
        return w
