"""Buy likely KOSPI 200 additions before the June review and sell when index funds buy (rules block
`k200`, D-051).

    universe:
      market: KR_STOCK
      index: KRTOP300          # needs the k200 events (kr_dataset k200=True)
      symbols: ["069500"]
    rules:
      kind: declarative
      k200:
        slots: 10              # each position holds 1/slots of equity
        park: "069500"         # equity not in a position is held here
    parameters:
      max_rank: {default: 160} # a candidate's rank by average market value must be at most this

At the close of a `k200_entry` session (quantlab.data.kr_k200) the candidates with rank <= max_rank that
are index members with a close are bought from the next open, best rank first (then the code), as many
as there are slots. At the close of the `k200_exit` session everything is sold at the next open (the
second Thursday of June) and the equity goes back to the park.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from quantlab.data.kr_k200 import ENTRY, EXIT
from quantlab.strategies.base import MarketView, PartialWeights, Strategy

KEYS = ("slots", "park")


def validate_k200(cfg: Any, symbols: list[str]) -> list[str]:
    if not isinstance(cfg, dict):
        return ["rules.k200 must be a mapping"]
    errs = []
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        errs.append(f"rules.k200 needs {missing}")
    extra = set(cfg) - set(KEYS)
    if extra:
        errs.append(f"rules.k200: unknown keys {sorted(extra)}")
    v = cfg.get("slots")
    if "slots" in cfg and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
        errs.append("rules.k200.slots must be a whole number >= 1")
    if cfg.get("park") is not None and cfg.get("park") not in symbols:
        errs.append("rules.k200.park must be one of universe.symbols")
    return errs


class IndexEntryStrategy(Strategy):
    def __init__(self, *, spec_id: str, spec_version_str: str, rules: dict, **params: Any) -> None:
        super().__init__(**params)
        self.strategy_id, self.version = spec_id, spec_version_str
        self.cfg = dict(rules["k200"])
        self.max_rank = int(params.get("max_rank", 160))
        if self.max_rank < 1:
            raise ValueError("k200 max_rank must be >= 1")
        self.park_symbol = self.cfg.get("park")
        self.excess_benchmark = self.park_symbol
        self.held: set[str] = set()
        self.started = False

    def describe(self) -> dict:
        return {"strategy_id": self.strategy_id, "version": self.version, "params": self.params,
                "rules": {"k200": self.cfg}}

    def on_bar(self, view: MarketView):
        w = PartialWeights()
        park, slots = self.park_symbol, int(self.cfg["slots"])
        if not self.started and park:
            w[park] = 1.0
        self.started = True
        ev = view.event_columns(1, ("symbol", "kind", "value"))
        if not len(ev["known"]) or "kind" not in ev:
            return w or None
        today = ev["known"] == np.datetime64(view.now, "ns")
        kinds = ev["kind"][today]
        if EXIT in kinds and self.held:
            for s in self.held:
                w[s] = 0.0
            self.held = set()
            if park:
                w[park] = 1.0
        if ENTRY in kinds:
            ok = []
            for s, k, v in zip(ev["symbol"][today], kinds, ev["value"][today].astype(float)):
                if k != ENTRY or v > self.max_rank or s in self.held or s not in view.symbols or not view.is_member(s):
                    continue
                px = view.tail_values(s, 1)
                if len(px) and np.isfinite(px[-1, 3]) and px[-1, 3] > 0:
                    ok.append((v, s))
            free = slots - len(self.held)
            for _, s in sorted(ok)[:max(free, 0)]:
                w[s] = 1.0 / slots
                self.held.add(s)
            if park:
                w[park] = max(0.0, 1.0 - len(self.held) / slots)
        return w or None
