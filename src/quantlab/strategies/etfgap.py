"""Buy Korean ETFs trading below their NAV and sell when the gap closes (rules block `etfgap`, D-053).

    universe:
      market: KR_ETF
      index: KRETF               # domestic stock and bond ETFs with daily `etf_gap` events (etf_dataset)
      symbols: ["069500", "114260"]
    rules:
      kind: declarative
      etfgap:
        exit_gap: 0.001          # sell once close / NAV - 1 >= -exit_gap
        max_hold: 5              # or this many sessions after the entry fill
        slots: 10                # each position holds 1/slots of equity
        park: "114260"           # equity not in a position is held here
    parameters:
      min_gap: {default: 0.005}  # buy when close / NAV - 1 <= -min_gap

At each close: a held ETF whose gap that session is at least -exit_gap, or that has been held max_hold
sessions, is sold at the next open (an ETF at its limit that still signals an entry is kept for another
max_hold sessions instead). Then members with a gap at most -min_gap that are not held are bought at the
next open, the deepest discount first (then the code), as many as there are free slots.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from quantlab.data.etf_dataset import GAP
from quantlab.strategies.base import MarketView, PartialWeights, Strategy

KEYS = ("exit_gap", "max_hold", "slots", "park")


def validate_etfgap(cfg: Any, symbols: list[str]) -> list[str]:
    if not isinstance(cfg, dict):
        return ["rules.etfgap must be a mapping"]
    errs = []
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        errs.append(f"rules.etfgap needs {missing}")
    extra = set(cfg) - set(KEYS)
    if extra:
        errs.append(f"rules.etfgap: unknown keys {sorted(extra)}")
    for k in ("max_hold", "slots"):
        v = cfg.get(k)
        if k in cfg and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
            errs.append(f"rules.etfgap.{k} must be a whole number >= 1")
    v = cfg.get("exit_gap")
    if "exit_gap" in cfg and (not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v < 0.1):
        errs.append("rules.etfgap.exit_gap must be a number in [0, 0.1)")
    if cfg.get("park") is not None and cfg.get("park") not in symbols:
        errs.append("rules.etfgap.park must be one of universe.symbols")
    return errs


class EtfGapStrategy(Strategy):
    def __init__(self, *, spec_id: str, spec_version_str: str, rules: dict, **params: Any) -> None:
        super().__init__(**params)
        self.strategy_id, self.version = spec_id, spec_version_str
        self.cfg = dict(rules["etfgap"])
        self.min_gap = float(params.get("min_gap", 0.005))
        if not 0 < self.min_gap < 0.1:
            raise ValueError("etfgap min_gap must be in (0, 0.1)")
        self.park_symbol = self.cfg.get("park")
        self.held: dict[str, int] = {}
        self.started = False

    def describe(self) -> dict:
        return {"strategy_id": self.strategy_id, "version": self.version, "params": self.params,
                "rules": {"etfgap": self.cfg}}

    def _gaps(self, view: MarketView) -> dict[str, float]:
        ev = view.event_columns(1, ("symbol", "kind", "value"))
        if not len(ev["known"]) or not {"symbol", "kind", "value"} <= set(ev):
            return {}
        today = (ev["known"] == np.datetime64(view.now, "ns")) & (ev["kind"] == GAP)
        return dict(zip(ev["symbol"][today], ev["value"][today].astype(float)))

    def on_bar(self, view: MarketView):
        slots, park = int(self.cfg["slots"]), self.cfg.get("park")
        exit_gap, max_hold = float(self.cfg["exit_gap"]), int(self.cfg["max_hold"])
        gaps = self._gaps(view)
        signal = {s for s, v in gaps.items() if v <= -self.min_gap and s in view.symbols and view.is_member(s)}
        exits = []
        for s in list(self.held):
            self.held[s] += 1
            g = gaps.get(s)
            if g is not None and g >= -exit_gap:
                exits.append(s)
            elif self.held[s] >= max_hold:
                if s in signal:
                    self.held[s] = 0
                else:
                    exits.append(s)
        for s in exits:
            del self.held[s]
        free = slots - len(self.held)
        cands = []
        for s in signal - set(self.held) - set(exits):
            px = view.tail_values(s, 1)
            if len(px) and np.isfinite(px[-1, 3]) and px[-1, 3] > 0:
                cands.append((gaps[s], s))
        picks = sorted(cands)[:max(free, 0)]
        w = PartialWeights()
        for s in exits:
            w[s] = 0.0
        for _, s in picks:
            w[s] = 1.0 / slots
            self.held[s] = 0
        if park and (exits or picks or not self.started):
            w[park] = max(0.0, 1.0 - len(self.held) / slots)
        self.started = True
        return w or None
