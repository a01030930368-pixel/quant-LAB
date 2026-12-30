"""Stocks whose prices rose least overnight, held for a month (rules block `overnight`, D-054).

    universe:
      market: KR_STOCK
      index: KRTOP300
      symbols: ["069500"]
    rules:
      kind: declarative
      overnight:
        months: [1, 2, ..., 12]  # picked at the close of the last session of these months
        window: 20               # sessions of overnight returns behind each score
        park: "069500"           # held until the first pick
    parameters:
      top_n: {default: 30}       # how many of the lowest-scoring members are held, equal weight

A stock's overnight return on a session is its open over the previous session's close, minus 1 (both
adjusted for splits); its score is the mean of the last `window` of them, with at least three quarters
present (a halted session has no open). At each pick the index members with a score and a close are
ranked from the lowest score; the `top_n` lowest are held at 1/top_n each from the next open, and
everything else is sold. Korean studies (Cheon 2020, 1998-2018; Cheon 2023, 1990-2021) find stocks with
high overnight returns trail those with low ones over the next months. The score at row t uses opens and
closes up to t only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quantlab.strategies.base import MarketView
from quantlab.strategies.lowvol import LowVolStrategy
from quantlab.strategies.stock_combo import _adjusted

KEYS = ("months", "window", "park")
WINDOWS = (20, 60)


def validate_overnight(cfg: Any, symbols: list[str]) -> list[str]:
    if not isinstance(cfg, dict):
        return ["rules.overnight must be a mapping"]
    errs = []
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        errs.append(f"rules.overnight needs {missing}")
    extra = set(cfg) - set(KEYS)
    if extra:
        errs.append(f"rules.overnight: unknown keys {sorted(extra)}")
    m = cfg.get("months")
    if not isinstance(m, list) or not m or not all(isinstance(x, int) and 1 <= x <= 12 for x in m):
        errs.append("rules.overnight.months must be a non-empty list of months 1-12")
    if "window" in cfg and cfg.get("window") not in WINDOWS:
        errs.append(f"rules.overnight.window must be one of {list(WINDOWS)}")
    if cfg.get("park") is not None and cfg.get("park") not in symbols:
        errs.append("rules.overnight.park must be one of universe.symbols")
    return errs


def build_panels(data) -> dict:
    """Mean overnight return (sessions x index stocks) for each window, membership and close."""
    syms = [s for s in data.members.columns if s in data.frames] if data.members is not None else []
    T, N = len(data.calendar), len(syms)
    O, C = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for j, s in enumerate(syms):
        O[:, j], C[:, j] = _adjusted(data.values(s))
    prev = pd.DataFrame(C).ffill().shift(1).to_numpy()     # the last close before each open
    with np.errstate(invalid="ignore", divide="ignore"):
        r = pd.DataFrame(O / prev - 1)
    p: dict[str, Any] = {"symbols": tuple(syms), "close": C}
    for n in WINDOWS:
        p[f"ovn{n}"] = r.rolling(n, min_periods=int(n * 0.75)).mean().to_numpy()
    p["member"] = (data.members.reindex(columns=syms).fillna(False).to_numpy(dtype=bool) if N
                   else np.zeros((T, 0), bool))
    return p


class OvernightStrategy(LowVolStrategy):
    def __init__(self, *, spec_id: str, spec_version_str: str, rules: dict, **params: Any) -> None:
        cfg = dict(rules["overnight"])
        super().__init__(spec_id=spec_id, spec_version_str=spec_version_str,
                         rules={"lowvol": {"months": cfg["months"], "park": cfg.get("park")}},
                         **{"top_n": 30} | params)
        self.cfg = cfg
        self.window = int(cfg["window"])

    def describe(self) -> dict:
        return {"strategy_id": self.strategy_id, "version": self.version, "params": self.params,
                "rules": {"overnight": self.cfg}}

    def _pick(self, view: MarketView) -> list[str]:
        syms = view.panel_columns(build_panels)
        score = view.panel(build_panels, f"ovn{self.window}")
        ok = view.panel(build_panels, "member") & np.isfinite(score) & np.isfinite(view.panel(build_panels, "close"))
        idx = np.flatnonzero(ok)
        if len(idx) < self.top_n:
            return []
        order = np.lexsort((np.array([syms[j] for j in idx]), score[idx]))  # weakest overnight first
        return [syms[j] for j in idx[order[:self.top_n]]]
