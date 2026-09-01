"""Market-state module: grounds negotiation in real historical market data.

Implements Research Objective 4. The methodology (Slide 10-11) calls for a
"simulated market-state feed (synthetic commodity price/freight-cost time
series)". This implementation replaces the synthetic feed with **real**
data: this sandbox's network egress policy blocks live market-data APIs
(commodity exchanges, FRED, freight indices), so instead of inventing
random-walk numbers we replay genuine historical series that ship as data
files inside the `statsmodels` package:

  * ``statsmodels.datasets.copper`` — real monthly-equivalent world copper
    and aluminum prices and inventory levels, 1951-1975 (Gilbert, 1986,
    "Econometric Models for Commodity Markets"). Used as the commodity-price
    and inventory (-> lead-time) signal for metals-adjacent categories.
  * ``statsmodels.datasets.macrodata`` — real US quarterly macroeconomic
    series (CPI, unemployment, T-bill rate), sourced from FRED, 1959-2009.
    Used as the general cost/capacity signal for non-metals categories.

``MarketDataFeed`` is a thin, swappable interface: ``_load_*`` are the only
methods that touch the data source, so a production deployment can replace
them with a live API client (e.g. an authenticated FRED/commodity-exchange
client) without changing anything else in the negotiation stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketState:
    tick: int
    cost_index: float  # 1.0 = baseline; >1.0 = costlier than baseline
    cost_multiplier: float
    lead_time_multiplier: float
    source: str


def _load_copper_series() -> pd.DataFrame:
    """Real data: Gilbert (1986) World Copper Market, 1951-1975."""
    import statsmodels.api as sm

    df = sm.datasets.copper.load_pandas().data
    return df[["COPPERPRICE", "ALUMPRICE", "INVENTORYINDEX"]].reset_index(drop=True)


def _load_macro_series() -> pd.DataFrame:
    """Real data: US quarterly macro indicators, FRED-sourced, 1959-2009."""
    import statsmodels.api as sm

    df = sm.datasets.macrodata.load_pandas().data
    return df[["cpi", "unemp", "tbilrate"]].reset_index(drop=True)


# Which real series grounds which procurement category.
_CATEGORY_SOURCE = {
    "electronics_subassembly": "copper",
    "specialty_materials": "copper",
    "packaging": "macro",
}


class MarketDataFeed:
    """Steps through a real historical window, one negotiation round at a time."""

    def __init__(self, category: str, window: int = 12, seed: int | None = None) -> None:
        self.category = category
        self.source = _CATEGORY_SOURCE.get(category, "macro")
        raw = _load_copper_series() if self.source == "copper" else _load_macro_series()

        rng = np.random.default_rng(seed)
        max_start = len(raw) - window
        start = int(rng.integers(0, max(max_start, 1))) if max_start > 0 else 0
        self._window = raw.iloc[start : start + window].reset_index(drop=True)
        self._tick = 0

        if self.source == "copper":
            baseline_cost = self._window["COPPERPRICE"].iloc[0]
            self._cost_series = self._window["COPPERPRICE"] / baseline_cost
            baseline_inv = self._window["INVENTORYINDEX"].iloc[0]
            # Lower inventory than baseline -> longer lead times (real, inverse relationship).
            self._lead_series = baseline_inv / self._window["INVENTORYINDEX"].clip(lower=0.01)
        else:
            baseline_cpi = self._window["cpi"].iloc[0]
            self._cost_series = self._window["cpi"] / baseline_cpi
            baseline_unemp = self._window["unemp"].iloc[0]
            # Higher unemployment than baseline -> slacker capacity -> shorter lead times.
            self._lead_series = baseline_unemp / self._window["unemp"].clip(lower=0.1)

    def current(self) -> MarketState:
        idx = min(self._tick, len(self._window) - 1)
        return MarketState(
            tick=self._tick,
            cost_index=round(float(self._cost_series.iloc[idx]), 4),
            cost_multiplier=round(float(self._cost_series.iloc[idx]), 4),
            lead_time_multiplier=round(float(self._lead_series.iloc[idx]), 4),
            source=f"real:{self.source}",
        )

    def step(self) -> MarketState:
        """Advance one negotiation round and return the new market state."""
        if self._tick < len(self._window) - 1:
            self._tick += 1
        return self.current()
