"""Order book pressure and imbalance calculations.

Core metric — Order Book Imbalance (OBI):
    OBI = (total_bid_qty - total_ask_qty) / (total_bid_qty + total_ask_qty)

Ranges from -1 (all asks, maximum sell pressure) to +1 (all bids, maximum
buy pressure).  A flip from negative to positive during a dip suggests
mounting buy-side interest that may cause a reversal.

We also provide:
- Level-weighted imbalance: weights each level by proximity to mid-price.
- Imbalance delta: rate of change of OBI over recent ticks.
"""

from __future__ import annotations

from typing import List, Optional

from dipcatcher.models import MarketTick


def compute_obi(tick: MarketTick, levels: Optional[int] = None) -> Optional[float]:
    """Compute Order Book Imbalance for a single tick.

    Args:
        tick: Market snapshot with bids and asks.
        levels: How many top levels to consider.  None = all available.

    Returns:
        OBI in [-1, 1], or None if book data is missing on both sides.
    """
    bids = tick.bids[:levels] if levels else tick.bids
    asks = tick.asks[:levels] if levels else tick.asks

    total_bid = sum(level.quantity for level in bids)
    total_ask = sum(level.quantity for level in asks)

    total = total_bid + total_ask
    if total == 0:
        return None

    return (total_bid - total_ask) / total


def compute_weighted_obi(
    tick: MarketTick, levels: Optional[int] = None
) -> Optional[float]:
    """Compute proximity-weighted Order Book Imbalance.

    Levels closer to the mid-price are weighted more heavily because they
    represent more immediate supply/demand.  Weight = 1/distance_from_mid.

    Args:
        tick: Market snapshot with bids and asks.
        levels: How many top levels to consider.  None = all available.

    Returns:
        Weighted OBI in [-1, 1], or None if book data is insufficient.
    """
    bids = tick.bids[:levels] if levels else tick.bids
    asks = tick.asks[:levels] if levels else tick.asks

    if not bids or not asks:
        return None

    mid = (bids[0].price + asks[0].price) / 2.0

    weighted_bid = 0.0
    for level in bids:
        dist = abs(mid - level.price)
        if dist == 0:
            dist = 1e-9  # avoid division by zero at mid
        weighted_bid += level.quantity / dist

    weighted_ask = 0.0
    for level in asks:
        dist = abs(level.price - mid)
        if dist == 0:
            dist = 1e-9
        weighted_ask += level.quantity / dist

    total = weighted_bid + weighted_ask
    if total == 0:
        return None

    return (weighted_bid - weighted_ask) / total


def compute_obi_series(
    ticks: List[MarketTick], levels: Optional[int] = None
) -> List[Optional[float]]:
    """Compute OBI for each tick in a series.

    Args:
        ticks: Chronological list of market snapshots.
        levels: How many top levels per tick.

    Returns:
        List of OBI values, same length as *ticks*.
    """
    return [compute_obi(tick, levels) for tick in ticks]


def compute_obi_delta(
    ticks: List[MarketTick],
    window: int = 5,
    levels: Optional[int] = None,
) -> List[Optional[float]]:
    """Compute the change in OBI over a rolling window.

    Positive delta means buy pressure is *increasing*.
    This is useful for detecting the moment sell pressure starts to fade
    and buy pressure ramps up — i.e. the reversal inflection point.

    Args:
        ticks: Chronological list of market snapshots.
        window: How many ticks back to compare.
        levels: How many top levels per tick for OBI.

    Returns:
        List same length as *ticks*.  First *window* entries are None.
    """
    obi_values = compute_obi_series(ticks, levels)
    result: List[Optional[float]] = [None] * window

    for i in range(window, len(obi_values)):
        current = obi_values[i]
        previous = obi_values[i - window]
        if current is not None and previous is not None:
            result.append(current - previous)
        else:
            result.append(None)

    return result
