"""Relative Strength Index (RSI) calculation.

Implements Wilder's smoothed RSI as originally defined:
  RS  = avg_gain / avg_loss  (using exponential moving average)
  RSI = 100 - 100 / (1 + RS)

The first period uses a simple average; subsequent periods use
Wilder's smoothing: new_avg = (prev_avg * (period-1) + current) / period.
"""

from __future__ import annotations

from typing import List, Optional


def compute_rsi(prices: List[float], period: int = 14) -> List[Optional[float]]:
    """Compute RSI for a price series.

    Args:
        prices: Chronological list of prices (oldest first).
        period: Look-back window (default 14, Wilder's standard).

    Returns:
        List of RSI values, same length as *prices*.
        The first *period* entries are None (not enough data).

    Raises:
        ValueError: If period < 1 or prices has fewer than period+1 elements.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if len(prices) < period + 1:
        raise ValueError(
            f"Need at least {period + 1} prices for period={period}, "
            f"got {len(prices)}"
        )

    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]

    # Seed with simple averages over the first `period` deltas.
    gains = [d if d > 0 else 0.0 for d in deltas[:period]]
    losses = [-d if d < 0 else 0.0 for d in deltas[:period]]

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    result: List[Optional[float]] = [None] * period

    # First RSI value (at index = period, i.e. after seeing period+1 prices).
    if avg_loss == 0:
        result.append(100.0)
    else:
        rs = avg_gain / avg_loss
        result.append(100.0 - 100.0 / (1.0 + rs))

    # Wilder's smoothing for the rest.
    for i in range(period, len(deltas)):
        d = deltas[i]
        gain = d if d > 0 else 0.0
        loss = -d if d < 0 else 0.0

        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - 100.0 / (1.0 + rs))

    return result
