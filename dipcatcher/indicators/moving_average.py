"""Moving average calculations: SMA and EMA.

SMA (Simple Moving Average):
    Average of the last *period* values.

EMA (Exponential Moving Average):
    Uses a smoothing multiplier k = 2 / (period + 1).
    Seeded with the SMA of the first *period* values, then:
        EMA_t = price_t * k + EMA_{t-1} * (1 - k)
"""

from __future__ import annotations

from typing import List, Optional


def compute_sma(prices: List[float], period: int = 20) -> List[Optional[float]]:
    """Compute Simple Moving Average for a price series.

    Args:
        prices: Chronological list of prices (oldest first).
        period: Look-back window.

    Returns:
        List same length as *prices*.  First *period-1* entries are None.

    Raises:
        ValueError: If period < 1 or not enough data.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if len(prices) < period:
        raise ValueError(
            f"Need at least {period} prices for period={period}, "
            f"got {len(prices)}"
        )

    result: List[Optional[float]] = [None] * (period - 1)
    window_sum = sum(prices[:period])
    result.append(window_sum / period)

    for i in range(period, len(prices)):
        window_sum += prices[i] - prices[i - period]
        result.append(window_sum / period)

    return result


def compute_ema(prices: List[float], period: int = 20) -> List[Optional[float]]:
    """Compute Exponential Moving Average for a price series.

    The EMA is seeded with the SMA of the first *period* values.

    Args:
        prices: Chronological list of prices (oldest first).
        period: Look-back window.

    Returns:
        List same length as *prices*.  First *period-1* entries are None.

    Raises:
        ValueError: If period < 1 or not enough data.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if len(prices) < period:
        raise ValueError(
            f"Need at least {period} prices for period={period}, "
            f"got {len(prices)}"
        )

    k = 2.0 / (period + 1)
    result: List[Optional[float]] = [None] * (period - 1)

    # Seed: SMA of first `period` prices.
    ema = sum(prices[:period]) / period
    result.append(ema)

    for i in range(period, len(prices)):
        ema = prices[i] * k + ema * (1.0 - k)
        result.append(ema)

    return result
