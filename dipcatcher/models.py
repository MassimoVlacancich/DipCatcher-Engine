"""Data models for the DipCatcher engine.

Defines the input (market data) and output (signal) contracts.
All data flows through these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


@dataclass(frozen=True)
class OrderBookLevel:
    """A single price level in the order book."""

    price: float
    quantity: float


@dataclass(frozen=True)
class MarketTick:
    """A single point-in-time snapshot of market state.

    Attributes:
        timestamp: Unix epoch seconds (float for sub-second precision).
        price: Last trade price at this tick.
        volume: Trade volume at this tick.
        bids: Buy-side order book levels, best (highest) first.
        asks: Sell-side order book levels, best (lowest) first.
    """

    timestamp: float
    price: float
    volume: float
    bids: List[OrderBookLevel] = field(default_factory=list)
    asks: List[OrderBookLevel] = field(default_factory=list)


class Action(Enum):
    """What the engine recommends at a given tick."""

    NONE = "none"
    BUY = "buy"
    ADJUST_STOP_LOSS = "adjust_stop_loss"


@dataclass
class SignalOutput:
    """The engine's output for a single evaluation.

    Attributes:
        action: Recommended action.
        confidence: 0.0-1.0 confidence in the recommendation.
        stop_loss_price: Suggested stop-loss level (None when not applicable).
        indicators: Dict of computed indicator values for transparency.
        reasons: Human-readable explanations for the signal.
    """

    action: Action = Action.NONE
    confidence: float = 0.0
    stop_loss_price: Optional[float] = None
    indicators: dict = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
