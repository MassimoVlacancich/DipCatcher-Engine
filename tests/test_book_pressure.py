"""Unit tests for order book pressure indicators."""

import pytest

from dipcatcher.indicators.book_pressure import (
    compute_obi,
    compute_obi_delta,
    compute_obi_series,
    compute_weighted_obi,
)
from dipcatcher.models import MarketTick, OrderBookLevel


def _tick(bids, asks, price=100.0, ts=0.0, vol=1.0):
    """Helper to build a MarketTick quickly."""
    return MarketTick(
        timestamp=ts,
        price=price,
        volume=vol,
        bids=[OrderBookLevel(p, q) for p, q in bids],
        asks=[OrderBookLevel(p, q) for p, q in asks],
    )


class TestComputeOBI:
    """Tests for compute_obi."""

    def test_balanced_book(self):
        """Equal bid and ask quantity -> OBI = 0."""
        tick = _tick(
            bids=[(99, 10), (98, 10)],
            asks=[(101, 10), (102, 10)],
        )
        assert compute_obi(tick) == pytest.approx(0.0)

    def test_all_bids(self):
        """Only bids, no asks -> OBI = 1."""
        tick = _tick(bids=[(99, 5)], asks=[])
        assert compute_obi(tick) == pytest.approx(1.0)

    def test_all_asks(self):
        """Only asks, no bids -> OBI = -1."""
        tick = _tick(bids=[], asks=[(101, 5)])
        assert compute_obi(tick) == pytest.approx(-1.0)

    def test_empty_book(self):
        """No data -> None."""
        tick = _tick(bids=[], asks=[])
        assert compute_obi(tick) is None

    def test_bid_heavy(self):
        """More bids -> positive OBI."""
        tick = _tick(
            bids=[(99, 30)],
            asks=[(101, 10)],
        )
        # (30-10)/(30+10) = 0.5
        assert compute_obi(tick) == pytest.approx(0.5)

    def test_ask_heavy(self):
        """More asks -> negative OBI."""
        tick = _tick(
            bids=[(99, 10)],
            asks=[(101, 30)],
        )
        # (10-30)/(10+30) = -0.5
        assert compute_obi(tick) == pytest.approx(-0.5)

    def test_levels_parameter(self):
        """Only consider top N levels."""
        tick = _tick(
            bids=[(99, 5), (98, 100)],  # level 2 has huge qty
            asks=[(101, 5), (102, 100)],
        )
        # All levels: balanced (105 vs 105) -> 0
        assert compute_obi(tick) == pytest.approx(0.0)
        # Top 1 level only: still balanced (5 vs 5) -> 0
        assert compute_obi(tick, levels=1) == pytest.approx(0.0)

    def test_levels_parameter_skews(self):
        """Top-1 vs all-levels can give different results."""
        tick = _tick(
            bids=[(99, 20), (98, 5)],
            asks=[(101, 5), (102, 20)],
        )
        # Top 1: (20-5)/(20+5) = 0.6
        assert compute_obi(tick, levels=1) == pytest.approx(0.6)
        # All: (25-25)/(25+25) = 0.0
        assert compute_obi(tick) == pytest.approx(0.0)


class TestComputeWeightedOBI:
    """Tests for compute_weighted_obi."""

    def test_empty_sides(self):
        tick = _tick(bids=[], asks=[(101, 5)])
        assert compute_weighted_obi(tick) is None

        tick = _tick(bids=[(99, 5)], asks=[])
        assert compute_weighted_obi(tick) is None

    def test_symmetric_book(self):
        """Symmetric book around mid -> weighted OBI = 0."""
        tick = _tick(
            bids=[(99, 10), (98, 5)],
            asks=[(101, 10), (102, 5)],
        )
        result = compute_weighted_obi(tick)
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_closer_bids_weighted_more(self):
        """A large bid close to mid should dominate over a large ask far away.

        mid = (99 + 101) / 2 = 100
        bid weight:  10 / 1   = 10.0
        ask weights:  1 / 1 + 10 / 100 = 1.1
        weighted OBI = (10 - 1.1) / (10 + 1.1) ≈ 0.80
        """
        tick = _tick(
            bids=[(99, 10)],               # distance 1 from mid
            asks=[(101, 1), (200, 10)],    # 1 near + 10 far away
        )
        result = compute_weighted_obi(tick)
        assert result is not None
        assert result > 0.5  # heavily bid-weighted


class TestComputeOBISeries:
    """Tests for compute_obi_series."""

    def test_series_length(self):
        ticks = [
            _tick(bids=[(99, 10)], asks=[(101, 10)], ts=i)
            for i in range(5)
        ]
        result = compute_obi_series(ticks)
        assert len(result) == 5

    def test_series_values(self):
        ticks = [
            _tick(bids=[(99, 10)], asks=[(101, 10)]),  # balanced
            _tick(bids=[(99, 20)], asks=[(101, 10)]),  # bid heavy
            _tick(bids=[(99, 10)], asks=[(101, 20)]),  # ask heavy
        ]
        result = compute_obi_series(ticks)
        assert result[0] == pytest.approx(0.0)
        assert result[1] > 0
        assert result[2] < 0


class TestComputeOBIDelta:
    """Tests for compute_obi_delta."""

    def test_output_length(self):
        ticks = [
            _tick(bids=[(99, 10)], asks=[(101, 10)], ts=i)
            for i in range(10)
        ]
        result = compute_obi_delta(ticks, window=3)
        assert len(result) == 10

    def test_first_window_entries_none(self):
        ticks = [
            _tick(bids=[(99, 10)], asks=[(101, 10)], ts=i)
            for i in range(10)
        ]
        result = compute_obi_delta(ticks, window=3)
        for i in range(3):
            assert result[i] is None

    def test_increasing_bid_pressure(self):
        """If bids grow over time, delta should be positive."""
        ticks = []
        for i in range(10):
            bid_qty = 10 + i * 5  # growing bids
            ticks.append(
                _tick(bids=[(99, bid_qty)], asks=[(101, 10)], ts=i)
            )
        result = compute_obi_delta(ticks, window=3)
        # After the window, deltas should be positive (buy pressure increasing)
        for val in result[3:]:
            assert val is not None
            assert val > 0

    def test_stable_book_zero_delta(self):
        """Constant OBI -> delta = 0."""
        ticks = [
            _tick(bids=[(99, 10)], asks=[(101, 10)], ts=i)
            for i in range(10)
        ]
        result = compute_obi_delta(ticks, window=3)
        for val in result[3:]:
            assert val == pytest.approx(0.0)

    def test_reversal_detection(self):
        """Simulate a dip (sell pressure) then reversal (buy pressure returns).

        OBI goes negative then flips positive. Delta should go from
        negative (worsening) to positive (improving).
        """
        ticks = []
        # Phase 1: sell pressure building (ask qty increasing)
        for i in range(5):
            ticks.append(
                _tick(bids=[(99, 10)], asks=[(101, 10 + i * 10)], ts=i)
            )
        # Phase 2: buy pressure returning (bid qty increasing)
        for i in range(5):
            ticks.append(
                _tick(bids=[(99, 10 + i * 15)], asks=[(101, 50)], ts=5 + i)
            )

        result = compute_obi_delta(ticks, window=2)

        # Early deltas (during sell pressure build) should be negative
        early_deltas = [v for v in result[2:5] if v is not None]
        assert all(d <= 0 for d in early_deltas)

        # Later deltas (during buy pressure build) should be positive
        late_deltas = [v for v in result[7:] if v is not None]
        assert all(d > 0 for d in late_deltas)
