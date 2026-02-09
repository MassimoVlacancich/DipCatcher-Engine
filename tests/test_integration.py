"""Integration tests: feed realistic market data through all indicators.

These tests simulate a dip-and-bounce scenario and verify that the
indicators produce coherent, directionally correct outputs when
used together.
"""

import math

from dipcatcher.indicators.book_pressure import (
    compute_obi_delta,
    compute_obi_series,
)
from dipcatcher.indicators.moving_average import compute_ema, compute_sma
from dipcatcher.indicators.rsi import compute_rsi
from dipcatcher.models import MarketTick, OrderBookLevel


def _generate_dip_scenario(
    n_ticks: int = 200,
    base_price: float = 40000.0,
    dip_start: int = 80,
    dip_bottom: int = 120,
    dip_depth_pct: float = 0.08,
) -> list[MarketTick]:
    """Generate a synthetic BTC-like price series with a dip and bounce.

    Phases:
        0..dip_start:       Stable/slight uptrend
        dip_start..dip_bottom: Sharp sell-off (dip)
        dip_bottom..end:    Recovery / bounce

    Order book evolves accordingly:
        - During sell-off: ask pressure dominates
        - At bottom: bids start mounting
        - During recovery: bid pressure dominates
    """
    ticks = []
    dip_end = dip_bottom + (dip_bottom - dip_start)  # symmetric recovery

    for i in range(n_ticks):
        t = float(i)

        # --- Price ---
        if i < dip_start:
            # Gentle uptrend with noise
            price = base_price + i * 5 + 20 * math.sin(i * 0.5)
        elif i < dip_bottom:
            # Sharp sell-off
            progress = (i - dip_start) / (dip_bottom - dip_start)
            drop = base_price * dip_depth_pct * progress
            price = (base_price + dip_start * 5) - drop + 10 * math.sin(i)
        elif i < dip_end:
            # Bounce / recovery
            bottom = (base_price + dip_start * 5) - base_price * dip_depth_pct
            progress = (i - dip_bottom) / (dip_end - dip_bottom)
            recovery = base_price * dip_depth_pct * 0.6 * progress
            price = bottom + recovery + 10 * math.sin(i)
        else:
            # Post-recovery plateau
            plateau = (
                (base_price + dip_start * 5)
                - base_price * dip_depth_pct
                + base_price * dip_depth_pct * 0.6
            )
            price = plateau + 5 * math.sin(i * 0.3)

        # --- Order book ---
        spread = 5.0
        mid = price

        if i < dip_start:
            bid_qty, ask_qty = 50.0, 50.0
        elif i < dip_bottom:
            # Sell pressure builds during dip
            progress = (i - dip_start) / (dip_bottom - dip_start)
            bid_qty = 50.0 - 30.0 * progress
            ask_qty = 50.0 + 40.0 * progress
        elif i < dip_bottom + 10:
            # Bottom zone: bids start mounting
            progress = (i - dip_bottom) / 10
            bid_qty = 20.0 + 60.0 * progress
            ask_qty = 90.0 - 50.0 * progress
        else:
            # Recovery: bid pressure dominates
            bid_qty = 70.0
            ask_qty = 35.0

        bids = [
            OrderBookLevel(mid - spread * (j + 1), bid_qty / (j + 1))
            for j in range(5)
        ]
        asks = [
            OrderBookLevel(mid + spread * (j + 1), ask_qty / (j + 1))
            for j in range(5)
        ]

        ticks.append(
            MarketTick(
                timestamp=t,
                price=price,
                volume=100.0 + 20 * math.sin(i * 0.1),
                bids=bids,
                asks=asks,
            )
        )

    return ticks


class TestDipScenarioIntegration:
    """Feed a dip scenario through all indicators and check coherence."""

    def setup_method(self):
        self.ticks = _generate_dip_scenario()
        self.prices = [t.price for t in self.ticks]

    def test_rsi_drops_during_dip(self):
        """RSI should fall into oversold territory during the dip."""
        rsi = compute_rsi(self.prices, period=14)

        # During the dip (ticks 80-120), RSI should drop below 30
        dip_rsi = [v for v in rsi[90:120] if v is not None]
        min_rsi = min(dip_rsi)
        assert min_rsi < 30, f"Expected RSI < 30 during dip, got min {min_rsi}"

    def test_rsi_recovers_after_bounce(self):
        """RSI should recover above 30 after the bounce begins."""
        rsi = compute_rsi(self.prices, period=14)
        # Post-bounce (ticks 140+), RSI should be back above 30
        post_bounce_rsi = [v for v in rsi[140:] if v is not None]
        assert len(post_bounce_rsi) > 0
        avg_rsi = sum(post_bounce_rsi) / len(post_bounce_rsi)
        assert avg_rsi > 40, f"Expected RSI > 40 post-bounce, got avg {avg_rsi}"

    def test_price_below_sma_during_dip(self):
        """Price should drop below SMA during the dip (confirming the dip)."""
        sma = compute_sma(self.prices, period=20)

        below_count = 0
        for i in range(100, 130):
            if sma[i] is not None:
                if self.prices[i] < sma[i]:
                    below_count += 1

        assert below_count > 15, (
            f"Expected price below SMA for most of dip, "
            f"only {below_count}/30 ticks"
        )

    def test_ema_reacts_faster_to_dip(self):
        """EMA should drop faster than SMA at the start of the dip."""
        sma = compute_sma(self.prices, period=20)
        ema = compute_ema(self.prices, period=20)

        # Mid-dip: EMA should be lower than SMA (reacted faster to the drop)
        ema_lower_count = 0
        for i in range(95, 120):
            if sma[i] is not None and ema[i] is not None:
                if ema[i] < sma[i]:
                    ema_lower_count += 1

        assert ema_lower_count > 10, (
            f"Expected EMA < SMA during dip, only {ema_lower_count}/25 ticks"
        )

    def test_obi_negative_during_dip(self):
        """OBI should be negative (sell pressure) during the dip."""
        obi = compute_obi_series(self.ticks)

        dip_obi = [v for v in obi[90:120] if v is not None]
        negative_count = sum(1 for v in dip_obi if v < 0)
        assert negative_count > len(dip_obi) * 0.8, (
            f"Expected mostly negative OBI during dip, got "
            f"{negative_count}/{len(dip_obi)} negative"
        )

    def test_obi_positive_during_recovery(self):
        """OBI should flip positive during recovery."""
        obi = compute_obi_series(self.ticks)

        recovery_obi = [v for v in obi[135:] if v is not None]
        positive_count = sum(1 for v in recovery_obi if v > 0)
        assert positive_count > len(recovery_obi) * 0.8, (
            f"Expected mostly positive OBI during recovery, got "
            f"{positive_count}/{len(recovery_obi)} positive"
        )

    def test_obi_delta_detects_reversal_inflection(self):
        """OBI delta should turn positive around the bottom, indicating
        the moment buy pressure starts overtaking sell pressure."""
        delta = compute_obi_delta(self.ticks, window=5)

        # Around tick 120-130 (just after bottom), delta should be positive
        post_bottom_deltas = [v for v in delta[120:140] if v is not None]
        positive_count = sum(1 for v in post_bottom_deltas if v > 0)
        assert positive_count > len(post_bottom_deltas) * 0.5, (
            f"Expected positive OBI delta after bottom, got "
            f"{positive_count}/{len(post_bottom_deltas)} positive"
        )

    def test_all_indicators_coherent_at_bottom(self):
        """At the dip bottom (tick ~120), all signals should align:
        - RSI oversold (< 35)
        - Price below SMA
        - OBI negative but delta turning positive
        """
        rsi = compute_rsi(self.prices, period=14)
        sma = compute_sma(self.prices, period=20)
        obi = compute_obi_series(self.ticks)
        obi_d = compute_obi_delta(self.ticks, window=5)

        # Check at tick 120 (the bottom)
        idx = 120
        assert rsi[idx] is not None and rsi[idx] < 35, (
            f"RSI should be oversold at bottom, got {rsi[idx]}"
        )
        assert sma[idx] is not None and self.prices[idx] < sma[idx], (
            "Price should be below SMA at bottom"
        )
        assert obi[idx] is not None and obi[idx] < 0, (
            f"OBI should still be negative at bottom, got {obi[idx]}"
        )

        # But OBI delta should be turning positive shortly after
        nearby_deltas = [v for v in obi_d[120:130] if v is not None]
        assert any(d > 0 for d in nearby_deltas), (
            "OBI delta should turn positive near the bottom"
        )
