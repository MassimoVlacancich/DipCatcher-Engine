"""Unit tests for the RSI indicator."""

import pytest

from dipcatcher.indicators.rsi import compute_rsi


class TestComputeRSI:
    """Tests for compute_rsi."""

    def test_minimum_input_length(self):
        """Need at least period+1 prices."""
        with pytest.raises(ValueError, match="Need at least"):
            compute_rsi([1.0, 2.0], period=14)

    def test_invalid_period(self):
        with pytest.raises(ValueError, match="period must be >= 1"):
            compute_rsi([1.0, 2.0, 3.0], period=0)

    def test_output_length_matches_input(self):
        prices = list(range(1, 30))  # 29 prices
        result = compute_rsi(prices, period=14)
        assert len(result) == len(prices)

    def test_first_period_entries_are_none(self):
        prices = list(range(1, 30))
        result = compute_rsi(prices, period=14)
        for i in range(14):
            assert result[i] is None
        # First computed value should exist
        assert result[14] is not None

    def test_all_gains_gives_rsi_100(self):
        """Monotonically increasing prices -> RSI = 100."""
        prices = [float(i) for i in range(20)]
        result = compute_rsi(prices, period=5)
        for val in result:
            if val is not None:
                assert val == 100.0

    def test_all_losses_gives_rsi_0(self):
        """Monotonically decreasing prices -> RSI = 0."""
        prices = [100.0 - i for i in range(20)]
        result = compute_rsi(prices, period=5)
        for val in result:
            if val is not None:
                assert val == 0.0

    def test_equal_gains_and_losses_gives_rsi_near_50(self):
        """Alternating up/down of equal magnitude -> RSI near 50."""
        prices = []
        p = 100.0
        for i in range(30):
            prices.append(p)
            p += 1.0 if i % 2 == 0 else -1.0
        result = compute_rsi(prices, period=14)
        # After stabilizing, RSI should hover around 50
        valid = [v for v in result if v is not None]
        for v in valid:
            assert 40.0 <= v <= 60.0

    def test_rsi_bounded_0_100(self):
        """RSI must always be in [0, 100]."""
        import math

        prices = [100 + 10 * math.sin(i * 0.3) for i in range(100)]
        result = compute_rsi(prices, period=14)
        for val in result:
            if val is not None:
                assert 0.0 <= val <= 100.0

    def test_known_values_period_3(self):
        """Verify against a hand-calculated example with period=3.

        Prices: [44, 44.34, 44.09, 43.61, 44.33]
        Deltas:      +0.34,  -0.25,  -0.48,  +0.72

        First 3 deltas: +0.34, -0.25, -0.48
        avg_gain_seed = 0.34 / 3 = 0.11333...
        avg_loss_seed = (0.25 + 0.48) / 3 = 0.24333...
        RS = 0.11333 / 0.24333 = 0.46575...
        RSI_seed = 100 - 100/(1+0.46575) = 100 - 68.24 = 31.76

        Next delta: +0.72
        avg_gain = (0.11333*2 + 0.72) / 3 = 0.31555...
        avg_loss = (0.24333*2 + 0.0) / 3 = 0.16222...
        RS = 0.31555 / 0.16222 = 1.9452...
        RSI = 100 - 100/(1+1.9452) = 100 - 33.94 = 66.06
        """
        prices = [44.0, 44.34, 44.09, 43.61, 44.33]
        result = compute_rsi(prices, period=3)

        assert result[0] is None
        assert result[1] is None
        assert result[2] is None
        assert result[3] == pytest.approx(31.76, abs=0.1)
        assert result[4] == pytest.approx(66.06, abs=0.1)

    def test_period_1(self):
        """Period=1 means each RSI is based on a single delta."""
        prices = [10.0, 12.0, 11.0, 13.0]
        result = compute_rsi(prices, period=1)
        assert result[0] is None
        # +2: avg_gain=2, avg_loss=0 -> RSI=100
        assert result[1] == 100.0
        # -1: smoothed avg_gain = (2*0+0)/1=0, smoothed avg_loss=(0*0+1)/1=1 -> RSI=0
        assert result[2] == 0.0
        # +2: smoothed avg_gain=(0*0+2)/1=2, smoothed avg_loss=(1*0+0)/1=0 -> RSI=100
        assert result[3] == 100.0
