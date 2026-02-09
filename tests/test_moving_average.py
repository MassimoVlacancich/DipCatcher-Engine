"""Unit tests for moving average indicators."""

import pytest

from dipcatcher.indicators.moving_average import compute_ema, compute_sma


class TestComputeSMA:
    """Tests for compute_sma."""

    def test_invalid_period(self):
        with pytest.raises(ValueError, match="period must be >= 1"):
            compute_sma([1.0], period=0)

    def test_not_enough_data(self):
        with pytest.raises(ValueError, match="Need at least"):
            compute_sma([1.0, 2.0], period=5)

    def test_output_length(self):
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_sma(prices, period=3)
        assert len(result) == len(prices)

    def test_none_before_period(self):
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_sma(prices, period=3)
        assert result[0] is None
        assert result[1] is None
        assert result[2] is not None

    def test_known_values(self):
        """SMA(3) of [1,2,3,4,5] = [None,None,2,3,4]."""
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_sma(prices, period=3)
        assert result[2] == pytest.approx(2.0)
        assert result[3] == pytest.approx(3.0)
        assert result[4] == pytest.approx(4.0)

    def test_period_1_equals_prices(self):
        """SMA(1) should be the prices themselves."""
        prices = [10.0, 20.0, 30.0]
        result = compute_sma(prices, period=1)
        assert result == [10.0, 20.0, 30.0]

    def test_period_equals_length(self):
        """SMA where period == len(prices) -> one value."""
        prices = [2.0, 4.0, 6.0]
        result = compute_sma(prices, period=3)
        assert result == [None, None, 4.0]

    def test_constant_prices(self):
        prices = [5.0] * 10
        result = compute_sma(prices, period=4)
        for v in result:
            if v is not None:
                assert v == pytest.approx(5.0)


class TestComputeEMA:
    """Tests for compute_ema."""

    def test_invalid_period(self):
        with pytest.raises(ValueError, match="period must be >= 1"):
            compute_ema([1.0], period=0)

    def test_not_enough_data(self):
        with pytest.raises(ValueError, match="Need at least"):
            compute_ema([1.0, 2.0], period=5)

    def test_output_length(self):
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_ema(prices, period=3)
        assert len(result) == len(prices)

    def test_none_before_period(self):
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_ema(prices, period=3)
        assert result[0] is None
        assert result[1] is None
        assert result[2] is not None

    def test_seed_is_sma(self):
        """The first EMA value should equal the SMA of the first `period` prices."""
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_ema(prices, period=3)
        # SMA(3) of [1,2,3] = 2.0
        assert result[2] == pytest.approx(2.0)

    def test_known_values_period_3(self):
        """Verify EMA(3) step by step.

        k = 2/(3+1) = 0.5
        Seed (SMA of [1,2,3]) = 2.0
        EMA[3] = 4*0.5 + 2.0*0.5 = 3.0
        EMA[4] = 5*0.5 + 3.0*0.5 = 4.0
        """
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_ema(prices, period=3)
        assert result[2] == pytest.approx(2.0)
        assert result[3] == pytest.approx(3.0)
        assert result[4] == pytest.approx(4.0)

    def test_ema_reacts_faster_than_sma(self):
        """After a sudden jump, EMA should be closer to the new price than SMA."""
        prices = [10.0] * 10 + [20.0]
        sma = compute_sma(prices, period=5)
        ema = compute_ema(prices, period=5)
        # At the last index, EMA should be higher (closer to 20) than SMA
        assert ema[-1] > sma[-1]

    def test_constant_prices(self):
        prices = [5.0] * 10
        result = compute_ema(prices, period=4)
        for v in result:
            if v is not None:
                assert v == pytest.approx(5.0)

    def test_period_1_equals_prices(self):
        """EMA(1) with k=1.0 should equal the prices (after seed)."""
        prices = [10.0, 20.0, 30.0]
        result = compute_ema(prices, period=1)
        # k = 2/2 = 1.0, so EMA = price
        assert result == [10.0, 20.0, 30.0]
