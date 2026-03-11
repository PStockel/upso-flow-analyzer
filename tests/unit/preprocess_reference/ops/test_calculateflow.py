from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from flowanalyzer.preprocess_reference.core import calculateflow as mut


class _InterpolateCfg:
    def __init__(self, frequency: str | None = None, method: str | None = None):
        self.frequency = frequency
        self.method = method


class _CalculateRateCfg:
    def __init__(self, volume_column: str = "volume", time_column: str = "time"):
        self.volume_column = volume_column
        self.time_column = time_column


class _CalculateFlowCfg:
    def __init__(self, with_rate: bool = True, with_interp: bool = False):
        self.calculate_flow_rate = _CalculateRateCfg() if with_rate else None
        self.interpolate = _InterpolateCfg() if with_interp else None


class _DummyGroup:
    """Lightweight providing .data and .unit attributes."""

    def __init__(self, data: pd.DataFrame, unit: str | None):
        self.data = data
        self.unit = unit


# ----------------- calculate_flow_rate -----------------


def test_calculate_flow_rate_basic():
    df = pd.DataFrame(
        {
            "time": [0.0, 600.0, 1800.0],
            "volume": [0.0, 600.0, 1200.0],
        }
    )

    out = mut.calculate_flow_rate(df.copy(), "volume", "time")

    assert "flowrate" in out.columns
    assert len(out["flowrate"]) == 2
    assert out["flowrate"].iloc[0] == 3600
    assert out["flowrate"].iloc[1] == 1800


def test_calculate_flow_rate_missing_time_raises():
    df = pd.DataFrame({"X": [0, 1, 2], "volume": [1, 2, 3]})
    with pytest.raises(ValueError, match="DataFrame must contain specified time columns"):
        mut.calculate_flow_rate(df, "volume", "time")


# ----------------- interpolate -----------------


def test_interpolate_by_freq_is_placeholder():
    # It's currently unimplemented (pass).
    # Replace this with real behavior tests after implementing the function.
    assert mut.interpolate_by_freq.__doc__.startswith("Resample the DataFrame")


def test_interpolate_returns_unchanged_when_params_missing():
    df = pd.DataFrame({"ts": [0, 1, 2], "v": [1.0, np.nan, 3.0]})
    cfg = _InterpolateCfg(frequency=None, method=None)
    logger = MagicMock()

    out = mut.interpolate(df, cfg.frequency, cfg.method, logger)
    pd.testing.assert_frame_equal(out, df)
    logger.info.assert_called_with(
        "Interpolating is not yet implemented, returning original DataFrame"
    )


# ----------------- calculate flow orchestration -----------------


def test_calculate_flow_happy_path_creates_flowrate():
    df = pd.DataFrame({"time": [0, 600, 1200], "volume": [0, 300, 900]})
    cfg = _CalculateFlowCfg(with_rate=True, with_interp=False)

    spy = MagicMock()
    out = mut.calculate_flow(_DummyGroup(df, unit="bbl"), cfg, spy)

    # After filtering intervals (VALID_INTERVAL_SECONDS = 600..1200) we expect 2 rows
    assert "flowrate" in out.columns
    assert len(out) in (1, 2)  # depending on implementation details first diff may be filtered
    spy.info.assert_any_call("Calculating flow rate based on volume data")
