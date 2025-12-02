from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from flowanalyzer.preprocess_reference.ops import transform as mut

# ----------------- tiny config stubs -----------------


class _FlowRateCfg:
    def __init__(self, volume_columns, time_col):
        self.volume_columns = volume_columns
        self.time_col = time_col


class _InterpolateCfg:
    def __init__(self, freq=None, method=None):
        self.freq = freq
        self.method = method


class _TransformCfg:
    """Mimic the attributes and model_fields that the code references."""

    def __init__(self, calculate_flow_rate=None, interpolate=None):
        self.calculate_flow_rate = calculate_flow_rate
        self.interpolate = interpolate
        # Pydantic v2 models expose model_fields; just mimic what the code iterates over
        self.__class__.model_fields = {
            "calculate_flow_rate": None,
            "interpolate": None,
        }


# ----------------- calculate_flow_rate -----------------


def test_calculate_flow_rate_basic():
    df = pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "oil volume": [0.0, 10.0, 25.0],
        }
    )
    cfg = _FlowRateCfg(volume_columns=["oil volume"], time_col="time")

    out = mut.calculate_flow_rate(df.copy(), cfg)

    # rate = diff(volume)/diff(time) -> [NaN, 10, 15]
    assert "oil rate" in out.columns
    assert np.isnan(out["oil rate"].iloc[0])
    assert out["oil rate"].iloc[1] == pytest.approx(10.0)
    assert out["oil rate"].iloc[2] == pytest.approx(15.0)


def test_calculate_flow_rate_missing_time_raises():
    df = pd.DataFrame({"X": [0, 1, 2], "oil volume": [1, 2, 3]})
    cfg = _FlowRateCfg(volume_columns=["oil volume"], time_col="time")
    with pytest.raises(ValueError, match="DataFrame must contain specified time columns"):
        mut.calculate_flow_rate(df, cfg)


# ----------------- interpolate -----------------


def test_interpolate_by_freq_is_placeholder():
    # It's currently unimplemented (pass).
    # Replace this with real behavior tests after implementing the function.
    assert mut.interpolate_by_freq.__doc__.startswith("Resample the DataFrame")


def test_interpolate_returns_unchanged_when_params_missing():
    df = pd.DataFrame({"ts": [0, 1, 2], "v": [1.0, np.nan, 3.0]})
    cfg = _InterpolateCfg(freq=None, method=None)
    logger = MagicMock()

    out = mut.interpolate(logger, df, cfg)
    pd.testing.assert_frame_equal(out, df)
    logger.info.assert_not_called()


# ----------------- transform_reference_data orchestration -----------------


def test_transform_reference_data_runs_both_steps():
    df = pd.DataFrame({"time": [0.0, 1.0], "oil volume": [0.0, 10.0]})
    flow_cfg = _FlowRateCfg(volume_columns=["oil volume"], time_col="time")
    interp_cfg = _InterpolateCfg(freq="1S", method="linear")
    tcfg = _TransformCfg(calculate_flow_rate=flow_cfg, interpolate=interp_cfg)
    logger = MagicMock()

    # Spy on internal calls
    with (
        patch.object(mut, "calculate_flow_rate", return_value=df.copy()) as mock_flow,
        patch.object(mut, "interpolate", return_value=df.copy()) as mock_interp,
    ):
        out = mut.transform_reference_data(df, tcfg, logger)

    pd.testing.assert_frame_equal(out, df)
    mock_flow.assert_called_once()
    mock_interp.assert_called_once()
    logger.info.assert_any_call("Calculating flow rate")
    logger.info.assert_any_call("Applying interpolation")


def test_transform_reference_data_all_none_logs_and_returns_unchanged():
    df = pd.DataFrame({"time": [0, 1], "v": [1, 2]})
    tcfg = _TransformCfg(calculate_flow_rate=None, interpolate=None)

    # simple logger that records messages
    class _Spy:
        def __init__(self):
            self.messages = []

        def info(self, msg):
            self.messages.append(str(msg))

    spy = _Spy()
    out = mut.transform_reference_data(df, tcfg, spy)

    pd.testing.assert_frame_equal(out, df)
    assert any("All transform parameters are None" in m for m in spy.messages)
