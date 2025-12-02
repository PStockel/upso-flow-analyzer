import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


# ---------- tiny helper for a fake Dagster context ----------
def make_context(*, resources=None, job_name="test-job"):
    log = MagicMock()
    res_ns = SimpleNamespace(**(resources or {}))
    return SimpleNamespace(log=log, resources=res_ns, job_name=job_name)


# ---------- fixture: neutralize @asset and import module-under-test ----------
@pytest.fixture
def mut(monkeypatch):
    """
    Make dagster.asset a no-op so the decorated functions become plain callables.
    Then import (reload) the assets module under test.
    """
    import dagster

    def noop_asset(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator

    # neutralize BEFORE importing the module under test
    monkeypatch.setattr(dagster, "asset", noop_asset, raising=False)

    # <<< UPDATE THIS PATH IF NEEDED >>>
    import flowanalyzer.preprocess_reference.assets as assets_module

    importlib.reload(assets_module)
    return assets_module


# ---------- common fixtures ----------
@pytest.fixture
def sample_df():
    return pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})


@pytest.fixture
def reference_pipeline_mock():
    """
    Provides a resource with the four config getters your assets call.
    Each returns a plain object (namespace) so we can pass it through to the ops.
    """
    return SimpleNamespace(
        get_standardize_config=lambda: SimpleNamespace(name="std_cfg"),
        get_filter_config=lambda: SimpleNamespace(name="flt_cfg"),
        get_transform_config=lambda: SimpleNamespace(name="xform_cfg"),
        get_group_config=lambda: SimpleNamespace(name="grp_cfg"),
        get_cleaned_reference_output_config=lambda: SimpleNamespace(name="out_cfg"),
    )


# -------------------- tests --------------------


def test_reference_standardized(mut, sample_df, reference_pipeline_mock):
    ctx = make_context(resources={"reference_pipeline": reference_pipeline_mock})
    reference_raw = {"a": sample_df, "b": sample_df.copy()}

    with patch.object(
        mut, "standardize_reference_data", side_effect=[sample_df, sample_df]
    ) as mock_std:
        out = mut.reference_standardized(ctx, reference_raw)

    # output mirrors input keys, values are results from op
    assert set(out.keys()) == {"a", "b"}
    pd.testing.assert_frame_equal(out["a"], sample_df)

    # op called with correct args + config from resource
    assert mock_std.call_count == 2
    for call in mock_std.call_args_list:
        assert call.kwargs["standardize_config"].name == "std_cfg"
        assert call.kwargs["logger"] is ctx.log

    ctx.log.info.assert_called()


def test_reference_filtered(mut, sample_df, reference_pipeline_mock):
    ctx = make_context(resources={"reference_pipeline": reference_pipeline_mock})
    reference_standardized = {"a": sample_df, "b": sample_df.copy()}

    with patch.object(
        mut, "filter_reference_data", side_effect=[sample_df, sample_df]
    ) as mock_filter:
        out = mut.reference_filtered(ctx, reference_standardized)

    assert set(out.keys()) == {"a", "b"}
    pd.testing.assert_frame_equal(out["b"], sample_df)

    assert mock_filter.call_count == 2
    for call in mock_filter.call_args_list:
        assert call.kwargs["filter_config"].name == "flt_cfg"
        assert call.kwargs["logger"] is ctx.log

    ctx.log.info.assert_called()


def test_reference_transformed(mut, sample_df, reference_pipeline_mock):
    ctx = make_context(resources={"reference_pipeline": reference_pipeline_mock})
    reference_filtered = {"k": sample_df}

    with patch.object(mut, "transform_reference_data", return_value=sample_df) as mock_xform:
        out = mut.reference_transformed(ctx, reference_filtered)

    assert list(out.keys()) == ["k"]
    pd.testing.assert_frame_equal(out["k"], sample_df)

    mock_xform.assert_called_once()
    call = mock_xform.call_args
    assert call.kwargs["transform_config"].name == "xform_cfg"
    assert call.kwargs["logger"] is ctx.log

    ctx.log.info.assert_called()


def test_reference_grouped(mut, sample_df, reference_pipeline_mock):
    ctx = make_context(resources={"reference_pipeline": reference_pipeline_mock})
    # two inputs: produce two group dicts and ensure merged correctly
    reference_transformed = {"A": sample_df.iloc[:2], "B": sample_df.iloc[2:]}

    grouped_a = {"A_2025-01-01": sample_df.iloc[:2]}
    grouped_b = {"B_2025-01-02": sample_df.iloc[2:]}

    with patch.object(
        mut, "group_reference_data", side_effect=[grouped_a, grouped_b]
    ) as mock_group:
        out = mut.reference_grouped(ctx, reference_transformed)

    assert set(out.keys()) == {"A_2025-01-01", "B_2025-01-02"}
    pd.testing.assert_frame_equal(out["A_2025-01-01"], sample_df.iloc[:2])
    pd.testing.assert_frame_equal(out["B_2025-01-02"], sample_df.iloc[2:])

    # verify prefix and config usage
    calls = mock_group.call_args_list
    assert calls[0].kwargs["prefix"] == "A"
    assert calls[1].kwargs["prefix"] == "B"
    for call in calls:
        assert call.kwargs["grouping_config"].name == "grp_cfg"
        assert call.kwargs["logger"] is ctx.log

    ctx.log.info.assert_called()


def test_reference_output(mut, sample_df, reference_pipeline_mock):
    # include both pipeline + output storage resources
    reference_output_storage = SimpleNamespace()
    ctx = make_context(
        resources={
            "reference_pipeline": reference_pipeline_mock,
            "reference_output_storage": reference_output_storage,
        },
        job_name="job-42",
    )
    grouped = {"g": sample_df}

    with patch.object(mut, "save_reference_data") as mock_save:
        mut.reference_output(ctx, grouped)

    mock_save.assert_called_once_with(
        data_storage=reference_output_storage,
        reference_data_dict=grouped,
        config=SimpleNamespace(name="out_cfg"),  # returned fresh each call
        logger=ctx.log,
        job_name="job-42",
    )
    ctx.log.info.assert_called()
