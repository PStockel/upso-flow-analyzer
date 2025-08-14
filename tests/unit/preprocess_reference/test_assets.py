import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


# --------- helper to create a tiny context ---------
def make_context(*, resources=None, job_name="test_job"):
    log = MagicMock()
    res_ns = SimpleNamespace(**(resources or {}))
    return SimpleNamespace(log=log, resources=res_ns, job_name=job_name)


# --------- fixture: neutralize @asset and import module-under-test ---------
@pytest.fixture
def mut(monkeypatch):
    """
    Make dagster.asset a no-op so asset functions are plain callables.
    Then import (or reload) the assets module.
    """
    import dagster

    def noop_asset(*args, **kwargs):
        def _decorator(fn):
            return fn  # return the original function unchanged

        return _decorator

    # Replace the decorator in dagster
    monkeypatch.setattr(dagster, "asset", noop_asset, raising=False)

    import flowanalyzer.preprocess_reference.assets as assets_module

    importlib.reload(assets_module)  # ensure it picks up the patched decorator
    return assets_module


# --------- fixtures for configs & sample data ---------
@pytest.fixture
def sample_df():
    return pd.DataFrame({"a": [1, 2], "b": [3, 4]})


@pytest.fixture
def cfg_raw():
    return SimpleNamespace(filter_str="*.csv")


@pytest.fixture
def cfg_standardize():
    return SimpleNamespace()


@pytest.fixture
def cfg_filter():
    return SimpleNamespace()


@pytest.fixture
def cfg_interpolate():
    return SimpleNamespace()


@pytest.fixture
def cfg_group():
    return SimpleNamespace()


@pytest.fixture
def cfg_output():
    return SimpleNamespace()


# ---------------- tests ----------------


def test_reference_raw_loads_data(mut, sample_df, cfg_raw):
    reference_storage = SimpleNamespace(base_path="/fake/path")
    ctx = make_context(resources={"reference_storage": reference_storage})

    with patch.object(mut, "load_reference_files", return_value={"file1": sample_df}) as mock_load:
        result = mut.reference_raw(ctx, config=cfg_raw)

    assert result == {"file1": sample_df}
    mock_load.assert_called_once_with(
        reference_storage=ctx.resources.reference_storage,
        logger=ctx.log,
        input_params=cfg_raw,
    )
    ctx.log.info.assert_called()


def test_reference_standardized_runs_op_for_each_input(mut, sample_df, cfg_standardize):
    ctx = make_context()
    reference_raw = {"file1": sample_df, "file2": sample_df.copy()}

    with patch.object(
        mut, "standardize_reference_data", side_effect=[sample_df, sample_df]
    ) as mock_std:
        out = mut.reference_standardized(ctx, reference_raw, config=cfg_standardize)

    assert set(out.keys()) == {"file1", "file2"}
    pd.testing.assert_frame_equal(out["file1"], sample_df)
    assert mock_std.call_count == 2
    ctx.log.info.assert_called()


def test_reference_filtered_runs_op_for_each_input(mut, sample_df, cfg_filter):
    ctx = make_context()
    reference_standardized = {"file1": sample_df, "file2": sample_df.copy()}

    with patch.object(
        mut, "filter_reference_data", side_effect=[sample_df, sample_df]
    ) as mock_filter:
        out = mut.reference_filtered(ctx, reference_standardized, config=cfg_filter)

    assert set(out.keys()) == {"file1", "file2"}
    pd.testing.assert_frame_equal(out["file1"], sample_df)
    assert mock_filter.call_count == 2
    ctx.log.info.assert_called()


def test_reference_interpolated_runs_op_with_logger(mut, sample_df, cfg_interpolate):
    ctx = make_context()
    reference_filtered = {"f1": sample_df}

    with patch.object(mut, "interpolate_reference_data", return_value=sample_df) as mock_interp:
        out = mut.reference_interpolated(ctx, reference_filtered, config=cfg_interpolate)

    assert set(out.keys()) == {"f1"}
    pd.testing.assert_frame_equal(out["f1"], sample_df)
    mock_interp.assert_called_once_with(ctx.log, sample_df, cfg_interpolate)
    ctx.log.info.assert_called()


def test_reference_grouped_merges_all_groups(mut, sample_df, cfg_group):
    ctx = make_context()
    reference_interpolated = {"dataA": sample_df.iloc[:1], "dataB": sample_df.iloc[1:]}
    grouped_a = {"dataA_2025-01-01": sample_df.iloc[:1]}
    grouped_b = {"dataB_2025-01-02": sample_df.iloc[1:]}

    with patch.object(
        mut, "group_reference_data", side_effect=[grouped_a, grouped_b]
    ) as mock_group:
        out = mut.reference_grouped(ctx, reference_interpolated, config=cfg_group)

    assert set(out.keys()) == {"dataA_2025-01-01", "dataB_2025-01-02"}
    pd.testing.assert_frame_equal(out["dataA_2025-01-01"], sample_df.iloc[:1])
    pd.testing.assert_frame_equal(out["dataB_2025-01-02"], sample_df.iloc[1:])
    assert mock_group.call_args_list[0].kwargs["prefix"] == "dataA"
    assert mock_group.call_args_list[1].kwargs["prefix"] == "dataB"
    ctx.log.info.assert_called()


def test_reference_output_calls_save(mut, sample_df, cfg_output):
    reference_output_storage = SimpleNamespace()
    ctx = make_context(
        resources={"reference_output_storage": reference_output_storage}, job_name="job-123"
    )
    grouped = {"g1": sample_df}

    with patch.object(mut, "save_reference_data") as mock_save:
        mut.reference_output(ctx, grouped, config=cfg_output)

    mock_save.assert_called_once_with(
        data_storage=reference_output_storage,
        reference_data_dict=grouped,
        output_params=cfg_output,
        logger=ctx.log,
        job_name="job-123",
    )
    ctx.log.info.assert_called()
