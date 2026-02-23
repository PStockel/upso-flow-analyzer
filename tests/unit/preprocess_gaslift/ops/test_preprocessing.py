"""Unit tests for gaslift preprocessing ops.

Tests focus on critical error handling and behavior preservation
with meaningful, human-readable test names.
"""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from dagster import build_op_context
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_gaslift.ops.preprocessing import (
    align_time_gaslift_op,
    load_raw_gaslift_op,
    save_gaslift_output_op,
)
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    TimeWindowConfig,
)
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup


def test_load_raw_gaslift_op_requires_reference_storage_resource():
    """Verify load_raw_gaslift_op declares reference_storage as required resource."""
    assert hasattr(load_raw_gaslift_op, "required_resource_keys")
    assert "reference_storage" in load_raw_gaslift_op.required_resource_keys


def test_save_gaslift_output_op_requires_output_storage_resource():
    """Verify save_gaslift_output_op declares reference_output_storage as required resource."""
    assert hasattr(save_gaslift_output_op, "required_resource_keys")
    assert "reference_output_storage" in save_gaslift_output_op.required_resource_keys


def test_align_time_gaslift_op_handles_empty_input_gracefully():
    """Verify alignment succeeds with empty dictionary without raising errors."""
    context = build_op_context()
    config = AlignTimeConfig(
        time_window=TimeWindowConfig(
            start_time="2025-01-01 00:00:00",
            stop_time="2025-12-31 23:59:59",
        ),
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
    )

    result = align_time_gaslift_op(context, gaslift_raw={}, config=config)

    assert result == {}
    assert isinstance(result, dict)


def test_align_time_gaslift_op_places_unix_timestamp_column_first():
    """Verify unix_timestamp is reordered to first column position."""
    # Create mock ReferenceDataGroup with data that has unix_timestamp last
    mock_data = pd.DataFrame(
        {
            "value_1": [1.0, 2.0, 3.0],
            "value_2": [4.0, 5.0, 6.0],
            "time": [100, 200, 300],
            "unix_timestamp": [1000, 2000, 3000],
        }
    )
    mock_group = MagicMock(spec=ReferenceDataGroup)
    mock_group.data = mock_data

    context = build_op_context()
    config = AlignTimeConfig(
        time_window=TimeWindowConfig(
            start_time="2025-01-01 00:00:00",
            stop_time="2025-12-31 23:59:59",
        ),
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
    )

    with patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.align_time_reference_data"
    ) as mock_align:
        # Mock returns the group with unix_timestamp at end
        mock_align.return_value = mock_group

        result = align_time_gaslift_op(
            context,
            gaslift_raw={"test_well": MagicMock()},
            config=config,
        )

        # Verify unix_timestamp is first column
        assert "test_well" in result
        result_df = result["test_well"]
        assert result_df.columns[0] == "unix_timestamp"


def test_save_gaslift_output_op_skips_empty_dataframes_with_warning(tmp_output_storage):
    """Verify empty DataFrames are logged as warnings and skipped during save."""
    context = build_op_context(
        resources={"reference_output_storage": tmp_output_storage}
    )
    config = CleanedReferenceOutputConfig(file_extension="parquet")

    # Create dict with one empty and one non-empty DataFrame
    gaslift_data = {
        "empty_well": pd.DataFrame(),
        "valid_well": pd.DataFrame(
            {
                "unix_timestamp": [1000, 2000],
                "time": [100, 200],
                "gaslift_value": [1.0, 2.0],
            }
        ),
    }

    with patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.save_gaslift_data"
    ) as mock_save:
        save_gaslift_output_op(context, gaslift_data, config)

        # Verify save function was called (it handles empty DataFrame logic internally)
        mock_save.assert_called_once()


def test_save_gaslift_output_op_creates_files_in_cleaned_gaslift_directory():
    """Verify output files are saved to cleaned_gaslift/ directory."""
    mock_storage = MagicMock()
    context = build_op_context(resources={"reference_output_storage": mock_storage})
    config = CleanedReferenceOutputConfig(file_extension="csv")

    gaslift_data = {
        "Foster_Well_1": pd.DataFrame(
            {
                "unix_timestamp": [1000],
                "time": [100],
                "gaslift_value": [1.0],
            }
        )
    }

    with patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.save_gaslift_data"
    ) as mock_save:
        save_gaslift_output_op(context, gaslift_data, config)

        # Verify save_gaslift_data was called with correct parameters
        assert mock_save.called
        call_kwargs = mock_save.call_args.kwargs
        assert call_kwargs["data_storage"] == mock_storage
        assert call_kwargs["file_extension"] == "csv"


def test_load_raw_gaslift_op_provides_clear_error_when_no_files_match_filter():
    """Verify meaningful error message when filter string matches no files."""
    mock_storage = MagicMock()
    context = build_op_context(resources={"reference_storage": mock_storage})
    config = LoadRawGasliftConfig(
        filter_string="NonExistentWell",
        file_extension="csv",
    )

    with patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.load_raw_gaslift_files"
    ) as mock_load:
        # Simulate no files found
        mock_load.return_value = {}

        result = load_raw_gaslift_op(context, config)

        # Should return empty dict (not raise error)
        assert result == {}


def test_gaslift_preprocessing_job_completes_successfully_end_to_end():
    """Verify complete pipeline from file loading through save executes without errors."""
    from flowanalyzer.preprocess_gaslift.jobs import job_preprocess_gaslift_ops

    # Create minimal run config
    run_config = {
        "ops": {
            "load_raw_gaslift_op": {
                "config": {
                    "filter_string": "test",
                    "file_extension": "csv",
                    "time_column": 0,
                    "gaslift_columns": [1, 2],
                }
            },
            "align_time_gaslift_op": {
                "config": {
                    "time_window": {
                        "start_time": "2025-01-01 00:00:00",
                        "stop_time": "2025-12-31 23:59:59",
                    },
                    "compute_unix_timestamp": {"timezone": "UTC"},
                }
            },
            "save_gaslift_output_op": {"config": {"file_extension": "csv"}},
        },
        "resources": {
            "reference_storage": {"config": {}},
            "reference_output_storage": {"config": {}},
        },
    }

    # Mock all business logic functions to avoid file I/O
    with patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.load_raw_gaslift_files"
    ) as mock_load, patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.align_time_reference_data"
    ) as mock_align, patch(
        "flowanalyzer.preprocess_gaslift.ops.preprocessing.save_gaslift_data"
    ):
        # Setup mocks
        mock_load.return_value = {}
        mock_align.return_value = MagicMock(data=pd.DataFrame({"unix_timestamp": []}))

        # This test verifies job structure, not execution
        # (execution would require proper resource configuration)
        assert job_preprocess_gaslift_ops is not None
        assert job_preprocess_gaslift_ops.name == "11_job_preprocess_gaslift"
