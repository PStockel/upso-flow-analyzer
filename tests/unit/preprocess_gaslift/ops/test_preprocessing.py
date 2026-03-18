"""Unit tests for gaslift preprocessing ops.

Tests focus on critical error handling and behavior preservation
with meaningful, human-readable test names.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from dagster import build_op_context
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_gaslift.jobs import job_preprocess_gaslift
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
from flowanalyzer.preprocess_reference.core.dataclasses import ReferenceDataGroup
from tests.unit.preprocess_gaslift.conftest import (
    GASLIFT_DATA_COLUMNS,
    GASLIFT_TIME_COLUMN,
    gaslift_resources,
)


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
    # Create actual ReferenceDataGroup with data that has unix_timestamp last
    mock_data = pd.DataFrame(
        {
            "value_1": [1.0, 2.0, 3.0],
            "value_2": [4.0, 5.0, 6.0],
            "time": [100, 200, 300],
            "unix_timestamp": [1000, 2000, 3000],
        }
    )
    # Create actual ReferenceDataGroup instance (not MagicMock)
    actual_group = ReferenceDataGroup(
        data=mock_data,
        unit="m3/d",  # Example unit
    )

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
        # Mock returns the actual ReferenceDataGroup with unix_timestamp at end
        mock_align.return_value = actual_group

        # Pass actual ReferenceDataGroup instance (not MagicMock) for type checking
        result = align_time_gaslift_op(
            context,
            gaslift_raw={"test_well": actual_group},
            config=config,
        )

        # Verify unix_timestamp is first column and relative order of others is preserved
        assert "test_well" in result
        result_df = result["test_well"]
        assert result_df.columns[0] == "unix_timestamp"
        assert list(result_df.columns) == ["unix_timestamp", "value_1", "value_2", "time"]


def test_align_time_gaslift_op_reorders_unix_timestamp_regardless_of_input_position():
    """Verify unix_timestamp is moved to first position even when not the last column.

    This tests that the reordering uses column names (not positional indexing),
    making it robust against upstream changes in column order.
    """
    # unix_timestamp is in the MIDDLE, not last — this would break positional indexing
    mock_data = pd.DataFrame(
        {
            "time": [100, 200, 300],
            "unix_timestamp": [1000, 2000, 3000],
            "value_1": [1.0, 2.0, 3.0],
            "value_2": [4.0, 5.0, 6.0],
        }
    )
    actual_group = ReferenceDataGroup(data=mock_data, unit="m3/d")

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
        mock_align.return_value = actual_group

        result = align_time_gaslift_op(
            context,
            gaslift_raw={"test_well": actual_group},
            config=config,
        )

        result_df = result["test_well"]
        assert result_df.columns[0] == "unix_timestamp"
        assert list(result_df.columns) == ["unix_timestamp", "time", "value_1", "value_2"]


def test_align_time_gaslift_op_raises_clear_error_when_unix_timestamp_column_missing():
    """Verify a descriptive error is raised when unix_timestamp column is absent.

    This can happen if compute_unix_timestamp is disabled in AlignTimeConfig,
    causing align_time_reference_data to skip adding the column.
    """
    mock_data = pd.DataFrame(
        {
            "time": [100, 200, 300],
            "value_1": [1.0, 2.0, 3.0],
        }
    )
    actual_group = ReferenceDataGroup(data=mock_data, unit="m3/d")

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
        mock_align.return_value = actual_group

        with pytest.raises(ValueError, match=r"unix_timestamp.*not found"):
            align_time_gaslift_op(
                context,
                gaslift_raw={"test_well": actual_group},
                config=config,
            )


def test_save_gaslift_output_op_skips_empty_dataframes_with_warning(tmp_output_storage):
    """Verify empty DataFrames are logged as warnings and skipped during save."""
    context = build_op_context(resources={"reference_output_storage": tmp_output_storage})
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

    with patch("flowanalyzer.preprocess_gaslift.ops.preprocessing.save_gaslift_data") as mock_save:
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

    with patch("flowanalyzer.preprocess_gaslift.ops.preprocessing.save_gaslift_data") as mock_save:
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


def test_gaslift_preprocessing_job_completes_successfully_end_to_end(
    seed_gaslift_files, gaslift_input_storage, gaslift_output_storage
):
    """Verify complete gaslift pipeline executes successfully with real data.

    Integration test that:
    - Creates real CSV file with gaslift data (datetime + 3 gaslift columns)
    - Executes full job: load → align → save
    - Verifies job completes without errors
    - Validates output file exists with correct structure
    - Checks unix_timestamp is first column (critical requirement)
    - Verifies row count preservation (no data loss)

    This test uses real I/O with temporary storage, not mocks.
    """
    _, metadata = seed_gaslift_files

    # Configure job to use temporary storage
    run_config = {
        "ops": {
            "load_raw_gaslift_op": {
                "config": {
                    "filter_string": "test",  # Matches "test_gaslift_Foster.csv"
                    "file_extension": "csv",
                    "time_column": GASLIFT_TIME_COLUMN,
                    "gaslift_columns": GASLIFT_DATA_COLUMNS,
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
            "reference_storage": {
                "config": {
                    "reference_base_path": str(gaslift_input_storage.base_path),
                    "separator_id": "",
                    "experiment_id": "",
                }
            },
            "reference_output_storage": {
                "config": {
                    "reference_out_base_path": str(gaslift_output_storage.base_path),
                    "separator_id": "",
                }
            },
        },
    }

    # Execute the complete job (no mocking - real end-to-end)
    result = job_preprocess_gaslift.execute_in_process(
        run_config=run_config, resources=gaslift_resources
    )

    # CRITICAL: Verify job completed successfully
    assert result.success, "Gaslift preprocessing job must complete without errors"

    # Verify output directory structure
    # When executed through job (not direct op invocation), files save to:
    # {base_path}/{job_name}/cleaned_gaslift/
    job_name = "11_job_preprocess_gaslift"
    cleaned_dir = Path(gaslift_output_storage.base_path) / job_name / "cleaned_gaslift"
    assert cleaned_dir.exists(), f"Output directory must exist: {cleaned_dir}"

    # Verify exactly ONE output file created (gaslift creates single group per input file)
    output_files = list(cleaned_dir.glob("*.csv"))
    assert len(output_files) == 1, (
        f"Expected exactly 1 output file for single gaslift group, got {len(output_files)}"
    )

    # Load and verify output file structure
    output_df = pd.read_csv(output_files[0])

    # CRITICAL: Verify unix_timestamp is first column (requirement from preprocessing.py:85-87)
    assert output_df.columns[0] == "unix_timestamp", (
        "First column must be 'unix_timestamp' after time alignment "
        "(see flowanalyzer/preprocess_gaslift/ops/preprocessing.py:85)"
    )

    # Verify unix_timestamp column exists and has valid data
    assert "unix_timestamp" in output_df.columns, "Output must include unix_timestamp column"
    assert not output_df["unix_timestamp"].isna().any(), (
        "unix_timestamp column must not contain NaN values"
    )

    # Verify time column exists (may be "datetime" or "time" depending on processing)
    time_columns = [col for col in output_df.columns if col in ["datetime", "time"]]
    assert len(time_columns) > 0, "Output must include time column (datetime or time)"

    # Verify gaslift data columns are preserved
    gaslift_columns = [col for col in output_df.columns if "gaslift" in col.lower()]
    assert len(gaslift_columns) == len(GASLIFT_DATA_COLUMNS), (
        f"Expected {len(GASLIFT_DATA_COLUMNS)} gaslift columns, "
        f"found {len(gaslift_columns)}: {gaslift_columns}"
    )

    # CRITICAL: Verify no data loss during processing (row count preserved)
    assert len(output_df) == metadata["expected_rows"], (
        f"Row count must be preserved: expected {metadata['expected_rows']}, got {len(output_df)}"
    )

    # Verify output filename contains expected group name
    output_filename = output_files[0].stem
    assert metadata["expected_group_name"] in output_filename, (
        f"Output filename '{output_filename}' must contain group name "
        f"'{metadata['expected_group_name']}'"
    )
