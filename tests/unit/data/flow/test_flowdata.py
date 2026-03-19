"""Unit tests for FlowData models and schemas."""

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from pydantic import ValidationError

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.schemas.emlichheim import EmlichheimFlowDataSchema
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage

# FlowData pydantic model tests


def test_flowdata_creation_with_all_fields(tmp_path):
    """Test creating FlowData with all fields."""
    storage = LocalDataStorage(base_path=tmp_path)
    source_file = DataFile(filepath="test.csv", storage=storage)

    flow_data = FlowData(
        phase_name="water",
        timestamp=123.456,
        flowrate=10.5,
        source_file=source_file,
        outlier_score=0.8,
    )

    assert flow_data.phase_name == "water"
    assert flow_data.timestamp == 123.456
    assert flow_data.flowrate == 10.5
    assert flow_data.source_file == source_file
    assert flow_data.outlier_score == 0.8


def test_flowdata_creation_with_minimal_fields():
    """Test creating FlowData with only required fields."""
    flow_data = FlowData(
        phase_name="gas",
        timestamp=100.0,
        flowrate=5.2,
    )

    assert flow_data.phase_name == "gas"
    assert flow_data.timestamp == 100.0
    assert flow_data.flowrate == 5.2
    assert flow_data.source_file is None
    assert flow_data.outlier_score == 0.0  # default value


def test_flowdata_missing_required_field():
    """Test that missing required fields raise ValidationError."""
    with pytest.raises(ValidationError):
        FlowData(
            phase_name="oil",
            timestamp=100.0,
            # missing flowrate
        )


def test_flowdata_invalid_type():
    """Test that invalid types raise ValidationError."""
    with pytest.raises(ValidationError):
        FlowData(
            phase_name="water",
            timestamp="not a number",  # should be float
            flowrate=10.5,
        )


def test_flowdata_phase_names():
    """Test different valid phase names."""
    valid_phases = ["gas", "water", "oil", "liquid"]

    for phase in valid_phases:
        flow_data = FlowData(
            phase_name=phase,
            timestamp=100.0,
            flowrate=5.0,
        )
        assert flow_data.phase_name == phase


# EmlichheimFlowDataSchema pandera model tests


def test_emlichheim_valid_schema():
    """Test validating a valid DataFrame with correct schema."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["file1.h5"],
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )

    # Should not raise any exception
    validated_df = EmlichheimFlowDataSchema.validate(df)
    assert validated_df.shape == (1, 10)


def test_emlichheim_invalid_schema_missing_column():
    """Test that missing required column raises SchemaError."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            # missing source_file
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )

    with pytest.raises(Exception):  # pandera raises SchemaError
        EmlichheimFlowDataSchema.validate(df)


def test_emlichheim_invalid_schema_wrong_type():
    """Test that wrong column type raises SchemaError."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["file1.h5"],
            "timestamp": [timestamp_val],
            "flow_velocity": ["not_a_number"],  # should be Float32
            "liquid_flowrate": [2.3],
        }
    )

    with pytest.raises(Exception):  # pandera raises SchemaError or casting error
        EmlichheimFlowDataSchema.validate(df)


def test_emlichheim_schema_with_timezone_aware_timestamps():
    """Test that schema requires timezone-aware timestamps."""
    timestamp_1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    timestamp_2 = datetime(2024, 1, 1, 13, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [
                datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date(),
                datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date(),
            ],
            "created_at": [timestamp_1, timestamp_2],
            "experiment_id": ["exp-001", "exp-001"],
            "sensor_id": ["sensor-001", "sensor-001"],
            "dagster_run_id": ["run-123", "run-123"],
            "mlflow_model_run_id": ["model-456", "model-456"],
            "source_file": ["file1.h5", "file2.h5"],
            "timestamp": [timestamp_1, timestamp_2],
            "flow_velocity": [1.5, 2.3],
            "liquid_flowrate": [2.3, 3.1],
        }
    )

    validated_df = EmlichheimFlowDataSchema.validate(df)
    assert validated_df["timestamp"].dtype == pl.Datetime("us", "UTC")
    assert validated_df["created_at"].dtype == pl.Datetime("us", "UTC")


def test_emlichheim_schema_multiple_source_files():
    """Test schema with multiple source files."""
    timestamp_1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    timestamp_2 = datetime(2024, 1, 1, 12, 1, 0, tzinfo=ZoneInfo("UTC"))
    timestamp_3 = datetime(2024, 1, 1, 12, 2, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [
                datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date(),
                datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date(),
                datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date(),
            ],
            "created_at": [timestamp_1, timestamp_2, timestamp_3],
            "experiment_id": ["exp-001", "exp-001", "exp-001"],
            "sensor_id": ["sensor-001", "sensor-001", "sensor-001"],
            "dagster_run_id": ["run-123", "run-123", "run-123"],
            "mlflow_model_run_id": ["model-456", "model-456", "model-456"],
            "source_file": ["file1.h5", "file1.h5", "file2.h5"],
            "timestamp": [timestamp_1, timestamp_2, timestamp_3],
            "flow_velocity": [1.5, 2.3, 3.1],
            "liquid_flowrate": [2.3, 3.1, 4.0],
        }
    )

    validated_df = EmlichheimFlowDataSchema.validate(df)
    assert validated_df.shape == (3, 10)
    assert validated_df["source_file"].to_list() == ["file1.h5", "file1.h5", "file2.h5"]


def test_emlichheim_schema_column_types():
    """Test that validated DataFrame has correct column types."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["file1.h5"],
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )

    validated_df = EmlichheimFlowDataSchema.validate(df)

    assert validated_df["date"].dtype == pl.Date
    assert validated_df["created_at"].dtype == pl.Datetime("us", "UTC")
    assert validated_df["experiment_id"].dtype == pl.Utf8
    assert validated_df["sensor_id"].dtype == pl.Utf8
    assert validated_df["dagster_run_id"].dtype == pl.Utf8
    assert validated_df["mlflow_model_run_id"].dtype == pl.Utf8
    assert validated_df["source_file"].dtype == pl.Utf8
    assert validated_df["timestamp"].dtype == pl.Datetime("us", "UTC")
    assert validated_df["flow_velocity"].dtype == pl.Float32
    assert validated_df["liquid_flowrate"].dtype == pl.Float32


def test_emlichheim_schema_hdf5_extension_validation():
    """Test that source_file must end with .hdf5 or .h5."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))

    # Valid .h5 extension
    df_h5 = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["data.h5"],
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )
    validated_df = EmlichheimFlowDataSchema.validate(df_h5)
    assert validated_df.shape == (1, 10)

    # Valid .hdf5 extension
    df_hdf5 = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["data.hdf5"],
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )
    validated_df = EmlichheimFlowDataSchema.validate(df_hdf5)
    assert validated_df.shape == (1, 10)


def test_emlichheim_schema_invalid_file_extension():
    """Test that invalid file extensions raise SchemaError."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["data.csv"],  # invalid extension
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
        }
    )

    with pytest.raises(Exception):  # pandera raises SchemaError
        EmlichheimFlowDataSchema.validate(df)


def test_emlichheim_schema_filters_extra_columns():
    """Test that extra columns are filtered out due to BaseSchema configuration."""
    timestamp_val = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
    df = pl.DataFrame(
        {
            "date": [datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC")).date()],
            "created_at": [timestamp_val],
            "experiment_id": ["exp-001"],
            "sensor_id": ["sensor-001"],
            "dagster_run_id": ["run-123"],
            "mlflow_model_run_id": ["model-456"],
            "source_file": ["file1.h5"],
            "timestamp": [timestamp_val],
            "flow_velocity": [1.5],
            "liquid_flowrate": [2.3],
            "extra_column": ["should be filtered"],  # extra column
        }
    )

    validated_df = EmlichheimFlowDataSchema.validate(df)
    assert validated_df.shape == (1, 10)
    assert "extra_column" not in validated_df.columns
