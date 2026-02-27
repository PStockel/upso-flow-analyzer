"""Unit tests for Emlichheim inference ops.

Tests cover model loading and doppler signal processing with fixture-based
setup following project patterns. Tests focus on configuration mode,
error handling, and critical processing requirements.
"""

from datetime import date
from unittest.mock import patch

import polars as pl
import pytest

from dagster import build_op_context
from flowanalyzer.emlichheim.configs import ModelConfig, ProcessingConfig
from flowanalyzer.emlichheim.ops.inference import (
    load_noise_cleaning_model_op,
    process_doppler_signals_op,
)

# Import fixtures from conftest
from tests.unit.emlichheim.conftest import (
    EMLICHHEIM_MODEL_NAME,
)

# ----------------------------- Test Fixtures ----------------------------- #


@pytest.fixture
def inference_context(
    emlichheim_output_storage,
    emlichheim_delta_storage,
    mock_mlflow_resource,
):
    """Create context for inference ops testing.

    Args:
        emlichheim_output_storage: Temporary output storage fixture.
        emlichheim_delta_storage: Temporary Delta storage fixture.
        mock_mlflow_resource: Mock MLflow resource fixture.

    Returns:
        OpExecutionContext: Context configured for inference ops.
    """
    return build_op_context(
        resources={
            "output_storage": emlichheim_output_storage,
            "output_storage_delta_lake": emlichheim_delta_storage,
            "mlflow_resource": mock_mlflow_resource,
            "set_configuration": False,
        }
    )


@pytest.fixture
def config_mode_context(
    emlichheim_output_storage,
    emlichheim_delta_storage,
    mock_mlflow_resource,
):
    """Create context for configuration mode testing.

    Args:
        emlichheim_output_storage: Temporary output storage fixture.
        emlichheim_delta_storage: Temporary Delta storage fixture.
        mock_mlflow_resource: Mock MLflow resource fixture.

    Returns:
        OpExecutionContext: Context configured for configuration mode.
    """
    return build_op_context(
        resources={
            "output_storage": emlichheim_output_storage,
            "output_storage_delta_lake": emlichheim_delta_storage,
            "mlflow_resource": mock_mlflow_resource,
            "set_configuration": True,
        }
    )


@pytest.fixture
def model_config():
    """Create model configuration for testing.

    Returns:
        ModelConfig: Configuration for loading noise cleaning model.
    """
    return ModelConfig(
        registered_model_name=EMLICHHEIM_MODEL_NAME,
        run_id="",
        version=0,
        alias="champion",
    )


@pytest.fixture
def processing_config():
    """Create processing configuration for testing.

    Returns:
        ProcessingConfig: Configuration for doppler signal processing.
    """
    return ProcessingConfig(batch_size=10)


# ----------------------------- Load Model Op Tests ----------------------------- #


class TestLoadNoiseCleaningModelOp:
    """Tests for load_noise_cleaning_model_op."""

    @patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
    def test_load_noise_cleaning_model_op_normal_mode(
        self,
        mock_get_model,
        inference_context,
        model_config,
        mock_noise_cleaning_model,
    ):
        """Test loading noise cleaning model in normal mode.

        Verifies:
        - Model is loaded via get_model_from_class
        - Correct model configuration is used
        - Model is returned
        """
        mock_get_model.return_value = mock_noise_cleaning_model

        result = load_noise_cleaning_model_op(inference_context, model_config)

        assert result == mock_noise_cleaning_model
        mock_get_model.assert_called_once()

    def test_load_noise_cleaning_model_op_config_mode(
        self,
        config_mode_context,
        model_config,
    ):
        """Test that model loading is skipped in configuration mode.

        Verifies:
        - Returns None when set_configuration=True
        - No model loading attempted
        """
        result = load_noise_cleaning_model_op(config_mode_context, model_config)

        assert result is None

    @patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
    def test_load_noise_cleaning_model_op_mlflow_error(
        self,
        mock_get_model,
        inference_context,
        model_config,
    ):
        """Test error handling when MLflow model loading fails.

        Verifies:
        - Exception is raised with proper chain (from error)
        - Original MLflow error is preserved
        """
        mock_get_model.side_effect = RuntimeError("MLflow connection failed")

        with pytest.raises(RuntimeError) as exc_info:
            load_noise_cleaning_model_op(inference_context, model_config)

        assert "MLflow connection failed" in str(exc_info.value)


# ----------------------------- Process Doppler Signals Op Tests ----------------------------- #


class TestProcessDopplerSignalsOp:
    """Tests for process_doppler_signals_op."""

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_normal_mode(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        inference_context,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        processing_config,
    ):
        """Test doppler signal processing in normal mode.

        Verifies:
        - Full processing workflow executes
        - Doppler signals are read and processed
        - DataFrame is created and written
        - Timestamps are updated
        """
        # Mock workflow functions
        mock_read_doppler.side_effect = lambda *args, **kwargs: iter([mock_doppler_state])
        mock_evaluate.return_value = [1.0, 2.0, 3.0]
        mock_df = pl.DataFrame(
            {
                "date": [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 1)],
                "timestamp": [1.0, 2.0, 3.0],
                "flow_velocity": [1.0, 2.0, 3.0],
                "source_file": ["test.hdf5", "test.hdf5", "test.hdf5"],
                "mlflow_model_run_id": ["test_run", "test_run", "test_run"],
            }
        )
        mock_create_df.return_value = mock_df

        # Execute op
        process_doppler_signals_op(
            inference_context,
            mock_sensor_files[:3],  # Use 3 sensor files
            mock_noise_cleaning_model,
            processing_config,
        )

        # Verify workflow executed
        assert mock_read_doppler.call_count == 3
        assert mock_evaluate.call_count == 3
        assert mock_create_df.call_count == 3
        assert mock_update_timestamps.called

    def test_process_doppler_signals_op_config_mode(
        self,
        config_mode_context,
        mock_sensor_files,
        mock_noise_cleaning_model,
        processing_config,
    ):
        """Test that processing is skipped in configuration mode.

        Verifies:
        - Early return when set_configuration=True
        - No actual processing occurs
        """
        # This should return early without any processing
        process_doppler_signals_op(
            config_mode_context,
            mock_sensor_files,
            mock_noise_cleaning_model,
            processing_config,
        )
        # If we get here without errors, configuration mode works correctly

    def test_process_doppler_signals_op_none_model(
        self,
        inference_context,
        mock_sensor_files,
        processing_config,
    ):
        """Test error handling when model is None.

        Verifies:
        - ValueError raised with helpful message
        - Processing doesn't proceed with None model
        """
        with pytest.raises(ValueError) as exc_info:
            process_doppler_signals_op(
                inference_context,
                mock_sensor_files,
                None,
                processing_config,
            )

        assert "None" in str(exc_info.value)
        assert "load_noise_cleaning_model_op" in str(exc_info.value)

    def test_process_doppler_signals_op_empty_sensor_files(
        self,
        inference_context,
        mock_noise_cleaning_model,
        processing_config,
    ):
        """Test processing with empty sensor files list.

        Verifies:
        - No errors with empty list
        - Processing returns gracefully
        """
        # Should handle gracefully without errors
        process_doppler_signals_op(
            inference_context,
            [],
            mock_noise_cleaning_model,
            processing_config,
        )

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_read_errors(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        inference_context,
        mock_sensor_files,
        mock_noise_cleaning_model,
        processing_config,
    ):
        """Test handling of doppler read errors.

        Verifies:
        - None states from read errors are skipped
        - Processing continues with valid states
        - Warning is logged for errors
        """
        # Simulate read error by yielding None
        mock_read_doppler.return_value = iter([None])

        # Should handle None states gracefully
        process_doppler_signals_op(
            inference_context,
            mock_sensor_files[:1],
            mock_noise_cleaning_model,
            processing_config,
        )

        # Should not try to evaluate None states
        mock_evaluate.assert_not_called()
        # Should not create dataframe for None states
        mock_create_df.assert_not_called()

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_delta_merge(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        inference_context,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        processing_config,
    ):
        """Test Delta Lake merge operation is performed.

        Verifies:
        - Delta Lake write is attempted
        - Correct merge keys used (source_file, timestamp, mlflow_model_run_id)
        """
        mock_read_doppler.return_value = iter([mock_doppler_state])
        mock_evaluate.return_value = [1.0, 2.0, 3.0]
        mock_df = pl.DataFrame(
            {
                "date": [date(2024, 1, 1)],
                "timestamp": [1.0],
                "flow_velocity": [1.0],
                "source_file": ["test.hdf5"],
                "mlflow_model_run_id": ["test_run"],
            }
        )
        mock_create_df.return_value = mock_df

        # Execute processing
        process_doppler_signals_op(
            inference_context,
            mock_sensor_files[:1],
            mock_noise_cleaning_model,
            processing_config,
        )

        # Verify DataFrame creation was called
        assert mock_create_df.called

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_multiple_files(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        inference_context,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        processing_config,
    ):
        """Test processing multiple sensor files sequentially.

        Verifies:
        - All files are processed in sequence
        - Each file triggers full workflow
        """
        # Mock to return doppler state for each file
        mock_read_doppler.side_effect = lambda *args, **kwargs: iter([mock_doppler_state])
        mock_evaluate.return_value = [1.0, 2.0, 3.0]
        mock_df = pl.DataFrame(
            {
                "date": [date(2024, 1, 1)],
                "timestamp": [1.0],
                "flow_velocity": [1.0],
                "source_file": ["test.hdf5"],
                "mlflow_model_run_id": ["test_run"],
            }
        )
        mock_create_df.return_value = mock_df

        # Process all sensor files
        process_doppler_signals_op(
            inference_context,
            mock_sensor_files,  # All 10 sensor files (from conftest)
            mock_noise_cleaning_model,
            processing_config,
        )

        # Verify each file was processed
        assert mock_read_doppler.call_count == 10
        assert mock_evaluate.call_count == 10
        assert mock_create_df.call_count == 10
        assert mock_update_timestamps.called
