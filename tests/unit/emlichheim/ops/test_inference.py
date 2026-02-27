"""Unit tests for Emlichheim inference ops.

Tests cover noise cleaning model loading and doppler signal processing
including configuration mode, error handling, and Delta Lake storage.
"""

from unittest.mock import MagicMock, patch

import polars as pl
import pytest
from dagster._core.errors import DagsterInvalidPropertyError

from dagster import build_op_context
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.emlichheim.configs import ModelConfig, ProcessingConfig
from flowanalyzer.emlichheim.ops.doppler_evaluation import DopplerStateData
from flowanalyzer.emlichheim.ops.inference import (
    load_noise_cleaning_model_op,
    process_doppler_signals_op,
)
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel


@pytest.fixture
def mock_mlflow_resource():
    """Create mock MLflow resource."""
    mlflow_resource = MagicMock()
    mlflow_resource.mlflow_run_id = "test_mlflow_run_id"
    return mlflow_resource


@pytest.fixture
def mock_noise_cleaning_model():
    """Create a mock noise cleaning model."""
    model = MagicMock(spec=EmlichheimNoiseCleaningModel)
    model.name = "ex-emlichheimnoisecleaning"
    model.nco_frequency = 20000.0

    # Mock transfer function model
    transfer_model = MagicMock()
    transfer_model.predict.return_value = [MagicMock()]
    unwrapped_model = MagicMock()
    unwrapped_model.nco_frequency = 20000.0
    transfer_model.unwrap_python_model.return_value = unwrapped_model
    model.transfer_function_model = transfer_model

    return model


@pytest.fixture
def mock_sensor_files():
    """Create mock sensor files for testing."""
    sensor_files = []
    for i in range(3):
        sensor_file = MagicMock(spec=EmatSensorDataFile)
        sensor_file.filename = f"sensor_file_{i}.hdf5"
        sensor_files.append(sensor_file)
    return sensor_files


@pytest.fixture
def mock_doppler_state():
    """Create a mock DopplerStateData instance."""
    state = MagicMock(spec=DopplerStateData)
    state.timestamps = [0.0, 1.0, 2.0, 3.0]
    state.iq_noise_fwd = MagicMock()
    state.iq_noise_bwd = MagicMock()
    state.iq_doppler_fwd = MagicMock()
    state.iq_doppler_bwd = MagicMock()
    return state


@pytest.fixture
def mock_output_storage():
    """Create mock output storage."""
    storage = MagicMock()
    storage.write_parquet = MagicMock()
    return storage


@pytest.fixture
def mock_output_storage_delta_lake():
    """Create mock Delta Lake output storage."""
    storage = MagicMock()
    storage.write_delta = MagicMock()
    return storage


class TestLoadNoiseCleaningModelOp:
    """Tests for load_noise_cleaning_model_op."""

    @patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
    def test_load_noise_cleaning_model_op_normal_mode(
        self,
        mock_get_model,
        mock_mlflow_resource,
        mock_noise_cleaning_model,
    ):
        """Test loading noise cleaning model in normal mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": mock_mlflow_resource,
                "output_storage": MagicMock(),
                "set_configuration": False,
            }
        )

        config = ModelConfig(
            registered_model_name="test-model",
            run_id="test_run_id",
            version=1,
            alias="champion",
        )

        mock_get_model.return_value = mock_noise_cleaning_model

        result = load_noise_cleaning_model_op(context, config)

        assert result == mock_noise_cleaning_model
        mock_get_model.assert_called_once_with(
            model_name="test-model",
            run_id="test_run_id",
            version=1,
            alias="champion",
            logger=context.log,
        )

    def test_load_noise_cleaning_model_op_config_mode(self, mock_mlflow_resource):
        """Test that model loading is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": mock_mlflow_resource,
                "output_storage": MagicMock(),
                "set_configuration": True,
            }
        )

        config = ModelConfig()

        result = load_noise_cleaning_model_op(context, config)

        assert result is None

    @patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
    def test_load_noise_cleaning_model_op_mlflow_error(
        self,
        mock_get_model,
        mock_mlflow_resource,
    ):
        """Test that MLflow errors are properly propagated."""
        context = build_op_context(
            resources={
                "mlflow_resource": mock_mlflow_resource,
                "output_storage": MagicMock(),
                "set_configuration": False,
            }
        )

        config = ModelConfig()

        # Simulate MLflow error
        mock_get_model.side_effect = Exception("MLflow connection failed")

        with pytest.raises(Exception) as exc_info:
            load_noise_cleaning_model_op(context, config)

        assert "MLflow connection failed" in str(exc_info.value)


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
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test processing doppler signals in normal mode."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(lambda self: "test_job"),
        ):
            config = ProcessingConfig(batch_size=10)

            # Mock doppler states iterator - return new iterator for each call
            mock_read_doppler.side_effect = lambda *args, **kwargs: iter([mock_doppler_state])

            # Mock evaluate_doppler_signals to return velocities
            mock_evaluate.return_value = [1.0, 2.0, 3.0]

            # Mock create_doppler_velocity_dataframe to return DataFrame
            mock_df = pl.DataFrame({"timestamp": [1.0], "velocity": [1.0]})
            mock_create_df.return_value = mock_df

            process_doppler_signals_op(
                context,
                mock_sensor_files,
                mock_noise_cleaning_model,
                config,
            )

            # Verify read_doppler was called for each sensor file
            assert mock_read_doppler.call_count == len(mock_sensor_files)

            # Verify evaluate_doppler_signals was called
            assert mock_evaluate.call_count == len(mock_sensor_files)

            # Verify storage operations
            assert mock_output_storage.write_parquet.call_count == len(mock_sensor_files)
            assert mock_output_storage_delta_lake.write_delta.call_count == len(mock_sensor_files)

            # Verify update_processed_timestamps called
            mock_update_timestamps.assert_called_once()

    def test_process_doppler_signals_op_config_mode(
        self,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test that processing is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": True,
            }
        )

        config = ProcessingConfig()

        process_doppler_signals_op(
            context,
            mock_sensor_files,
            mock_noise_cleaning_model,
            config,
        )

        # Verify no storage operations performed
        mock_output_storage.write_parquet.assert_not_called()
        mock_output_storage_delta_lake.write_delta.assert_not_called()

    def test_process_doppler_signals_op_none_model(
        self,
        mock_sensor_files,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test that ValueError is raised when model is None in normal mode."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        config = ProcessingConfig()

        with pytest.raises(ValueError) as exc_info:
            process_doppler_signals_op(
                context,
                mock_sensor_files,
                None,  # None model
                config,
            )

        assert "Noise cleaning model is None" in str(exc_info.value)
        assert "set_configuration is False" in str(exc_info.value)

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_empty_sensor_files(
        self,
        mock_read_doppler,
        mock_update_timestamps,
        mock_noise_cleaning_model,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test processing with empty sensor files list."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(lambda self: "test_job"),
        ):
            config = ProcessingConfig()

            process_doppler_signals_op(
                context,
                [],  # Empty list
                mock_noise_cleaning_model,
                config,
            )

            # Verify no processing occurred
            mock_read_doppler.assert_not_called()
            mock_output_storage.write_parquet.assert_not_called()

            # But update_processed_timestamps should still be called
            mock_update_timestamps.assert_called_once()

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
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test handling of read errors (None yields) during processing."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(lambda self: "test_job"),
        ):
            config = ProcessingConfig()

            # Mock read_doppler to yield None (read error)
            mock_read_doppler.return_value = iter([None, None, None])

            process_doppler_signals_op(
                context,
                mock_sensor_files[:1],  # Just one file
                mock_noise_cleaning_model,
                config,
            )

            # Verify evaluate was not called (no valid states)
            mock_evaluate.assert_not_called()

            # Verify no storage operations performed (no valid data)
            mock_output_storage.write_parquet.assert_not_called()
            mock_output_storage_delta_lake.write_delta.assert_not_called()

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
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test Delta Lake merge keys and partition columns."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(lambda self: "test_job"),
        ):
            config = ProcessingConfig()

            # Mock doppler states
            mock_read_doppler.return_value = iter([mock_doppler_state])
            mock_evaluate.return_value = [1.0, 2.0, 3.0]
            mock_df = pl.DataFrame({"timestamp": [1.0], "velocity": [1.0]})
            mock_create_df.return_value = mock_df

            process_doppler_signals_op(
                context,
                mock_sensor_files[:1],
                mock_noise_cleaning_model,
                config,
            )

            # Verify Delta Lake write called
            assert mock_output_storage_delta_lake.write_delta.call_count == 1

            # Check merge keys in the call
            call_args = mock_output_storage_delta_lake.write_delta.call_args
            merge_options = call_args.kwargs["delta_merge_options"]

            assert "predicate" in merge_options
            predicate = merge_options["predicate"]

            # Verify merge keys are in predicate
            assert "source_file" in predicate
            assert "timestamp" in predicate
            assert "mlflow_model_run_id" in predicate

            # Verify partition columns
            assert call_args.kwargs["partition_cols"] == ["date"]

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_delta_not_implemented(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test handling when Delta Lake storage raises NotImplementedError."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(lambda self: "test_job"),
        ):
            config = ProcessingConfig()

            # Mock doppler states
            mock_read_doppler.return_value = iter([mock_doppler_state])
            mock_evaluate.return_value = [1.0, 2.0, 3.0]
            mock_df = pl.DataFrame({"timestamp": [1.0], "velocity": [1.0]})
            mock_create_df.return_value = mock_df

            # Mock Delta Lake to raise NotImplementedError
            mock_output_storage_delta_lake.write_delta.side_effect = NotImplementedError(
                "Delta Lake not supported"
            )

            # Should not raise, just log warning
            process_doppler_signals_op(
                context,
                mock_sensor_files[:1],
                mock_noise_cleaning_model,
                config,
            )

            # Verify Parquet write still happened
            mock_output_storage.write_parquet.assert_called_once()

    @patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
    @patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
    @patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
    @patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
    def test_process_doppler_signals_op_handles_context_error(
        self,
        mock_read_doppler,
        mock_evaluate,
        mock_create_df,
        mock_update_timestamps,
        mock_sensor_files,
        mock_noise_cleaning_model,
        mock_doppler_state,
        mock_output_storage,
        mock_output_storage_delta_lake,
    ):
        """Test that job_name fallback works when context raises error."""
        context = build_op_context(
            resources={
                "output_storage": mock_output_storage,
                "output_storage_delta_lake": mock_output_storage_delta_lake,
                "set_configuration": False,
            }
        )

        # Mock job_name to raise DagsterInvalidPropertyError
        with patch.object(
            type(context),
            "job_name",
            property(
                lambda self: (_ for _ in ()).throw(
                    DagsterInvalidPropertyError("Job name not available")
                )
            ),
        ):
            config = ProcessingConfig()

            # Mock doppler states
            mock_read_doppler.return_value = iter([mock_doppler_state])
            mock_evaluate.return_value = [1.0, 2.0, 3.0]
            mock_df = pl.DataFrame({"timestamp": [1.0], "velocity": [1.0]})
            mock_create_df.return_value = mock_df

            # Should not raise, job_name fallback to ""
            process_doppler_signals_op(
                context,
                mock_sensor_files[:1],
                mock_noise_cleaning_model,
                config,
            )

            # Verify processing completed
            mock_output_storage.write_parquet.assert_called_once()
            mock_update_timestamps.assert_called_once()

            # Verify empty job_name used in update_processed_timestamps
            call_args = mock_update_timestamps.call_args
            assert call_args.kwargs["job_name"] == ""
