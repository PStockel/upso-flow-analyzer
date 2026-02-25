"""Unit tests for Emlichheim fitting ops.

Tests cover noise cleaning model fitting and logging operations including
configuration mode, memory limits, and error handling.
"""

from unittest.mock import MagicMock, patch

import pytest
from dagster._core.errors import DagsterInvalidPropertyError

from dagster import build_op_context
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.emlichheim.ops.fitting import (
    fit_noise_cleaning_model_op,
    log_noise_cleaning_model_op,
)
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel


@pytest.fixture
def mock_sensor_files():
    """Create mock sensor files for testing."""
    return [MagicMock(spec=EmatSensorDataFile) for _ in range(10)]


@pytest.fixture
def mock_noise_cleaning_model():
    """Create a mock noise cleaning model."""
    model = MagicMock(spec=EmlichheimNoiseCleaningModel)
    model.name = "ex-emlichheimnoisecleaning"
    model.nco_frequency = 20000.0
    return model


class TestFitNoiseCleaningModelOp:
    """Tests for fit_noise_cleaning_model_op."""

    @patch("flowanalyzer.emlichheim.ops.fitting.read_doppler_signals_from_hdf5")
    @patch("flowanalyzer.emlichheim.ops.fitting.check_batch_size_doppler_data")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_model_from_class")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_nco_frequency")
    def test_fit_noise_cleaning_model_op_success(
        self,
        mock_get_nco,
        mock_get_model,
        mock_check_batch,
        mock_read_doppler,
        mock_sensor_files,
        mock_noise_cleaning_model,
    ):
        """Test successful noise cleaning model fitting."""
        context = build_op_context(
            resources={
                "set_configuration": False,
            }
        )

        mock_get_nco.return_value = 20000.0
        mock_get_model.return_value = mock_noise_cleaning_model
        mock_check_batch.return_value = 10
        mock_read_doppler.return_value = [MagicMock() for _ in range(5)]

        result = fit_noise_cleaning_model_op(context, mock_sensor_files)

        assert result == mock_noise_cleaning_model
        mock_get_nco.assert_called_once_with(mock_sensor_files[0])
        mock_get_model.assert_called_once_with(
            model_name="ex-emlichheimnoisecleaning",
            nco_frequency=20000.0,
            logger=context.log,
        )
        mock_check_batch.assert_called_once_with(
            sensor_files=mock_sensor_files,
            batch_size_in=10,
            logger=context.log,
        )
        assert mock_read_doppler.call_count == 10
        mock_noise_cleaning_model.fit.assert_called_once()

    def test_fit_noise_cleaning_model_op_config_mode(self, mock_sensor_files):
        """Test that model fitting is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "set_configuration": True,
            }
        )

        result = fit_noise_cleaning_model_op(context, mock_sensor_files)

        assert result is None

    @patch("flowanalyzer.emlichheim.ops.fitting.read_doppler_signals_from_hdf5")
    @patch("flowanalyzer.emlichheim.ops.fitting.check_batch_size_doppler_data")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_model_from_class")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_nco_frequency")
    def test_fit_noise_cleaning_model_op_memory_limit(
        self,
        mock_get_nco,
        mock_get_model,
        mock_check_batch,
        mock_read_doppler,
        mock_sensor_files,
        mock_noise_cleaning_model,
    ):
        """Test that memory limit reduces number of processed files."""
        context = build_op_context(
            resources={
                "set_configuration": False,
            }
        )

        mock_get_nco.return_value = 20000.0
        mock_get_model.return_value = mock_noise_cleaning_model
        mock_check_batch.return_value = 5
        mock_read_doppler.return_value = [MagicMock() for _ in range(5)]

        result = fit_noise_cleaning_model_op(context, mock_sensor_files)

        assert result == mock_noise_cleaning_model
        assert mock_read_doppler.call_count == 5


class TestLogNoiseCleaningModelOp:
    """Tests for log_noise_cleaning_model_op."""

    @patch("flowanalyzer.emlichheim.ops.fitting.add_description_to_run")
    @patch("flowanalyzer.emlichheim.ops.fitting.log_abstract_model")
    @patch("flowanalyzer.emlichheim.ops.fitting.set_model_name_tag")
    @patch("flowanalyzer.emlichheim.ops.fitting.log_dagster_run_config")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_tags")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_run_config")
    def test_log_noise_cleaning_model_op_success(
        self,
        mock_get_config,
        mock_get_tags,
        mock_log_config,
        mock_set_name,
        mock_log_model,
        mock_add_description,
        mock_noise_cleaning_model,
    ):
        """Test successful model logging."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_mlflow_run_id"),
                "set_configuration": False,
            }
        )

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}

        # Mock job_name and dagster_run to avoid property errors
        with (
            patch.object(
                type(context),
                "job_name",
                property(lambda self: "test_job"),
            ),
            patch.object(
                type(context),
                "dagster_run",
                property(lambda self: MagicMock(run_id="test_dagster_run_id")),
            ),
        ):
            log_noise_cleaning_model_op(context, mock_noise_cleaning_model)

        mock_log_config.assert_called_once_with(config={"test": "config"})
        mock_set_name.assert_called_once_with(
            job_name="test_job",
            model=mock_noise_cleaning_model,
            job_config={"test": "config"},
            logger=context.log,
        )
        mock_log_model.assert_called_once_with(
            model=mock_noise_cleaning_model,
            run_id="test_mlflow_run_id",
            tags={"test": "tag"},
        )
        mock_add_description.assert_called_once_with(
            jobname="test_job",
            dagster_run_id="test_dagster_run_id",
            mlflow_run_id="test_mlflow_run_id",
            model=mock_noise_cleaning_model,
            run_config={"test": "config"},
        )

    def test_log_noise_cleaning_model_op_config_mode(self, mock_noise_cleaning_model):
        """Test that logging is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(),
                "set_configuration": True,
            }
        )

        log_noise_cleaning_model_op(context, mock_noise_cleaning_model)

    @patch("flowanalyzer.emlichheim.ops.fitting.add_description_to_run")
    @patch("flowanalyzer.emlichheim.ops.fitting.log_abstract_model")
    @patch("flowanalyzer.emlichheim.ops.fitting.set_model_name_tag")
    @patch("flowanalyzer.emlichheim.ops.fitting.log_dagster_run_config")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_tags")
    @patch("flowanalyzer.emlichheim.ops.fitting.get_run_config")
    def test_log_noise_cleaning_model_op_handles_context_error(
        self,
        mock_get_config,
        mock_get_tags,
        mock_log_config,
        mock_set_name,
        mock_log_model,
        mock_add_description,
        mock_noise_cleaning_model,
    ):
        """Test that job_name fallback works when context raises error."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_mlflow_run_id"),
                "set_configuration": False,
            }
        )

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}

        # Mock job_def to raise DagsterInvalidPropertyError
        with (
            patch.object(
                type(context),
                "job_def",
                property(
                    lambda self: (_ for _ in ()).throw(
                        DagsterInvalidPropertyError("Job name not available")
                    )
                ),
            ),
            patch.object(
                type(context),
                "dagster_run",
                property(lambda self: MagicMock(run_id="test_dagster_run_id")),
            ),
        ):
            log_noise_cleaning_model_op(context, mock_noise_cleaning_model)

        mock_add_description.assert_called_once()
        call_args = mock_add_description.call_args
        assert call_args.kwargs["jobname"] == ""
