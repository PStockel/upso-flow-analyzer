"""Unit tests for fingerprint fitting ops."""

from unittest.mock import MagicMock, patch

import pytest

from dagster import build_op_context
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig, ModelConfig, ModelLoggingConfig
from flowanalyzer.fingerprint.ops.fitting import load_fingerprint_model_op, log_fingerprint_model_op
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


@pytest.fixture
def mock_context():
    """Create a mock OpExecutionContext for testing."""
    context = build_op_context(
        resources={
            "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
            "set_configuration": False,
            "fp_preprocessing_config": FPPreprocessingConfig(),
            "output_storage": MagicMock(),
        }
    )
    return context


@pytest.fixture
def mock_fp_model():
    """Create a mock fingerprint model."""
    model = MagicMock(spec=BaseAutoEncoder)
    model.run_id = "model_run_id"
    model.name = "test_model"
    model.registered_name = "fp-test-model"
    return model


@pytest.fixture
def mock_sensor_files():
    """Create mock sensor files."""
    return [MagicMock(spec=EmatSensorDataFile) for _ in range(5)]


class TestLoadFingerprintModelOp:
    """Tests for load_fingerprint_model_op."""

    @patch("flowanalyzer.fingerprint.ops.fitting.get_model_from_class")
    @patch("flowanalyzer.fingerprint.ops.fitting.Jobnames")
    def test_load_model_with_config(self, mock_jobnames, mock_get_model):
        """Test loading a model with valid configuration."""
        # Create a context without job_def access requirements
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
                "set_configuration": False,
            }
        )

        # Create a properly typed mock model
        mock_model = MagicMock(spec=BaseAutoEncoder)
        mock_model.registered_name = "fp-test-model"
        mock_get_model.return_value = mock_model

        # Mock Jobnames to avoid job_def access
        mock_jobnames.fingerprint_inference = "fingerprint_inference"

        config = ModelConfig(
            registered_model_name="fp-test-model",
            version=1,
        )

        # Mock the job_def to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context), "job_def", property(lambda self: MagicMock(name="test_job"))
        ):
            result = load_fingerprint_model_op(context, config)

        assert result == mock_model
        mock_get_model.assert_called_once_with(
            model_name="fp-test-model",
            run_id="",
            version=1,
            alias="champion",
        )

    def test_load_model_with_set_configuration(self):
        """Test that model is not loaded when set_configuration is True."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(),
                "set_configuration": True,
            }
        )
        config = ModelConfig()

        result = load_fingerprint_model_op(context, config)

        assert result is None


class TestLogFingerprintModelOp:
    """Tests for log_fingerprint_model_op."""

    @patch("flowanalyzer.fingerprint.ops.fitting.register_fingerprintfitting_run")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_sensor_data")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_dagster_run_config")
    @patch("flowanalyzer.fingerprint.ops.fitting.set_model_name_tag")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_abstract_model")
    @patch("flowanalyzer.fingerprint.ops.fitting.get_tags")
    @patch("flowanalyzer.fingerprint.ops.fitting.get_run_config")
    def test_log_model_without_registration(
        self,
        mock_get_config,
        mock_get_tags,
        mock_log_model,
        mock_set_name,
        mock_log_config,
        mock_log_sensor,
        mock_register,
        mock_sensor_files,
        mock_fp_model,
    ):
        """Test logging model without registration."""

        mock_context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
            }
        )

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}
        mock_set_name.return_value = "fp-test-model"

        config = ModelLoggingConfig(register_model=False)

        # Mock job_def and dagster_run to avoid property errors
        with (
            patch.object(
                type(mock_context),
                "job_def",
                property(lambda self: MagicMock(name="test_job")),
            ),
            patch.object(
                type(mock_context),
                "dagster_run",
                property(lambda self: MagicMock(run_id="dagster_run_id")),
            ),
        ):
            result = log_fingerprint_model_op(
                mock_context,
                mock_sensor_files,
                mock_fp_model,
                config,
            )

        assert result == "test_run_id"
        mock_log_model.assert_called_once()
        mock_fp_model.log_model.assert_called_once()
        mock_register.assert_not_called()

    @patch("flowanalyzer.fingerprint.ops.fitting.register_fingerprintfitting_run")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_sensor_data")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_dagster_run_config")
    @patch("flowanalyzer.fingerprint.ops.fitting.set_model_name_tag")
    @patch("flowanalyzer.fingerprint.ops.fitting.log_abstract_model")
    @patch("flowanalyzer.fingerprint.ops.fitting.get_tags")
    @patch("flowanalyzer.fingerprint.ops.fitting.get_run_config")
    def test_log_model_with_registration(
        self,
        mock_get_config,
        mock_get_tags,
        mock_log_model,
        mock_set_name,
        mock_log_config,
        mock_log_sensor,
        mock_register,
        mock_sensor_files,
        mock_fp_model,
    ):
        """Test logging model with registration."""
        mock_context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
            }
        )

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}
        mock_set_name.return_value = "fp-test-model"

        config = ModelLoggingConfig(register_model=True)

        # Mock job_def and dagster_run to avoid property errors
        with (
            patch.object(
                type(mock_context),
                "job_def",
                property(lambda self: MagicMock(name="test_job")),
            ),
            patch.object(
                type(mock_context),
                "dagster_run",
                property(lambda self: MagicMock(run_id="dagster_run_id")),
            ),
        ):
            result = log_fingerprint_model_op(
                mock_context,
                mock_sensor_files,
                mock_fp_model,
                config,
            )

        assert result == "test_run_id"
        mock_register.assert_called_once()
