"""Unit tests for fingerprint fitting ops."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from dagster import build_op_context
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig, ModelConfig, ModelLoggingConfig
from flowanalyzer.fingerprint.ops.fitting import (
    InconsistentConfigurationError,
    fit_normalization_parameters_op,
    load_fingerprint_model_op,
    log_fingerprint_model_op,
    save_fitting_configs_op,
    train_fingerprint_model_op,
)
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams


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
    context.log = Mock()
    return context


@pytest.fixture
def mock_fp_model():
    """Create a mock fingerprint model."""
    model = MagicMock()
    model.run_id = "model_run_id"
    model.name = "test_model"
    model.registered_name = "fp-test-model"
    return model


@pytest.fixture
def mock_sensor_files():
    """Create mock sensor files."""
    return [MagicMock() for _ in range(5)]


class TestLoadFingerprintModelOp:
    """Tests for load_fingerprint_model_op."""

    @patch("flowanalyzer.fingerprint.ops.fitting.get_model_from_class")
    def test_load_model_with_config(self, mock_get_model, mock_context):
        """Test loading a model with valid configuration."""
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        config = ModelConfig(
            registered_model_name="fp-test-model",
            version=1,
        )

        result = load_fingerprint_model_op(mock_context, config)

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


class TestSaveFittingConfigsOp:
    """Tests for save_fitting_configs_op."""

    @patch("flowanalyzer.fingerprint.ops.fitting.load_config_from_run")
    def test_save_configs_loads_from_model_run(self, mock_load_config, mock_context, mock_fp_model):
        """Test that configs are loaded from model run when available."""
        cleaning_config = CleaningConfig()
        sampling_config = SamplingConfig()
        loading_config = LoadMeasurementsConfig()

        mock_load_config.side_effect = [cleaning_config, sampling_config, loading_config]

        result = save_fitting_configs_op(mock_context, mock_fp_model)

        # Result should be a tuple of Outputs
        assert len(result) == 3

    @patch("flowanalyzer.fingerprint.ops.fitting.load_config_from_run")
    def test_save_configs_fallback_to_preprocessing_config(
        self, mock_load_config, mock_context, mock_fp_model
    ):
        """Test that configs fall back to preprocessing config when not found."""
        # Simulate FileNotFoundError for all config types
        mock_load_config.side_effect = FileNotFoundError("Config not found")

        result = save_fitting_configs_op(mock_context, mock_fp_model)

        # Should still return 3 outputs (from preprocessing config fallback)
        assert len(result) == 3


class TestFitNormalizationParametersOp:
    """Tests for fit_normalization_parameters_op."""

    @patch("flowanalyzer.fingerprint.ops.fitting.fit_normalization_in_batches")
    @patch("flowanalyzer.fingerprint.ops.fitting.DataLoader")
    @patch("flowanalyzer.fingerprint.ops.fitting.BscanSampler")
    @patch("flowanalyzer.fingerprint.ops.fitting.RawBscanDataset")
    @patch("flowanalyzer.fingerprint.ops.fitting.check_batch_size_for_bscan")
    def test_fit_normalization_creates_parameters(
        self,
        mock_check_batch,
        mock_dataset,
        mock_sampler,
        mock_dataloader,
        mock_fit,
        mock_context,
        mock_sensor_files,
        mock_fp_model,
    ):
        """Test that normalization parameters are fitted correctly."""
        mock_check_batch.return_value = 32
        mock_norm_params = BscanNormalizationParams()
        mock_fit.return_value = mock_norm_params

        loading_config = LoadMeasurementsConfig()
        cleaning_config = CleaningConfig()
        sampling_config = SamplingConfig()

        result = fit_normalization_parameters_op(
            mock_context,
            mock_sensor_files,
            mock_fp_model,
            loading_config,
            cleaning_config,
            sampling_config,
        )

        assert result == mock_norm_params
        mock_fit.assert_called_once()

    @patch("flowanalyzer.fingerprint.ops.fitting.load_parameters_from_run")
    def test_fit_normalization_metric_mismatch_raises_error(
        self,
        mock_load_params,
        mock_context,
        mock_sensor_files,
        mock_fp_model,
    ):
        """Test that inconsistent normalization metric raises error."""
        # Set up preprocessing config to not reset parameters
        mock_context.resources.fp_preprocessing_config.reset_parameters = False
        mock_context.resources.fp_preprocessing_config.normalization_metric = "max"

        # Load parameters with different metric
        loaded_params = BscanNormalizationParams(metric="std")
        mock_load_params.return_value = loaded_params

        loading_config = LoadMeasurementsConfig()
        cleaning_config = CleaningConfig()
        sampling_config = SamplingConfig()

        with pytest.raises(InconsistentConfigurationError):
            fit_normalization_parameters_op(
                mock_context,
                mock_sensor_files,
                mock_fp_model,
                loading_config,
                cleaning_config,
                sampling_config,
            )


class TestTrainFingerprintModelOp:
    """Tests for train_fingerprint_model_op."""

    def test_train_model_returns_model(self, mock_context, mock_fp_model):
        """Test that train op returns the model."""
        result = train_fingerprint_model_op(mock_context, mock_fp_model)

        assert result == mock_fp_model
        mock_context.log.info.assert_called()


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
        mock_context.log = Mock()
        mock_context.dagster_run = SimpleNamespace(run_id="dagster_run_id")
        mock_context.job_def = SimpleNamespace(name="test_job")

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}
        mock_set_name.return_value = "fp-test-model"
        mock_fp_model.log_model = Mock()

        config = ModelLoggingConfig(register_model=False)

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
        mock_context.log = Mock()
        mock_context.dagster_run = SimpleNamespace(run_id="dagster_run_id")
        mock_context.job_def = SimpleNamespace(name="test_job")

        mock_get_config.return_value = {"test": "config"}
        mock_get_tags.return_value = {"test": "tag"}
        mock_set_name.return_value = "fp-test-model"
        mock_fp_model.log_model = Mock()

        config = ModelLoggingConfig(register_model=True)

        result = log_fingerprint_model_op(
            mock_context,
            mock_sensor_files,
            mock_fp_model,
            config,
        )

        assert result == "test_run_id"
        mock_register.assert_called_once()
