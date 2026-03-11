"""Unit tests for MLflow decorators in decorators.py."""

from unittest.mock import MagicMock, patch

import pytest

from dagster import AssetExecutionContext, AssetKey, Output
from flowanalyzer.autocalibration.core.normalization_embedding import EmbeddingNormalizationParams
from flowanalyzer.autocalibration.core.outlier_detection import OutlierDetectionModel
from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel

# --- Fixtures ---


@pytest.fixture
def mock_context():
    """Mocks the Dagster AssetExecutionContext and the MLflow resource."""
    mock_ctx = MagicMock(spec=AssetExecutionContext)

    # Mock the resource chain: context.resources.mlflow_resource.mlflow_run_id
    mock_mlflow = MagicMock()
    mock_mlflow.mlflow_run_id = "test_run_id_123"

    mock_ctx.resources.mlflow_resource = mock_mlflow
    mock_ctx.log = MagicMock()

    # Default asset key (can be overridden in individual tests)
    mock_ctx.asset_key = AssetKey(["default_asset_name"])
    mock_ctx.job_name = "test_jobname"

    return mock_ctx


@pytest.fixture
def mock_save_config():
    """Patches 'save_config_to_run'."""
    with patch("flowanalyzer.automation.decorators.save_config_to_run") as mock:
        yield mock


@pytest.fixture
def mock_save_param():
    """Patches 'save_parameter_to_run'."""
    with patch("flowanalyzer.automation.decorators.save_parameter_to_run") as mock:
        yield mock


# --- Tests for: with_mlflow_config_saving ---


def test_with_mlflow_config_saving_generator_saves_matching_outputs(mock_context, mock_save_config):
    """Test that a generator asset (yield) correctly saves outputs containing 'config'."""

    @with_mlflow_config_saving
    def generator_asset(context):
        """Yields multiple outputs to test filtering logic."""
        # Should be saved (contains "config")
        yield Output({"param": 1}, output_name="model_config")
        # Should NOT be saved (no "config")
        yield Output([1, 2, 3], output_name="embedding_files")

    list(generator_asset(context=mock_context))
    mock_save_config.assert_called_once()

    # Verify arguments: obj, run_id, subdir, logger
    call_args = mock_save_config.call_args
    assert call_args[0][0] == {"param": 1}  # The object passed
    assert call_args[1]["run_id"] == "test_run_id_123"


def test_with_mlflow_config_saving_return_saves_matching_asset_name(mock_context, mock_save_config):
    """Test that a return asset is saved if the asset name contains 'config'."""

    mock_context.asset_key = AssetKey(["preprocessing", "normalization_config"])

    @with_mlflow_config_saving
    def standard_asset(context):
        """A simple asset function that returns a config dictionary."""
        return {"mean": 0.5}

    result = standard_asset(context=mock_context)

    assert result == {"mean": 0.5}
    mock_save_config.assert_called_once()
    assert mock_save_config.call_args[0][0] == {"mean": 0.5}


def test_with_mlflow_config_saving_propagates_exception_on_failure(mock_context, mock_save_config):
    """Test that exceptions during saving are raised to fail the asset (ensuring atomicity)."""

    mock_save_config.side_effect = ConnectionError("MLflow is down!")

    @with_mlflow_config_saving
    def buggy_asset(context):
        """A simple asset function that yields a config output."""
        yield Output({}, output_name="my_config")

    with pytest.raises(ConnectionError, match="MLflow is down!"):
        list(buggy_asset(context=mock_context))

    mock_context.log.error.assert_called()


def test_with_mlflow_config_saving_extracts_context_from_kwargs(mock_context, mock_save_config):
    """Test that context is correctly extracted if passed as a keyword argument."""

    @with_mlflow_config_saving
    def kwarg_asset(data, context=None):
        """A simple asset function with context as kwarg."""
        return {"conf": 1}

    # Pass context as kwarg, asset name matches "config"
    mock_context.asset_key = AssetKey(["my_config"])
    kwarg_asset("data", context=mock_context)

    mock_save_config.assert_called_once()


# --- Tests for: with_mlflow_parameter_saving ---


def test_with_mlflow_parameter_saving_filters_correctly(mock_context, mock_save_param):
    """Test the class filtering (only parameters and auxillary models should be saved)."""

    @with_mlflow_parameter_saving
    def param_asset(context):
        """Yields multiple outputs to test filtering logic."""
        # 1. save auxiliary model
        yield Output(OutlierDetectionModel(), output_name="outlier_detection_model")
        # 2. save params class
        yield Output(EmbeddingNormalizationParams(), output_name="normalization_parameters")
        # 3. do not save main model
        yield Output(
            BayesianRidgeModel(
                flow_phases=["test_phase"], bayes_alpha_1=1.0e-3, bayes_alpha_2=1.0e-2
            ),
            output_name="bayesian_ridge_model",
        )
        yield Output([1, 2, 3], output_name="not_a_model_or_param")

    list(param_asset(context=mock_context))
    assert mock_save_param.call_count == 2

    saved_objects = [call_args[0][0] for call_args in mock_save_param.call_args_list]
    assert any(isinstance(obj, OutlierDetectionModel) for obj in saved_objects)
    assert any(isinstance(obj, EmbeddingNormalizationParams) for obj in saved_objects)
    assert not any(isinstance(obj, BayesianRidgeModel) for obj in saved_objects)
    assert not any(isinstance(obj, list) for obj in saved_objects)


def test_with_mlflow_parameter_saving_skips_none_values(mock_context, mock_save_param):
    """Test that None values are logged as warnings and NOT saved."""

    @with_mlflow_parameter_saving
    def none_asset(context):
        """Yields an output that is None and should be skipped."""
        yield Output(None, output_name="empty_parameters")

    list(none_asset(context=mock_context))

    mock_save_param.assert_not_called()
    mock_context.log.warning.assert_called_with(
        "[Decorator] 'empty_parameters' is None, skipping save to mlflow."
    )
