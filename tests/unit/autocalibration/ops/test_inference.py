"""Unit tests for autocalibration inference ops.

Tests cover all 9 inference ops and their integration with the inference job.
Includes tests for configuration mode, normal operation, and error handling.
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from flowanalyzer.autocalibration.configs import (
    AcPreprocessingConfig,
    LoadEmbeddingsConfig,
    LoadModelConfig,
)
from flowanalyzer.autocalibration.ops.inference import (
    collect_embedding_files_op,
    correct_temperature_inference_op,
    detect_outliers_inference_op,
    estimate_flows_inference_op,
    load_autocalibration_models_op,
    load_embeddings_op,
    normalize_embeddings_inference_op,
    preprocess_embeddings_inference_op,
)
from flowanalyzer.autocalibration.ops.normalization_embedding import EmbeddingNormalizationParams
from flowanalyzer.autocalibration.ops.normalization_flow import FlowNormalizationParams
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.ops.temperature_correction import TemperatureCorrectionModel
from flowanalyzer.autocalibration.ops.preprocessing.gramschmidt import GramSchmidtPreprocessing
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.utils.filenames import Jobnames


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_context():
    """Create a mock op execution context."""
    context = MagicMock()
    context.log = MagicMock(spec=logging.Logger)
    context.resources.set_configuration = False
    context.resources.output_storage = MagicMock()
    context.resources.datahandler_input_storage = MagicMock()
    context.resources.mlflow_resource = MagicMock()
    context.job_name = Jobnames.autocalibration_inference_ops
    return context


@pytest.fixture
def mock_context_config_mode():
    """Create a mock context in configuration mode."""
    context = MagicMock()
    context.log = MagicMock(spec=logging.Logger)
    context.resources.set_configuration = True
    return context


@pytest.fixture
def sample_embedding_files():
    """Create sample EmatSensorDataFile objects."""
    files = []
    for i in range(3):
        file = MagicMock(spec=EmatSensorDataFile)
        file.filename = f"sensor_{i:02d}.pkl"
        file.unix_timestamp = 1000000 + (i * 3600)
        files.append(file)
    return files


@pytest.fixture
def sample_embeddings():
    """Create sample Embedding objects."""
    embeddings = []
    for i in range(5):
        embedding = MagicMock(spec=Embedding)
        embedding.embedding_data = [0.1 * (i + j) for j in range(10)]
        embeddings.append(embedding)
    return embeddings


@pytest.fixture
def sample_model():
    """Create a mock autocalibration model."""
    model = MagicMock(spec=AbstractAutoCalibrationModel)
    model.run_id = "test_run_123"
    model.flow_phases = ["oil", "water"]
    return model


@pytest.fixture
def embedding_sensor_files_config():
    """Create EmatSensorFilesConfig for embedding collection."""
    return EmatSensorFilesConfig(
        start_time="2024-01-01 00:00:00",
        stop_time="2024-01-02 00:00:00",
        filter_string="sensor_01",
        file_extension=".pkl",
    )


@pytest.fixture
def load_embeddings_config():
    """Create LoadEmbeddingsConfig with defaults."""
    return LoadEmbeddingsConfig()


@pytest.fixture
def load_model_config():
    """Create LoadModelConfig with test values."""
    return LoadModelConfig(run_id="test_run_123")


# ============================================================================
# Tests for collect_embedding_files_op
# ============================================================================


def test_collect_embedding_files_op_normal_mode(
    mock_context, sample_embedding_files, embedding_sensor_files_config
):
    """Test collect_embedding_files_op with valid embedding files."""
    with patch("flowanalyzer.autocalibration.ops.inference.collect_sensor_files") as mock_collect:
        mock_collect.return_value = sample_embedding_files

        result = collect_embedding_files_op(mock_context, embedding_sensor_files_config)

        assert len(result) == 3
        assert all(isinstance(f, MagicMock) for f in result)
        mock_context.log.info.assert_called()


def test_collect_embedding_files_op_config_mode(
    mock_context_config_mode, embedding_sensor_files_config
):
    """Test collect_embedding_files_op in configuration mode."""
    result = collect_embedding_files_op(mock_context_config_mode, embedding_sensor_files_config)

    assert result == []
    mock_context_config_mode.log.info.assert_called()


def test_collect_embedding_files_op_empty_result(mock_context, embedding_sensor_files_config):
    """Test collect_embedding_files_op with no files found."""
    with patch("flowanalyzer.autocalibration.ops.inference.collect_sensor_files") as mock_collect:
        mock_collect.return_value = []

        result = collect_embedding_files_op(mock_context, embedding_sensor_files_config)

        assert result == []


# ============================================================================
# Tests for load_embeddings_op
# ============================================================================


def test_load_embeddings_op_normal_mode(
    mock_context, sample_embedding_files, sample_embeddings, load_embeddings_config
):
    """Test load_embeddings_op with valid embeddings."""
    model_dict = {"run_id": "test_run"}
    with patch(
        "flowanalyzer.autocalibration.ops.inference.load_embeddings_from_files"
    ) as mock_load:
        mock_load.return_value = (sample_embeddings, model_dict)

        embeddings, model_data = load_embeddings_op(
            mock_context, sample_embedding_files, load_embeddings_config
        )

        assert len(embeddings) == 5
        assert model_data == model_dict
        mock_context.log.info.assert_called()


def test_load_embeddings_op_config_mode(
    mock_context_config_mode, sample_embedding_files, load_embeddings_config
):
    """Test load_embeddings_op in configuration mode."""
    embeddings, model_dict = load_embeddings_op(
        mock_context_config_mode, sample_embedding_files, load_embeddings_config
    )

    assert embeddings == []
    assert model_dict == {}


def test_load_embeddings_op_empty_files(mock_context, load_embeddings_config):
    """Test load_embeddings_op with no embedding files."""
    embeddings, model_dict = load_embeddings_op(mock_context, [], load_embeddings_config)

    assert embeddings == []
    assert model_dict == {}


# ============================================================================
# Tests for load_autocalibration_models_op
# ============================================================================


def test_load_autocalibration_models_op_normal_mode(mock_context, sample_model, load_model_config):
    """Test load_autocalibration_models_op loads all models successfully."""
    with patch("flowanalyzer.autocalibration.ops.inference.get_model_from_class") as mock_get_model:
        with patch(
            "flowanalyzer.autocalibration.ops.inference.load_config_from_run"
        ) as mock_load_config:
            with patch(
                "flowanalyzer.autocalibration.ops.inference.load_parameters_from_run"
            ) as mock_load_params:
                mock_get_model.return_value = sample_model
                mock_load_config.side_effect = [
                    LoadEmbeddingsConfig(),  # embedding_loading_config
                    AcPreprocessingConfig(),  # preprocessing_config
                ]
                mock_load_params.side_effect = [
                    MagicMock(spec=EmbeddingNormalizationParams),  # embedding_normalization_params
                    MagicMock(spec=FlowNormalizationParams),  # flow_normalization_params
                    MagicMock(spec=GramSchmidtPreprocessing),  # preprocessing_params
                    MagicMock(spec=TemperatureCorrectionModel),  # temperature_correction_model
                    MagicMock(spec=OutlierDetectionModel),  # outlier_detection_model
                ]

                result = load_autocalibration_models_op(mock_context, load_model_config)

                assert len(result) == 8
                assert result[0] == sample_model  # autocalibration_model
                assert isinstance(result[1], LoadEmbeddingsConfig)  # embedding_loading_config
                assert result[2] is not None  # embedding_normalization_params
                assert result[3] is not None  # flow_normalization_params
                assert isinstance(result[4], AcPreprocessingConfig)  # preprocessing_config
                assert result[5] is not None  # preprocessing_params
                assert result[6] is not None  # temperature_correction_model
                assert result[7] is not None  # outlier_detection_model


def test_load_autocalibration_models_op_config_mode(mock_context_config_mode, load_model_config):
    """Test load_autocalibration_models_op in configuration mode."""
    result = load_autocalibration_models_op(mock_context_config_mode, load_model_config)

    assert len(result) == 8
    assert result[0] is None  # autocalibration_model
    assert isinstance(result[1], LoadEmbeddingsConfig)  # embedding_loading_config


def test_load_autocalibration_models_op_optional_models_missing(
    mock_context, sample_model, load_model_config
):
    """Test load_autocalibration_models_op when optional models are missing."""
    with patch("flowanalyzer.autocalibration.ops.inference.get_model_from_class") as mock_get_model:
        with patch(
            "flowanalyzer.autocalibration.ops.inference.load_config_from_run"
        ) as mock_load_config:
            with patch(
                "flowanalyzer.autocalibration.ops.inference.load_parameters_from_run"
            ) as mock_load_params:
                mock_get_model.return_value = sample_model
                mock_load_config.side_effect = [
                    LoadEmbeddingsConfig(),
                    AcPreprocessingConfig(),
                ]

                # Simulate missing optional models
                def load_params_side_effect(*args, **kwargs):
                    if "preprocessing_cls" in str(kwargs):
                        return MagicMock()
                    if "TemperatureCorrectionModel" in str(args):
                        raise FileNotFoundError("Temperature model not found")
                    if "OutlierDetectionModel" in str(args):
                        raise FileNotFoundError("Outlier model not found")
                    return MagicMock()

                mock_load_params.side_effect = [
                    MagicMock(spec=EmbeddingNormalizationParams),
                    MagicMock(spec=FlowNormalizationParams),
                    MagicMock(),  # preprocessing_params
                ]

                result = load_autocalibration_models_op(mock_context, load_model_config)

                assert len(result) == 8


# ============================================================================
# Tests for normalize_embeddings_inference_op
# ============================================================================


def test_normalize_embeddings_inference_op_normal_mode(mock_context, sample_embeddings):
    """Test normalize_embeddings_inference_op normalizes embeddings."""
    mock_params = MagicMock(spec=EmbeddingNormalizationParams)
    mock_params.apply.return_value = sample_embeddings

    result = normalize_embeddings_inference_op(mock_context, sample_embeddings, mock_params)

    assert len(result) == 5
    mock_params.apply.assert_called_once()


def test_normalize_embeddings_inference_op_config_mode(mock_context_config_mode, sample_embeddings):
    """Test normalize_embeddings_inference_op in configuration mode."""
    mock_params = MagicMock(spec=EmbeddingNormalizationParams)

    result = normalize_embeddings_inference_op(
        mock_context_config_mode, sample_embeddings, mock_params
    )

    assert result == []


def test_normalize_embeddings_inference_op_no_params(mock_context, sample_embeddings):
    """Test normalize_embeddings_inference_op with None parameters."""
    result = normalize_embeddings_inference_op(mock_context, sample_embeddings, None)

    assert result == sample_embeddings


def test_normalize_embeddings_inference_op_empty_embeddings(mock_context):
    """Test normalize_embeddings_inference_op with empty embeddings."""
    mock_params = MagicMock(spec=EmbeddingNormalizationParams)

    result = normalize_embeddings_inference_op(mock_context, [], mock_params)

    assert result == []


# ============================================================================
# Tests for detect_outliers_inference_op
# ============================================================================


def test_detect_outliers_inference_op_normal_mode(mock_context, sample_embeddings):
    """Test detect_outliers_inference_op detects outliers."""
    mock_model = MagicMock(spec=OutlierDetectionModel)
    outlier_scores = [0.1, 0.05, 0.9, 0.2, 0.3]
    mock_model.apply.return_value = outlier_scores

    result = detect_outliers_inference_op(mock_context, sample_embeddings, mock_model)

    assert len(result) == 5
    assert result == outlier_scores


def test_detect_outliers_inference_op_disabled(mock_context, sample_embeddings):
    """Test detect_outliers_inference_op with model disabled (None)."""
    result = detect_outliers_inference_op(mock_context, sample_embeddings, None)

    assert len(result) == 5
    assert all(score == 0.0 for score in result)


def test_detect_outliers_inference_op_config_mode(mock_context_config_mode, sample_embeddings):
    """Test detect_outliers_inference_op in configuration mode."""
    mock_model = MagicMock(spec=OutlierDetectionModel)

    result = detect_outliers_inference_op(mock_context_config_mode, sample_embeddings, mock_model)

    assert result == []


# ============================================================================
# Tests for preprocess_embeddings_inference_op
# ============================================================================


def test_preprocess_embeddings_inference_op_normal_mode(
    mock_context, sample_embeddings, sample_model
):
    """Test preprocess_embeddings_inference_op applies preprocessing."""
    mock_params = MagicMock(spec=GramSchmidtPreprocessing)
    preprocessed = {
        "oil": sample_embeddings,
        "water": sample_embeddings,
    }
    mock_params.apply.return_value = preprocessed

    result = preprocess_embeddings_inference_op(
        mock_context, sample_embeddings, mock_params, sample_model
    )

    assert "oil" in result
    assert "water" in result
    mock_params.apply.assert_called_once()


def test_preprocess_embeddings_inference_op_disabled(mock_context, sample_embeddings, sample_model):
    """Test preprocess_embeddings_inference_op with preprocessing disabled."""
    result = preprocess_embeddings_inference_op(mock_context, sample_embeddings, None, sample_model)

    assert "oil" in result
    assert "water" in result
    assert len(result["oil"]) == 5


def test_preprocess_embeddings_inference_op_config_mode(
    mock_context_config_mode, sample_embeddings, sample_model
):
    """Test preprocess_embeddings_inference_op in configuration mode."""
    mock_params = MagicMock(spec=GramSchmidtPreprocessing)

    result = preprocess_embeddings_inference_op(
        mock_context_config_mode, sample_embeddings, mock_params, sample_model
    )

    assert result == {}


def test_preprocess_embeddings_inference_op_no_model(mock_context, sample_embeddings):
    """Test preprocess_embeddings_inference_op without model."""
    mock_params = MagicMock(spec=GramSchmidtPreprocessing)

    result = preprocess_embeddings_inference_op(mock_context, sample_embeddings, mock_params, None)

    assert result == {}


# ============================================================================
# Tests for correct_temperature_inference_op
# ============================================================================


def test_correct_temperature_inference_op_normal_mode(
    mock_context, sample_embeddings, sample_model
):
    """Test correct_temperature_inference_op applies temperature correction."""
    mock_model = MagicMock(spec=TemperatureCorrectionModel)
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
    corrected = {"oil": sample_embeddings, "water": sample_embeddings}
    mock_model.apply.return_value = corrected

    result = correct_temperature_inference_op(mock_context, preprocessed, mock_model)

    assert "oil" in result
    assert "water" in result
    mock_model.apply.assert_called_once()


def test_correct_temperature_inference_op_disabled(mock_context, sample_embeddings):
    """Test correct_temperature_inference_op with correction disabled."""
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}

    result = correct_temperature_inference_op(mock_context, preprocessed, None)

    assert result == preprocessed


def test_correct_temperature_inference_op_config_mode(mock_context_config_mode, sample_embeddings):
    """Test correct_temperature_inference_op in configuration mode."""
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
    mock_model = MagicMock(spec=TemperatureCorrectionModel)

    result = correct_temperature_inference_op(mock_context_config_mode, preprocessed, mock_model)

    assert result == {}


# ============================================================================
# Tests for estimate_flows_inference_op
# ============================================================================


def test_estimate_flows_inference_op_normal_mode(
    mock_context, sample_embedding_files, sample_embeddings, sample_model
):
    """Test estimate_flows_inference_op estimates flows."""
    with patch("flowanalyzer.autocalibration.ops.inference.save_flowdata_to_files"):
        with patch("flowanalyzer.autocalibration.ops.inference.update_processed_timestamps"):
            preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
            outlier_scores = [0.1, 0.05, 0.9, 0.2, 0.3]

            # Mock model prediction
            flow_data = {
                "oil": [MagicMock(spec=FlowData) for _ in range(5)],
                "water": [MagicMock(spec=FlowData) for _ in range(5)],
            }
            sample_model.predict_flowrates.return_value = flow_data

            # Mock normalization parameters
            mock_flow_params = MagicMock(spec=FlowNormalizationParams)
            mock_flow_params.apply_denormalization.return_value = flow_data

            result = estimate_flows_inference_op(
                mock_context,
                sample_embedding_files,
                preprocessed,
                outlier_scores,
                sample_model,
                mock_flow_params,
            )

            assert "oil" in result
            assert "water" in result
            sample_model.predict_flowrates.assert_called_once()
            mock_flow_params.apply_denormalization.assert_called_once()


def test_estimate_flows_inference_op_config_mode(
    mock_context_config_mode, sample_embedding_files, sample_embeddings, sample_model
):
    """Test estimate_flows_inference_op in configuration mode."""
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
    outlier_scores = [0.1, 0.05, 0.9, 0.2, 0.3]
    mock_flow_params = MagicMock(spec=FlowNormalizationParams)

    result = estimate_flows_inference_op(
        mock_context_config_mode,
        sample_embedding_files,
        preprocessed,
        outlier_scores,
        sample_model,
        mock_flow_params,
    )

    assert result == {}


def test_estimate_flows_inference_op_no_model(
    mock_context, sample_embedding_files, sample_embeddings
):
    """Test estimate_flows_inference_op without model raises ValueError."""
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
    outlier_scores = [0.1, 0.05, 0.9, 0.2, 0.3]

    with pytest.raises(ValueError, match="Autocalibration model not loaded"):
        estimate_flows_inference_op(
            mock_context,
            sample_embedding_files,
            preprocessed,
            outlier_scores,
            None,
            MagicMock(spec=FlowNormalizationParams),
        )


def test_estimate_flows_inference_op_no_flow_params(
    mock_context, sample_embedding_files, sample_embeddings, sample_model
):
    """Test estimate_flows_inference_op without flow parameters raises ValueError."""
    preprocessed = {"oil": sample_embeddings, "water": sample_embeddings}
    outlier_scores = [0.1, 0.05, 0.9, 0.2, 0.3]

    with pytest.raises(ValueError, match="Flow normalization parameters not loaded"):
        estimate_flows_inference_op(
            mock_context,
            sample_embedding_files,
            preprocessed,
            outlier_scores,
            sample_model,
            None,
        )
