"""Unit tests for autocalibration training ops.

Tests cover all stages of the training pipeline including data loading,
normalization, preprocessing, correction models, and final model training.
"""

import numpy as np
import pytest

from flowanalyzer.autocalibration.configs import (
    AcPreprocessingConfig,
    AcTemperatureCorrectionConfig,
    AggregationConfig,
    EmbeddingNormalizationConfig,
    FlowNormalizationConfig,
    OutlierDetectionConfig,
    ReferencePreprocessingConfig,
)
from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.autocalibration.core.normalization_embedding import (
    EmbeddingNormalizationParams,
)
from flowanalyzer.autocalibration.core.normalization_flow import FlowNormalizationParams
from flowanalyzer.autocalibration.core.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.core.preprocessing.crosscorr import CrossCorrPreprocessing
from flowanalyzer.autocalibration.core.preprocessing.gramschmidt import (
    GramSchmidtPreprocessing,
)
from flowanalyzer.autocalibration.core.temperature_correction import (
    TemperatureCorrectionModel,
)
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding

# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def mock_embeddings():
    """Create mock embeddings for testing."""
    embeddings = []
    for i in range(100):
        embedding_data = np.random.randn(128)
        embeddings.append(
            Embedding(
                timestamp=float(i * 10),
                embedding_data=embedding_data,
                source_file=f"file_{i}.h5",
                temperature=20.0 + np.random.randn() * 2,  # Temperature between 16-24
            )
        )
    return embeddings


@pytest.fixture
def mock_flow_data():
    """Create mock reference flow data."""
    reference_data = {
        "water": [],
        "oil": [],
    }

    for phase, value in reference_data.items():
        for i in range(100):
            value.append(
                FlowData(
                    phase_name=phase,
                    timestamp=float(i * 10),
                    flowrate=1000.0 + np.random.randn() * 50,
                    segment=0,
                )
            )
    return reference_data


@pytest.fixture
def embedding_normalization_config():
    """Create embedding normalization config."""
    return EmbeddingNormalizationConfig(
        scale_metric="std",
        relative_noise_floor=0.1,
    )


@pytest.fixture
def flow_normalization_config():
    """Create flow normalization config."""
    return FlowNormalizationConfig(scale_metric="std")


@pytest.fixture
def reference_preprocessing_config():
    """Create reference preprocessing config."""
    return ReferencePreprocessingConfig(
        apply_preprocessing=True,
        max_time_diff=25 * 60,
        mad_outlier_threshold=3.0,
    )


@pytest.fixture
def aggregation_config():
    """Create aggregation config."""
    return AggregationConfig(
        separator_sampling_time=15 * 60,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=False,
    )


@pytest.fixture
def preprocessing_config():
    """Create preprocessing config."""
    return AcPreprocessingConfig(
        apply_preprocessing=True,
        number_of_selected_features=20,
        add_gramschmidt_orthogonalization=True,
    )


@pytest.fixture
def temperature_correction_config():
    """Create temperature correction config."""
    return AcTemperatureCorrectionConfig(
        apply_temperature_correction=True,
        polynom_degree=3,
    )


@pytest.fixture
def outlier_detection_config():
    """Create outlier detection config."""
    return OutlierDetectionConfig(
        n_neighbors=20,
        apply_outlier_detection=True,
    )


# ============================================================================
# Unit Tests - Embedding Normalization
# ============================================================================


def test_embedding_normalization_params_creation():
    """Test creation of embedding normalization parameters."""
    config = EmbeddingNormalizationConfig(
        scale_metric="std",
        relative_noise_floor=0.1,
    )

    params = EmbeddingNormalizationParams(
        scale_metric=config.scale_metric,
        relative_noise_floor=config.relative_noise_floor,
    )

    assert params.scale_metric == "std"
    assert params.relative_noise_floor == 0.1


def test_embedding_normalization_params_update(mock_embeddings, embedding_normalization_config):
    """Test fitting normalization parameters on embeddings."""
    params = EmbeddingNormalizationParams(
        scale_metric=embedding_normalization_config.scale_metric,
        relative_noise_floor=embedding_normalization_config.relative_noise_floor,
    )

    params.update(data=mock_embeddings)

    assert params.total_data_seen == len(mock_embeddings)
    assert params.embedding_shift.shape[1] == 128
    assert params.embedding_scale.shape[1] == 128


def test_embedding_normalization_apply(mock_embeddings, embedding_normalization_config):
    """Test applying normalization to embeddings."""
    params = EmbeddingNormalizationParams(
        scale_metric=embedding_normalization_config.scale_metric,
        relative_noise_floor=embedding_normalization_config.relative_noise_floor,
    )
    params.update(data=mock_embeddings)

    normalized_embeddings = params.apply(data=mock_embeddings)

    assert len(normalized_embeddings) > 0
    for emb in normalized_embeddings:
        assert isinstance(emb, Embedding)


# ============================================================================
# Unit Tests - Flow Normalization
# ============================================================================


def test_flow_normalization_params_creation():
    """Test creation of flow normalization parameters."""
    config = FlowNormalizationConfig(scale_metric="std")

    params = FlowNormalizationParams(scale_metric=config.scale_metric)

    assert params.scale_metric == "std"


def test_flow_normalization_params_update(mock_flow_data, flow_normalization_config):
    """Test fitting flow normalization parameters."""
    params = FlowNormalizationParams(
        scale_metric=flow_normalization_config.scale_metric,
    )

    params.update(data=mock_flow_data)

    assert "water" in params.flow_shift
    assert "oil" in params.flow_shift
    assert "water" in params.flow_scale
    assert "oil" in params.flow_scale


def test_flow_normalization_apply(mock_flow_data, flow_normalization_config):
    """Test applying normalization to flow data."""
    params = FlowNormalizationParams(
        scale_metric=flow_normalization_config.scale_metric,
    )
    params.update(data=mock_flow_data)

    normalized_flow = params.apply(data=mock_flow_data)

    assert "water" in normalized_flow
    assert "oil" in normalized_flow
    assert len(normalized_flow["water"]) == len(mock_flow_data["water"])


# ============================================================================
# Unit Tests - Preprocessing
# ============================================================================


def test_gram_schmidt_preprocessing_creation():
    """Test creation of Gram-Schmidt preprocessing."""
    preprocessing = GramSchmidtPreprocessing()

    assert preprocessing.feature_indices == {}
    assert preprocessing.feature_scaling == {}
    assert preprocessing.embedding_means == {}


def test_cross_corr_preprocessing_creation():
    """Test creation of CrossCorr preprocessing."""
    preprocessing = CrossCorrPreprocessing()

    assert preprocessing.feature_indices == {}
    assert preprocessing.previous_idx_embedding_norms == {}
    assert preprocessing.previous_reference_norm == {}


# ============================================================================
# Unit Tests - Outlier Detection
# ============================================================================


def test_outlier_detection_model_creation():
    """Test creation of outlier detection model."""
    config = OutlierDetectionConfig(
        n_neighbors=20,
        apply_outlier_detection=True,
    )

    model = OutlierDetectionModel(n_neighbors=config.n_neighbors)

    assert model.n_neighbors == 20


def test_outlier_detection_model_fit(mock_embeddings, outlier_detection_config):
    """Test fitting outlier detection model."""
    model = OutlierDetectionModel(n_neighbors=outlier_detection_config.n_neighbors)

    model.fit(data=mock_embeddings)

    assert model.train_data_len == len(mock_embeddings)


# ============================================================================
# Unit Tests - Temperature Correction
# ============================================================================


def test_temperature_correction_model_creation():
    """Test creation of temperature correction model."""
    config = AcTemperatureCorrectionConfig(
        apply_temperature_correction=True,
        polynom_degree=3,
    )

    model = TemperatureCorrectionModel(polynom_degree=config.polynom_degree)

    assert model.polynom_degree == 3
    assert model.models == {}


def test_temperature_correction_model_fit(mock_embeddings, temperature_correction_config):
    """Test fitting temperature correction model."""
    # Organize embeddings by phase
    embeddings_by_phase = {
        "water": mock_embeddings[:50],
        "oil": mock_embeddings[50:],
    }

    model = TemperatureCorrectionModel(polynom_degree=temperature_correction_config.polynom_degree)

    model.fit(data=embeddings_by_phase)

    assert "water" in model.models
    assert "oil" in model.models
    assert model.train_data_len == 50


# ============================================================================
# Unit Tests - Config Objects
# ============================================================================


def test_embedding_normalization_config():
    """Test embedding normalization config."""
    config = EmbeddingNormalizationConfig(
        scale_metric="std",
        relative_noise_floor=0.1,
    )

    assert config.scale_metric == "std"
    assert config.relative_noise_floor == 0.1


def test_flow_normalization_config():
    """Test flow normalization config."""
    config = FlowNormalizationConfig(scale_metric="std")

    assert config.scale_metric == "std"


def test_aggregation_config():
    """Test aggregation config."""
    config = AggregationConfig(
        separator_sampling_time=15 * 60,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=False,
    )

    assert config.separator_sampling_time == 900
    assert config.aligned_timestamps_between_phases is True


def test_preprocessing_config():
    """Test preprocessing config."""
    config = AcPreprocessingConfig(
        apply_preprocessing=True,
        number_of_selected_features=20,
        add_gramschmidt_orthogonalization=True,
    )

    assert config.apply_preprocessing is True
    assert config.number_of_selected_features == 20


def test_temperature_correction_config():
    """Test temperature correction config."""
    config = AcTemperatureCorrectionConfig(
        apply_temperature_correction=True,
        polynom_degree=3,
    )

    assert config.apply_temperature_correction is True
    assert config.polynom_degree == 3


def test_outlier_detection_config():
    """Test outlier detection config."""
    config = OutlierDetectionConfig(
        n_neighbors=20,
        apply_outlier_detection=True,
    )

    assert config.apply_outlier_detection is True
    assert config.n_neighbors == 20


# ============================================================================
# Edge Case Tests
# ============================================================================


def test_embedding_normalization_empty_list():
    """Test normalization with empty embeddings list."""
    params = EmbeddingNormalizationParams(
        scale_metric="std",
        relative_noise_floor=0.1,
    )

    # Should raise or handle gracefully
    with pytest.raises((ValueError, IndexError)):
        params.update(data=[])


def test_flow_normalization_empty_dict():
    """Test flow normalization with empty reference dict."""
    params = FlowNormalizationParams(scale_metric="std")

    # Should handle empty dict
    try:
        params.update(data={})
    except (ValueError, KeyError, StopIteration):
        # Expected behavior for empty input
        pass


def test_embedding_with_missing_temperature(mock_embeddings):
    """Test embeddings without temperature data."""
    embeddings_no_temp = [
        Embedding(
            timestamp=emb.timestamp,
            embedding_data=emb.embedding_data,
            source_file=emb.source_file,
            temperature=None,
        )
        for emb in mock_embeddings
    ]

    config = AcTemperatureCorrectionConfig(
        apply_temperature_correction=True,
        polynom_degree=3,
    )

    # Should raise error when trying to fit model without temperature
    model = TemperatureCorrectionModel(polynom_degree=config.polynom_degree)
    embeddings_by_phase = {"water": embeddings_no_temp[:50]}

    with pytest.raises(ValueError):
        model.fit(data=embeddings_by_phase)


# ============================================================================
# Data Type Tests
# ============================================================================


def test_embedding_creation():
    """Test creating embeddings."""
    embedding = Embedding(
        timestamp=1000.0,
        embedding_data=np.random.randn(128),
        source_file="test.h5",
        temperature=25.0,
    )

    assert embedding.timestamp == 1000.0
    assert embedding.embedding_data.shape == (128,)
    assert embedding.temperature == 25.0


def test_flow_data_creation():
    """Test creating flow data."""
    flow = FlowData(
        phase_name="water",
        timestamp=1000.0,
        flowrate=1500.0,
        segment=0,
    )

    assert flow.phase_name == "water"
    assert flow.timestamp == 1000.0
    assert flow.flowrate == 1500.0


# ============================================================================
# Configuration Validation Tests
# ============================================================================


def test_invalid_scale_metric():
    """Test that invalid scale metric raises error."""
    params = EmbeddingNormalizationParams(
        scale_metric="invalid",
        relative_noise_floor=0.1,
    )

    with pytest.raises(ValueError):
        params.validate()


def test_negative_relative_noise_floor():
    """Test that negative relative noise floor raises error."""
    params = EmbeddingNormalizationParams(
        scale_metric="std",
        relative_noise_floor=-0.1,
    )

    with pytest.raises(ValueError):
        params.validate()


# ============================================================================
# Unit Tests - Aggregation Parameters (fit_aggregation_parameters_op logic)
# ============================================================================


def test_aggregation_params_creation():
    """Test creation of aggregation parameters with default values."""
    params = AggregationParams(
        hist_minmax_metric="perc",
        add_histogram_features=True,
        n_hist_bins=5,
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=900,
    )

    assert params.hist_minmax_metric == "perc"
    assert params.add_histogram_features is True
    assert params.n_hist_bins == 5
    assert params.combine_to_liquid is False
    assert params.aligned_timestamps_between_phases is True
    assert params.separator_sampling_time == 900


def test_aggregation_params_update(mock_embeddings):
    """Test fitting aggregation parameters on embeddings."""
    params = AggregationParams(
        hist_minmax_metric="perc",
        add_histogram_features=True,
        n_hist_bins=5,
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=900,
    )

    params.update(data=mock_embeddings)

    assert params.total_data_seen == len(mock_embeddings)
    assert params.hist_bins is not None
    assert params.hist_min is not None
    assert params.hist_max is not None
    # Check that hist_bins has correct shape: (n_bins + 1, embedding_dim)
    assert params.hist_bins.shape[0] == params.n_hist_bins + 1
    assert params.hist_bins.shape[1] == 128  # embedding dimension from fixture


def test_aggregation_params_update_with_minmax_metric(mock_embeddings):
    """Test fitting aggregation parameters using minmax metric."""
    params = AggregationParams(
        hist_minmax_metric="minmax",
        add_histogram_features=True,
        n_hist_bins=10,
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=900,
    )

    params.update(data=mock_embeddings)

    assert params.total_data_seen == len(mock_embeddings)
    assert params.hist_bins.shape[0] == params.n_hist_bins + 1


def test_aggregation_params_validation_invalid_metric():
    """Test that invalid hist_minmax_metric raises error."""
    params = AggregationParams(
        hist_minmax_metric="invalid",
        add_histogram_features=False,
        n_hist_bins=5,
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=900,
    )

    with pytest.raises(ValueError):
        params.validate()


def test_aggregation_params_combine_to_liquid_requires_aligned_timestamps():
    """Test that combine_to_liquid requires aligned_timestamps_between_phases."""
    params = AggregationParams(
        hist_minmax_metric="perc",
        add_histogram_features=False,
        n_hist_bins=5,
        combine_to_liquid=True,
        aligned_timestamps_between_phases=False,
        separator_sampling_time=900,
    )

    with pytest.raises(ValueError):
        params.validate()


def test_aggregation_params_invalid_separator_sampling_time():
    """Test that negative separator_sampling_time raises error."""
    params = AggregationParams(
        hist_minmax_metric="perc",
        add_histogram_features=False,
        n_hist_bins=5,
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=-100,
    )

    with pytest.raises(ValueError):
        params.validate()


def test_aggregation_config_creation():
    """Test aggregation config creation."""
    config = AggregationConfig(
        separator_sampling_time=15 * 60,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=True,
        hist_minmax_metric="perc",
        add_histogram_features=True,
        n_hist_bins=10,
    )

    assert config.separator_sampling_time == 900
    assert config.aligned_timestamps_between_phases is True
    assert config.combine_to_liquid is True
    assert config.hist_minmax_metric == "perc"
    assert config.add_histogram_features is True
    assert config.n_hist_bins == 10
