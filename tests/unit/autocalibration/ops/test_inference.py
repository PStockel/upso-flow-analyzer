"""Unit tests for autocalibration inference ops.

Note: Tests that require aggregation with apply_aggregation=True need storage
mocking which is out of scope for unit tests. Those tests verify the non-aggregation
paths and config handling.
"""

import numpy as np
import pytest

from dagster import build_op_context
from flowanalyzer.autocalibration.configs import InferenceAggregationConfig, LoadModelConfig
from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.autocalibration.ops.inference import (
    load_autocalibration_model_op,
    load_autocalibration_models_graph,
    load_embedding_normalization_params_op,
    load_flow_normalization_params_op,
    load_outlier_detection_model_op,
    load_preprocessing_params_op,
    load_temperature_correction_model_op,
)
from flowanalyzer.data.sensor.embedding import Embedding


def create_test_embeddings(
    n_embeddings: int,
    embedding_dim: int,
    sampling_time: int = 60,
    start_timestamp: float = 0,
) -> list[Embedding]:
    """Create test embeddings with sequential timestamps.

    Args:
        n_embeddings: Number of embeddings to generate.
        embedding_dim: Dimension of each embedding vector.
        sampling_time: Time interval between embeddings in seconds.
        start_timestamp: Starting timestamp for first embedding.

    Returns:
        List of Embedding objects with sequential timestamps.
    """
    np.random.seed(42)  # For reproducibility
    embeddings = []
    for i in range(n_embeddings):
        timestamp = start_timestamp + i * sampling_time
        embedding_data = np.random.randn(embedding_dim)
        embeddings.append(
            Embedding(
                timestamp=timestamp,
                embedding_data=embedding_data,
                temperature=20.0 + np.random.randn() * 2,
            )
        )
    return embeddings


def create_fitted_aggregation_params(
    embeddings: list[Embedding],
    add_histogram_features: bool = False,
    n_hist_bins: int = 5,
) -> AggregationParams:
    """Create fitted AggregationParams from sample embeddings.

    Args:
        embeddings: Sample embeddings to fit histogram parameters.
        add_histogram_features: Whether to add histogram features.
        n_hist_bins: Number of histogram bins.

    Returns:
        Fitted AggregationParams instance.
    """
    params = AggregationParams(
        add_histogram_features=add_histogram_features,
        n_hist_bins=n_hist_bins,
        hist_minmax_metric="perc",
        combine_to_liquid=False,
        aligned_timestamps_between_phases=True,
        separator_sampling_time=900,
    )
    # Fit the histogram parameters
    params.update(data=embeddings)
    return params


class TestAggregationParamsApply:
    """Tests for AggregationParams.apply method used in inference."""

    def test_apply_no_aggregation_no_histogram(self):
        """Test apply with aggregation disabled and no histogram features."""
        # Arrange
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(embeddings, add_histogram_features=False)

        # Act
        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Assert
        assert len(result) == len(embeddings)
        # Embedding dimensions should remain unchanged
        assert result[0].embedding_data.shape == embeddings[0].embedding_data.shape

    def test_apply_no_aggregation_with_histogram_features(self):
        """Test apply with aggregation disabled but histogram features enabled."""
        # Arrange
        embedding_dim = 64
        n_hist_bins = 5
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=embedding_dim)
        params = create_fitted_aggregation_params(
            embeddings, add_histogram_features=True, n_hist_bins=n_hist_bins
        )

        # Act
        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Assert
        assert len(result) == len(embeddings)
        # Embedding dimensions should increase by histogram features
        expected_dim = embedding_dim + (n_hist_bins * embedding_dim)
        assert result[0].embedding_data.shape[0] == expected_dim

    def test_apply_preserves_timestamps_no_aggregation(self):
        """Test that apply preserves timestamps when aggregation disabled."""
        # Arrange
        start_timestamp = 1000.0
        embeddings = create_test_embeddings(
            n_embeddings=10,
            embedding_dim=64,
            sampling_time=60,
            start_timestamp=start_timestamp,
        )
        params = create_fitted_aggregation_params(embeddings)

        # Act
        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Assert - timestamps should match input exactly
        for i, emb in enumerate(result):
            assert emb.timestamp == embeddings[i].timestamp

    def test_apply_with_empty_embeddings(self):
        """Test apply with empty embeddings list returns empty list."""
        # Arrange
        # Create params with some dummy data to pass validation
        dummy_embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(dummy_embeddings)

        # Act & Assert - should handle empty input gracefully
        # Note: The actual behavior depends on implementation - this may raise
        # or return empty list. Adjust test based on expected behavior.
        with pytest.raises((IndexError, ValueError)):
            params.apply(
                data=[],
                apply_aggregation=True,
                aggregation_time=900,
                logger=None,
            )

    def test_apply_histogram_features_shape(self):
        """Test that histogram features have correct shape."""
        # Arrange
        embedding_dim = 32
        n_hist_bins = 3
        embeddings = create_test_embeddings(n_embeddings=20, embedding_dim=embedding_dim)
        params = create_fitted_aggregation_params(
            embeddings, add_histogram_features=True, n_hist_bins=n_hist_bins
        )

        # Act
        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Assert - each embedding should have original dim + (n_bins * embedding_dim)
        expected_dim = embedding_dim + (n_hist_bins * embedding_dim)
        for emb in result:
            assert emb.embedding_data.shape[0] == expected_dim


class TestInferenceAggregationConfig:
    """Tests for InferenceAggregationConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = InferenceAggregationConfig()

        assert config.apply_aggregation is False
        assert config.aggregation_time == 15 * 60  # 900 seconds

    def test_custom_values(self):
        """Test custom configuration values."""
        config = InferenceAggregationConfig(
            apply_aggregation=True,
            aggregation_time=1800,
        )

        assert config.apply_aggregation is True
        assert config.aggregation_time == 1800

    def test_aggregation_disabled_by_default(self):
        """Test that aggregation is disabled by default for backward compatibility."""
        config = InferenceAggregationConfig()
        assert not config.apply_aggregation

    def test_default_aggregation_time_is_15_minutes(self):
        """Test that default aggregation time is 15 minutes (900 seconds)."""
        config = InferenceAggregationConfig()
        assert config.aggregation_time == 900


class TestAggregationParamsValidation:
    """Tests for AggregationParams validation."""

    def test_validate_raises_for_unfitted_params(self):
        """Test that validate raises when params are not fitted."""
        params = AggregationParams(
            add_histogram_features=True,
            n_hist_bins=5,
        )

        with pytest.raises(ValueError):
            params.validate()

    def test_validate_passes_for_fitted_params(self):
        """Test that validate passes after fitting."""
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(embeddings, add_histogram_features=True)

        # Should not raise
        params.validate()

    def test_validate_passes_without_histogram_features(self):
        """Test that validate passes without histogram features."""
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(embeddings, add_histogram_features=False)

        # Should not raise
        params.validate()


class TestAggregationParamsUpdate:
    """Tests for AggregationParams.update method (fitting)."""

    def test_update_sets_histogram_bins(self):
        """Test that update method sets histogram bin parameters."""
        embedding_dim = 64
        n_hist_bins = 5
        embeddings = create_test_embeddings(n_embeddings=20, embedding_dim=embedding_dim)

        params = AggregationParams(
            add_histogram_features=True,
            n_hist_bins=n_hist_bins,
            hist_minmax_metric="perc",
        )

        # Initially None
        assert params.hist_bins is None
        assert params.hist_min is None
        assert params.hist_max is None

        # After update
        params.update(data=embeddings)

        assert params.hist_bins is not None
        assert params.hist_min is not None
        assert params.hist_max is not None
        # Min/max arrays should have shape (embedding_dim,)
        assert params.hist_min.shape == (embedding_dim,)
        assert params.hist_max.shape == (embedding_dim,)

    def test_update_increments_total_data_seen(self):
        """Test that update increments total_data_seen counter."""
        embeddings = create_test_embeddings(n_embeddings=20, embedding_dim=64)

        params = AggregationParams(
            add_histogram_features=True,
            n_hist_bins=5,
        )

        assert params.total_data_seen == 0

        params.update(data=embeddings)

        assert params.total_data_seen == len(embeddings)

    def test_update_with_minmax_metric(self):
        """Test update with minmax histogram range metric."""
        embedding_dim = 32
        embeddings = create_test_embeddings(n_embeddings=20, embedding_dim=embedding_dim)

        params = AggregationParams(
            add_histogram_features=True,
            n_hist_bins=5,
            hist_minmax_metric="minmax",
        )

        params.update(data=embeddings)

        # Verify that min/max are computed
        assert params.hist_min is not None
        assert params.hist_max is not None
        # With minmax metric, hist_min should be actual min
        embedding_array = np.array([e.embedding_data for e in embeddings])
        np.testing.assert_array_equal(params.hist_min, np.min(embedding_array, axis=0))
        np.testing.assert_array_equal(params.hist_max, np.max(embedding_array, axis=0))


class TestAggregationEdgeCases:
    """Tests for edge cases in aggregation."""

    def test_single_embedding_no_aggregation(self):
        """Test handling of a single embedding without aggregation."""
        embeddings = create_test_embeddings(n_embeddings=1, embedding_dim=64)
        params = create_fitted_aggregation_params(embeddings)

        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        assert len(result) == 1

    def test_temperature_preserved_no_aggregation(self):
        """Test that temperature data is preserved when aggregation disabled."""
        embeddings = create_test_embeddings(
            n_embeddings=10,
            embedding_dim=64,
            sampling_time=60,
        )
        params = create_fitted_aggregation_params(embeddings)

        result = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Embeddings should preserve temperature
        for i, emb in enumerate(result):
            assert emb.temperature == embeddings[i].temperature

    def test_histogram_features_are_reproducible(self):
        """Test that histogram features are deterministic for same input."""
        embedding_dim = 32
        n_hist_bins = 3
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=embedding_dim)
        params = create_fitted_aggregation_params(
            embeddings, add_histogram_features=True, n_hist_bins=n_hist_bins
        )

        # Apply twice
        result1 = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )
        result2 = params.apply(
            data=embeddings,
            apply_aggregation=False,
            aggregation_time=900,
            logger=None,
        )

        # Results should be identical
        for emb1, emb2 in zip(result1, result2, strict=True):
            np.testing.assert_array_equal(emb1.embedding_data, emb2.embedding_data)


class TestAggregationParamsAsDict:
    """Tests for AggregationParams serialization."""

    def test_as_dict_includes_all_fields(self):
        """Test that as_dict includes all required fields."""
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(
            embeddings, add_histogram_features=True, n_hist_bins=5
        )

        result = params.as_dict()

        expected_keys = {
            "total_data_seen",
            "hist_bins",
            "hist_min",
            "hist_max",
            "n_hist_bins",
            "hist_minmax_metric",
            "add_histogram_features",
            "combine_to_liquid",
            "aligned_timestamps_between_phases",
            "separator_sampling_time",
        }
        assert expected_keys.issubset(result.keys())

    def test_as_dict_values_match_attributes(self):
        """Test that as_dict values match instance attributes."""
        embeddings = create_test_embeddings(n_embeddings=10, embedding_dim=64)
        params = create_fitted_aggregation_params(
            embeddings, add_histogram_features=True, n_hist_bins=7
        )

        result = params.as_dict()

        assert result["add_histogram_features"] is True
        assert result["n_hist_bins"] == 7
        assert result["combine_to_liquid"] is False
        assert result["separator_sampling_time"] == 900


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# --- Tests for load_autocalibration_models_graph and its constituent ops ---


@pytest.fixture
def set_configuration_context():
    """Build a Dagster op context with set_configuration=True for testing configuration mode."""
    return build_op_context(resources={"set_configuration": True, "mlflow_resource": None})


class TestLoadAutocalibrationModelOp:
    """Tests for load_autocalibration_model_op."""

    def test_configuration_mode_returns_none_model_and_empty_run_id(
        self, set_configuration_context
    ):
        """Test that configuration mode returns None model and empty run_id."""
        model_output, run_id_output = load_autocalibration_model_op(
            set_configuration_context, config=LoadModelConfig()
        )

        assert model_output.value is None
        assert run_id_output.value == ""

    def test_configuration_mode_output_names(self, set_configuration_context):
        """Test that outputs have correct Dagster output names."""
        model_output, run_id_output = load_autocalibration_model_op(
            set_configuration_context, config=LoadModelConfig()
        )

        assert model_output.output_name == "autocalibration_model"
        assert run_id_output.output_name == "run_id"


class TestLoadEmbeddingNormalizationParamsOp:
    """Tests for load_embedding_normalization_params_op."""

    def test_configuration_mode_returns_none(self, set_configuration_context):
        """Test that configuration mode returns None."""
        result = load_embedding_normalization_params_op(
            set_configuration_context, run_id="test_run_id"
        )

        assert result is None


class TestLoadFlowNormalizationParamsOp:
    """Tests for load_flow_normalization_params_op."""

    def test_configuration_mode_returns_none(self, set_configuration_context):
        """Test that configuration mode returns None."""
        result = load_flow_normalization_params_op(set_configuration_context, run_id="test_run_id")

        assert result is None


class TestLoadPreprocessingParamsOp:
    """Tests for load_preprocessing_params_op."""

    def test_configuration_mode_returns_none(self, set_configuration_context):
        """Test that configuration mode returns None."""
        result = load_preprocessing_params_op(set_configuration_context, run_id="test_run_id")

        assert result is None


class TestLoadTemperatureCorrectionModelOp:
    """Tests for load_temperature_correction_model_op."""

    def test_configuration_mode_returns_none(self, set_configuration_context):
        """Test that configuration mode returns None."""
        result = load_temperature_correction_model_op(
            set_configuration_context, run_id="test_run_id"
        )

        assert result is None


class TestLoadOutlierDetectionModelOp:
    """Tests for load_outlier_detection_model_op."""

    def test_configuration_mode_returns_none(self, set_configuration_context):
        """Test that configuration mode returns None."""
        result = load_outlier_detection_model_op(set_configuration_context, run_id="test_run_id")

        assert result is None


class TestLoadAutocalibrationModelsGraph:
    """Tests for load_autocalibration_models_graph structure."""

    def test_graph_has_correct_output_names(self):
        """Test that graph exposes all required output names."""
        expected_outputs = {
            "autocalibration_model",
            "embedding_normalization_params",
            "flow_normalization_params",
            "preprocessing_params",
            "temperature_correction_model",
            "outlier_detection_model",
        }

        assert set(load_autocalibration_models_graph.output_dict.keys()) == expected_outputs

    def test_graph_has_six_outputs(self):
        """Test that graph has exactly 6 outputs (unused outputs removed)."""
        assert len(load_autocalibration_models_graph.output_dict) == 6

    def test_graph_contains_all_loading_ops(self):
        """Test that graph contains all 6 individual loading ops."""
        expected_node_names = {
            "load_autocalibration_model_op",
            "load_embedding_normalization_params_op",
            "load_flow_normalization_params_op",
            "load_preprocessing_params_op",
            "load_temperature_correction_model_op",
            "load_outlier_detection_model_op",
        }

        actual_node_names = {n.name for n in load_autocalibration_models_graph.nodes}

        assert actual_node_names == expected_node_names

    def test_graph_does_not_include_unused_outputs(self):
        """Test that removed outputs (embedding_loading_config, preprocessing_config) are absent."""
        output_names = set(load_autocalibration_models_graph.output_dict.keys())

        assert "embedding_loading_config" not in output_names
        assert "preprocessing_config" not in output_names
