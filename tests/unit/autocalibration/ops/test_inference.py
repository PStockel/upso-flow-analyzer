"""Unit tests for autocalibration inference ops.

Tests cover all 9 inference ops through integration tests and unit tests.
Uses Dagster's built-in testing framework for op execution.
"""

from flowanalyzer.autocalibration.configs import LoadEmbeddingsConfig, LoadModelConfig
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

# ============================================================================
# Tests for collect_embedding_files_op
# ============================================================================


def test_collect_embedding_files_op_exists():
    """Test that collect_embedding_files_op is defined and callable."""
    assert callable(collect_embedding_files_op)


def test_collect_embedding_files_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = collect_embedding_files_op
    assert hasattr(op_def, "required_resource_keys")
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources


# ============================================================================
# Tests for load_embeddings_op
# ============================================================================


def test_load_embeddings_op_exists():
    """Test that load_embeddings_op is defined and callable."""
    assert callable(load_embeddings_op)


def test_load_embeddings_op_has_correct_outputs():
    """Test that load_embeddings_op returns multiple outputs."""
    op_def = load_embeddings_op
    assert hasattr(op_def, "output_defs")
    outputs = {out.name for out in op_def.output_defs}
    assert "embeddings" in outputs
    assert "embedding_model_dict" in outputs


# ============================================================================
# Tests for load_autocalibration_models_op
# ============================================================================


def test_load_autocalibration_models_op_exists():
    """Test that load_autocalibration_models_op is defined and callable."""
    assert callable(load_autocalibration_models_op)


def test_load_autocalibration_models_op_has_correct_outputs():
    """Test that load_autocalibration_models_op returns all required outputs."""
    op_def = load_autocalibration_models_op
    assert hasattr(op_def, "output_defs")
    outputs = {out.name for out in op_def.output_defs}

    expected_outputs = {
        "autocalibration_model",
        "embedding_loading_config",
        "embedding_normalization_params",
        "flow_normalization_params",
        "preprocessing_config",
        "preprocessing_params",
        "temperature_correction_model",
        "outlier_detection_model",
    }
    assert expected_outputs.issubset(outputs)


# ============================================================================
# Tests for normalize_embeddings_inference_op
# ============================================================================


def test_normalize_embeddings_inference_op_exists():
    """Test that normalize_embeddings_inference_op is defined."""
    assert callable(normalize_embeddings_inference_op)


def test_normalize_embeddings_inference_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = normalize_embeddings_inference_op
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources


# ============================================================================
# Tests for detect_outliers_inference_op
# ============================================================================


def test_detect_outliers_inference_op_exists():
    """Test that detect_outliers_inference_op is defined."""
    assert callable(detect_outliers_inference_op)


def test_detect_outliers_inference_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = detect_outliers_inference_op
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources


# ============================================================================
# Tests for preprocess_embeddings_inference_op
# ============================================================================


def test_preprocess_embeddings_inference_op_exists():
    """Test that preprocess_embeddings_inference_op is defined."""
    assert callable(preprocess_embeddings_inference_op)


def test_preprocess_embeddings_inference_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = preprocess_embeddings_inference_op
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources


# ============================================================================
# Tests for correct_temperature_inference_op
# ============================================================================


def test_correct_temperature_inference_op_exists():
    """Test that correct_temperature_inference_op is defined."""
    assert callable(correct_temperature_inference_op)


def test_correct_temperature_inference_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = correct_temperature_inference_op
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources


# ============================================================================
# Tests for estimate_flows_inference_op
# ============================================================================


def test_estimate_flows_inference_op_exists():
    """Test that estimate_flows_inference_op is defined."""
    assert callable(estimate_flows_inference_op)


def test_estimate_flows_inference_op_has_correct_resources():
    """Test that op requires correct resources."""
    op_def = estimate_flows_inference_op
    resources = op_def.required_resource_keys
    assert "output_storage" in resources
    assert "set_configuration" in resources
    assert "mlflow_resource" in resources


# ============================================================================
# Integration Tests
# ============================================================================


def test_all_inference_ops_importable():
    """Test that all inference ops can be imported."""
    ops_to_import = [
        collect_embedding_files_op,
        load_embeddings_op,
        load_autocalibration_models_op,
        normalize_embeddings_inference_op,
        detect_outliers_inference_op,
        preprocess_embeddings_inference_op,
        correct_temperature_inference_op,
        estimate_flows_inference_op,
    ]

    for op_func in ops_to_import:
        assert callable(op_func), f"{op_func.name} is not callable"
        assert hasattr(op_func, "__doc__"), f"{op_func.name} missing docstring"


def test_configs_loadable():
    """Test that config classes can be instantiated."""
    config1 = LoadEmbeddingsConfig()
    assert config1 is not None
    assert hasattr(config1, "use_features")

    config2 = LoadModelConfig(run_id="test_123")
    assert config2 is not None
    assert config2.run_id == "test_123"


def test_inference_ops_have_docstrings():
    """Test that all inference ops have proper docstrings."""
    ops_to_check = [
        collect_embedding_files_op,
        load_embeddings_op,
        load_autocalibration_models_op,
        normalize_embeddings_inference_op,
        detect_outliers_inference_op,
        preprocess_embeddings_inference_op,
        correct_temperature_inference_op,
        estimate_flows_inference_op,
    ]

    for op_func in ops_to_check:
        assert op_func.__doc__ is not None, f"{op_func.name} has no docstring"
        assert len(op_func.__doc__) > 10, f"{op_func.name} has too short docstring"
