"""Unit tests for dataset generation ops."""

from flowanalyzer.datasets.jobs import job_generate_dataset_ops
from flowanalyzer.datasets.ops.generation import (
    compute_normalization_parameters_op,
    load_test_references_op,
    preprocess_dataset_op,
)


def test_ops_are_properly_defined():
    """Test that all ops for dataset generation are properly imported and callable."""
    # This is a smoke test to ensure ops are importable and have proper signatures

    # Verify ops are properly defined
    assert compute_normalization_parameters_op is not None
    assert preprocess_dataset_op is not None
    assert load_test_references_op is not None

    # Verify resource requirements
    assert "dataset_pipeline_config" in compute_normalization_parameters_op.required_resource_keys
    assert "dataset_storage" in preprocess_dataset_op.required_resource_keys
    assert "reference_output_storage" in load_test_references_op.required_resource_keys


def test_job_structure():
    """Test that job_generate_dataset_ops has proper structure."""
    assert job_generate_dataset_ops is not None

    # Verify job has the expected ops
    op_names = {node_def.name for node_def in job_generate_dataset_ops.graph.node_defs}
    expected_ops = {
        "collect_sensor_files_op",
        "compute_normalization_parameters_op",
        "preprocess_dataset_op",
        "load_test_references_op",
    }

    assert expected_ops.issubset(op_names), f"Missing ops: {expected_ops - op_names}"
