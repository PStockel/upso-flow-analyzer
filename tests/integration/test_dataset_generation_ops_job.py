"""Integration tests for dataset generation op job."""

import pytest

from flowanalyzer.datasets.jobs import job_generate_dataset_ops


def test_job_generate_dataset_ops_structure():
    """Test that job_generate_dataset_ops is properly defined."""
    # Verify job exists and has expected properties
    assert job_generate_dataset_ops is not None
    assert job_generate_dataset_ops.name == "job_generate_dataset_ops"

    # Verify job has the expected ops
    op_names = {node_def.name for node_def in job_generate_dataset_ops.graph.node_defs}
    expected_ops = {
        "collect_sensor_files_op",
        "compute_normalization_parameters_op",
        "preprocess_dataset_op",
        "load_test_references_op",
    }

    assert expected_ops.issubset(op_names), f"Missing ops: {expected_ops - op_names}"


def test_job_generate_dataset_ops_required_resources():
    """Test that job declares expected resource requirements."""
    # Collect all required resources from ops
    required_resources = set()
    for node_def in job_generate_dataset_ops.graph.node_defs:
        if hasattr(node_def, "required_resource_keys"):
            required_resources.update(node_def.required_resource_keys)

    # Verify expected resources are required
    expected_resources = {
        "emat_input_storage",
        "dataset_storage",
        "dataset_pipeline_config",
        "reference_output_storage",
    }

    assert expected_resources.issubset(required_resources), (
        f"Missing resources: {expected_resources - required_resources}"
    )


@pytest.mark.skip(reason="Requires full resource setup and test data")
def test_job_generate_dataset_ops_execution():
    """
    Integration test for full job execution.

    This test is skipped by default as it requires:
    - Configured storage resources
    - Test EMAT sensor data files
    - Proper run configuration

    To enable this test:
    1. Set up test data storage with sample EMAT files
    2. Configure test resources
    3. Provide valid run configuration
    4. Remove the skip decorator
    """
    # This would be implemented once we have a test data fixture
    pass
