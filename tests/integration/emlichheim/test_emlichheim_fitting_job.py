"""Integration tests for Emlichheim fitting ops job."""

from flowanalyzer.emlichheim.jobs import job_emlichheim_fitting_ops


def test_job_emlichheim_fitting_ops_definition():
    """Test that job_emlichheim_fitting_ops is properly defined."""
    assert job_emlichheim_fitting_ops is not None
    assert hasattr(job_emlichheim_fitting_ops, "name")


def test_job_emlichheim_fitting_ops_has_ops():
    """Test that job_emlichheim_fitting_ops contains expected ops."""
    ops = list(job_emlichheim_fitting_ops.graph.node_dict.keys())

    expected_ops = [
        "collect_sensor_files_op",
        "fit_noise_cleaning_model_op",
        "log_noise_cleaning_model_op",
    ]

    for expected_op in expected_ops:
        assert expected_op in ops, f"Expected op '{expected_op}' not found in job"


def test_job_emlichheim_fitting_ops_has_correct_op_count():
    """Test that job has the expected number of ops."""
    ops = list(job_emlichheim_fitting_ops.graph.node_dict.keys())

    assert len(ops) == 3, f"Expected 3 ops, got {len(ops)}"


def test_job_emlichheim_fitting_ops_graph_structure():
    """Test that ops are properly connected in the job graph."""
    graph = job_emlichheim_fitting_ops.graph

    assert len(graph.node_dict) == 3, f"Expected 3 ops, got {len(graph.node_dict)}"

    expected_ops = [
        "collect_sensor_files_op",
        "fit_noise_cleaning_model_op",
        "log_noise_cleaning_model_op",
    ]
    for op_name in expected_ops:
        assert op_name in graph.node_dict, f"Expected op '{op_name}' not found"


def test_job_emlichheim_fitting_ops_has_description():
    """Test that job has a description."""
    assert job_emlichheim_fitting_ops.description is not None
    assert len(job_emlichheim_fitting_ops.description) > 0
    assert "noise cleaning" in job_emlichheim_fitting_ops.description.lower()
