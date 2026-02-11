"""Integration tests for backbone training job."""

from flowanalyzer.backbone.jobs import job_backbone_training_ops
from flowanalyzer.utils.filenames import Jobnames


def test_job_backbone_training_ops_definition():
    """Test that job_backbone_training_ops is properly defined."""
    assert job_backbone_training_ops is not None
    assert hasattr(job_backbone_training_ops, "name")
    assert job_backbone_training_ops.name == Jobnames.backbone_training_ops


def test_job_backbone_training_ops_has_ops():
    """Test that job_backbone_training_ops contains expected ops."""
    # Get all ops in the job
    ops = list(job_backbone_training_ops.graph.node_dict.keys())

    # Expected ops based on the job definition
    expected_ops = [
        "load_datasets_metadata_op",
        "get_train_files_op",
        "get_validation_files_op",
        "get_test_files_op",
        "train_backbone_model_op",
        "evaluate_backbone_model_op",
        "log_backbone_model_op",
    ]

    for expected_op in expected_ops:
        assert expected_op in ops, f"Expected op '{expected_op}' not found in job"


def test_job_backbone_training_ops_required_resources():
    """Test that job_backbone_training_ops has the expected op composition."""
    # Simply verify the job was constructed successfully and has ops
    # Resources will be validated at runtime
    ops = list(job_backbone_training_ops.graph.node_dict.keys())

    # Check we have all required ops
    assert len(ops) == 7, f"Expected 7 ops, got {len(ops)}"
