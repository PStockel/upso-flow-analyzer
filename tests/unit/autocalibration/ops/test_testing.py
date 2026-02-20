"""Unit tests for autocalibration testing ops."""

from flowanalyzer.autocalibration.ops.testing import (
    aggregate_flowdata_with_reference_op,
    evaluate_autocalibration_op,
)


def test_aggregate_flowdata_with_reference_op_exists() -> None:
    """Test that aggregate_flowdata_with_reference_op is defined."""
    assert callable(aggregate_flowdata_with_reference_op)


def test_aggregate_flowdata_with_reference_op_has_correct_resources() -> None:
    """Test that aggregate_flowdata_with_reference_op requires correct resources."""
    assert "output_storage" in aggregate_flowdata_with_reference_op.required_resource_keys


def test_aggregate_flowdata_with_reference_op_has_correct_outputs() -> None:
    """Test that aggregate_flowdata_with_reference_op returns correct outputs."""
    outputs = {out.name for out in aggregate_flowdata_with_reference_op.output_defs}
    assert "evaluation_flows" in outputs
    assert "evaluation_references" in outputs


def test_evaluate_autocalibration_op_exists() -> None:
    """Test that evaluate_autocalibration_op is defined."""
    assert callable(evaluate_autocalibration_op)


def test_evaluate_autocalibration_op_has_correct_resources() -> None:
    """Test that evaluate_autocalibration_op requires correct resources."""
    assert "output_storage" in evaluate_autocalibration_op.required_resource_keys
    assert "mlflow_resource" in evaluate_autocalibration_op.required_resource_keys
