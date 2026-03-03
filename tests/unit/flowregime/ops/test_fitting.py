"""Unit tests for flow feature fitting ops."""

import numpy as np

from dagster import build_op_context
from flowanalyzer.flowregime.ops.fitting import fit_flowfeature_model_op


class TestFitFlowfeatureModelOp:
    """Tests for fit_flowfeature_model_op."""

    def test_skips_when_direct_signals_is_none(self, mlflow_resource, output_storage):
        """Test that fitting is skipped when direct_signals is None."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
            }
        )

        # Should not raise - just logs and returns
        fit_flowfeature_model_op(context, direct_signals=None)

    def test_skips_when_direct_signals_empty(self, mlflow_resource, output_storage):
        """Test that fitting is skipped when direct_signals arrays are empty."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
            }
        )

        # Should not raise - just logs and returns
        fit_flowfeature_model_op(context, direct_signals=(np.array([]), np.array([])))
