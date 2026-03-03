"""Unit tests for flow feature inference ops."""

import numpy as np

from dagster import build_op_context
from flowanalyzer.flowregime.configs import FlowFeatureConfig, ModelConfig
from flowanalyzer.flowregime.ops.inference import (
    load_flowfeature_model_op,
    predict_flowfeatures_op,
)


class TestLoadFlowfeatureModelOp:
    """Tests for load_flowfeature_model_op."""

    def test_skips_when_set_configuration_true(self, mlflow_resource):
        """Test that model loading is skipped when set_configuration is True."""
        context = build_op_context(
            resources={
                "mlflow_resource": mlflow_resource,
                "set_configuration": True,
            }
        )

        config = ModelConfig(
            registered_model_name="fr-flowfeature",
            run_id="",
            version=0,
            alias="",
        )

        result = load_flowfeature_model_op(context, config=config)

        assert result is None


class TestPredictFlowfeaturesOp:
    """Tests for predict_flowfeatures_op."""

    def test_skips_when_set_configuration_true(self, mlflow_resource, output_storage):
        """Test that prediction is skipped when set_configuration is True."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
                "set_configuration": True,
            }
        )

        config = FlowFeatureConfig(
            period_of_interest_min=1,
            period_of_interest_max=60,
            min_cycle_count=3,
            window=3600,
            feature_keys=["liquid_coverage", "flow_stability"],
            data_tag="test",
            log_feature_plots=False,
        )

        # Should not raise - just logs and returns
        predict_flowfeatures_op(
            context,
            datahandler_files=[],
            direct_signals=(np.array([1, 2, 3]), np.array([0.1, 0.2, 0.3])),
            model=None,
            config=config,
        )

    def test_skips_when_direct_signals_is_none(self, mlflow_resource, output_storage):
        """Test that prediction is skipped when direct_signals is None."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
                "set_configuration": False,
            }
        )

        config = FlowFeatureConfig(
            period_of_interest_min=1,
            period_of_interest_max=60,
            min_cycle_count=3,
            window=3600,
            feature_keys=["liquid_coverage", "flow_stability"],
            data_tag="test",
            log_feature_plots=False,
        )

        # Should not raise - just logs and returns
        predict_flowfeatures_op(
            context,
            datahandler_files=[],
            direct_signals=None,
            model=None,
            config=config,
        )

    def test_skips_when_model_is_none(self, mlflow_resource, output_storage):
        """Test that prediction is skipped when model is None."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
                "set_configuration": False,
            }
        )

        config = FlowFeatureConfig(
            period_of_interest_min=1,
            period_of_interest_max=60,
            min_cycle_count=3,
            window=3600,
            feature_keys=["liquid_coverage", "flow_stability"],
            data_tag="test",
            log_feature_plots=False,
        )

        # Should not raise - just logs and returns
        predict_flowfeatures_op(
            context,
            datahandler_files=[],
            direct_signals=(np.array([1, 2, 3]), np.array([0.1, 0.2, 0.3])),
            model=None,
            config=config,
        )

    def test_skips_when_direct_signals_empty(self, mlflow_resource, output_storage):
        """Test that prediction is skipped when direct_signals arrays are empty."""
        context = build_op_context(
            resources={
                "output_storage": output_storage,
                "mlflow_resource": mlflow_resource,
                "set_configuration": False,
            }
        )

        config = FlowFeatureConfig(
            period_of_interest_min=1,
            period_of_interest_max=60,
            min_cycle_count=3,
            window=3600,
            feature_keys=["liquid_coverage", "flow_stability"],
            data_tag="test",
            log_feature_plots=False,
        )

        # Should not raise - just logs and returns
        predict_flowfeatures_op(
            context,
            datahandler_files=[],
            direct_signals=(np.array([]), np.array([])),
            model=None,
            config=config,
        )
