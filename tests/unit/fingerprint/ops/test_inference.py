"""Unit tests for fingerprint inference ops."""

from unittest.mock import MagicMock, patch

import pytest

from dagster import build_op_context
from flowanalyzer.fingerprint.configs import ModelConfig
from flowanalyzer.fingerprint.ops.inference import load_fingerprint_model_op
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


@pytest.fixture
def mock_context():
    """Create a mock OpExecutionContext for testing."""
    context = build_op_context(
        resources={
            "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
            "set_configuration": False,
        }
    )
    return context


class TestLoadFingerprintModelInferenceOp:
    """Tests for load_fingerprint_model_op in inference module."""

    @patch("flowanalyzer.fingerprint.ops.inference.get_model_from_class")
    @patch("flowanalyzer.fingerprint.ops.inference.Jobnames")
    def test_load_model_inference_mode(self, mock_jobnames, mock_get_model):
        """Test loading a model for inference."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
                "set_configuration": False,
            }
        )

        # Create a properly typed mock model
        mock_model = MagicMock(spec=BaseAutoEncoder)
        mock_model.registered_name = "fp-test-model"
        mock_get_model.return_value = mock_model

        # Mock Jobnames to avoid job_def access
        mock_jobnames.fingerprint_inference_ops = "fingerprint_inference_ops"

        config = ModelConfig(
            registered_model_name="fp-test-model",
            alias="champion",
        )

        # Mock the job_def to avoid DagsterInvalidPropertyError
        with patch.object(
            type(context), "job_def", property(lambda self: MagicMock(name="other_job"))
        ):
            result = load_fingerprint_model_op(context, config)

        assert result == mock_model

    def test_set_configuration_mode(self):
        """Test that op returns None when in set_configuration mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": MagicMock(mlflow_run_id="test_run_id"),
                "set_configuration": True,
            }
        )

        config = ModelConfig(
            registered_model_name="fp-test-model",
        )

        result = load_fingerprint_model_op(context, config)

        assert result is None
