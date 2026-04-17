"""Unit tests for Emlichheim fitting ops.

Tests cover noise cleaning model fitting and logging operations including
configuration mode behavior.

Uses conftest fixtures for common test objects following project patterns.
"""

from dagster import build_op_context
from flowanalyzer.emlichheim.ops.fitting import (
    fit_noise_cleaning_model_op,
    log_noise_cleaning_model_op,
)


class TestFitNoiseCleaningModelOp:
    """Tests for fit_noise_cleaning_model_op."""

    def test_fit_noise_cleaning_model_op_config_mode(self, mock_sensor_files):
        """Test that model fitting is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": None,
                "set_configuration": True,
            }
        )

        result = fit_noise_cleaning_model_op(context, mock_sensor_files)

        assert result is None


class TestLogNoiseCleaningModelOp:
    """Tests for log_noise_cleaning_model_op."""

    def test_log_noise_cleaning_model_op_config_mode(self, mock_noise_cleaning_model):
        """Test that logging is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "mlflow_resource": None,
                "set_configuration": True,
            }
        )

        # Should complete without error (early return)
        log_noise_cleaning_model_op(context, mock_noise_cleaning_model)
