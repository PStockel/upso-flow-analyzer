"""Tests for MLflow utility functions."""

from unittest.mock import MagicMock, patch

import pytest

from flowanalyzer.utils.mlflowutils import get_mlflow_run_id_from_context


@pytest.fixture
def mock_context_with_run_id():
    """Create a mock context with mlflow_run_id available."""
    context = MagicMock()
    context.resources.mlflow_resource.mlflow_run_id = "test-run-id-123"
    return context


@pytest.fixture
def mock_context_without_run_id():
    """Create a mock context where mlflow_run_id is None."""
    context = MagicMock()
    context.resources.mlflow_resource.mlflow_run_id = None
    return context


def test_get_mlflow_run_id_from_context_returns_resource_run_id(mock_context_with_run_id):
    """Test that run_id is returned from mlflow_resource when available."""
    result = get_mlflow_run_id_from_context(mock_context_with_run_id)

    assert result == "test-run-id-123"


def test_get_mlflow_run_id_from_context_falls_back_to_active_run(mock_context_without_run_id):
    """Test fallback to mlflow.active_run() when mlflow_run_id is None."""
    mock_active_run = MagicMock()
    mock_active_run.info.run_id = "fallback-run-id-456"

    with patch("flowanalyzer.utils.mlflowutils.mlflow.active_run", return_value=mock_active_run):
        result = get_mlflow_run_id_from_context(mock_context_without_run_id)

    assert result == "fallback-run-id-456"


def test_get_mlflow_run_id_from_context_prefers_resource_over_active_run(mock_context_with_run_id):
    """Test that mlflow_resource.mlflow_run_id takes precedence over active_run."""
    mock_active_run = MagicMock()
    mock_active_run.info.run_id = "should-not-be-used"

    with patch("flowanalyzer.utils.mlflowutils.mlflow.active_run", return_value=mock_active_run):
        result = get_mlflow_run_id_from_context(mock_context_with_run_id)

    assert result == "test-run-id-123"
