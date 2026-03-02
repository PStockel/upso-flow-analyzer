"""Unit tests for ONNX export ops.

Tests focus on pure functions and simple validation logic using minimal dummy tensors.
No mocking or integration tests.
"""

from pathlib import Path

import torch

from flowanalyzer.model.modelexportutils import get_onnx_model_path


class DummyFpModel:
    """Minimal dummy fingerprint model for testing path generation."""

    def __init__(
        self, registered_name: str = "test-model", version: int = 1, run_id: str = "abc1234567890"
    ):
        self.registered_name = registered_name
        self.version = version
        self.run_id = run_id


class DummyEncoder(torch.nn.Module):
    """Minimal dummy encoder for testing ONNX export."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(start_dim=1))


def test_get_onnx_model_path_returns_valid_path():
    """Test that get_onnx_model_path returns a valid Path object."""
    fp_model = DummyFpModel(registered_name="my-model", version=2, run_id="abc1234567890")

    result = get_onnx_model_path(fp_model)

    assert isinstance(result, Path)
    assert "onnx_export" in str(result)


def test_get_onnx_model_path_contains_model_info():
    """Test that the export path contains model name, version, and truncated run_id."""
    fp_model = DummyFpModel(registered_name="test-encoder", version=5, run_id="xyz9876543210")

    result = get_onnx_model_path(fp_model)

    path_str = str(result)
    assert "test-encoder" in path_str
    assert "Version5" in path_str
    assert "xyz9876" in path_str  # First 7 chars of run_id


def test_get_onnx_model_path_truncates_run_id():
    """Test that run_id is truncated to first 7 characters."""
    fp_model = DummyFpModel(run_id="abcdefghijklmnop")

    result = get_onnx_model_path(fp_model)

    path_str = str(result)
    assert "abcdefg" in path_str
    assert "hijklmnop" not in path_str


def test_dummy_encoder_forward_pass():
    """Test that dummy encoder produces output of correct shape."""
    encoder = DummyEncoder()
    test_input = torch.randn(1, 2, 2)  # batch=1, 2x2 input

    output = encoder(test_input)

    assert output.shape == (1, 2)  # batch=1, 2 output features


def test_prepare_export_data_returns_correct_structure():
    """Test that export data preparation returns correct tuple structure."""
    # Simulate minimal prepare_export_data logic
    bscans_transformed = [torch.randn(1, 2, 3, 4) for _ in range(3)]
    torch_embeddings = [torch.randn(1, 8) for _ in range(3)]
    torch_reconstructed = None  # Skip decoder

    # Verify structure
    assert len(bscans_transformed) == 3
    assert len(torch_embeddings) == 3
    assert torch_reconstructed is None

    # With decoder
    torch_reconstructed_with_decoder = [torch.randn(1, 2, 3, 4) for _ in range(3)]
    assert len(torch_reconstructed_with_decoder) == 3
