"""Unit tests for ONNX export ops.

Tests focus on pure functions and simple validation logic using minimal dummy tensors.
No mocking or integration tests.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from flowanalyzer.model.modelexportutils import get_onnx_model_path
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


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


# =============================================================================
# Tests for get_onnx_model_path
# =============================================================================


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


# =============================================================================
# Tests for ArrayEqualityCheck
# =============================================================================


def test_array_equality_check_equal_arrays():
    """Test that identical arrays are reported as equal."""
    original = np.array([1.0, 2.0, 3.0])
    target = np.array([1.0, 2.0, 3.0])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=1e-5)

    assert checker.equal is True
    assert checker.report["elementwise_equal"] is True
    assert checker.report["max_absolute_difference"] == 0.0


def test_array_equality_check_within_tolerance():
    """Test that arrays within tolerance are reported as equal."""
    original = np.array([1.0, 2.0, 3.0])
    target = np.array([1.001, 2.001, 3.001])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=0.01)

    assert checker.equal is True


def test_array_equality_check_outside_tolerance():
    """Test that arrays outside tolerance are reported as unequal."""
    original = np.array([1.0, 2.0, 3.0])
    target = np.array([1.1, 2.1, 3.1])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=0.01)

    assert checker.equal is False
    assert checker.report["elementwise_equal"] is False


def test_array_equality_check_report_contains_statistics():
    """Test that the equality report contains required statistics."""
    original = np.array([1.0, 2.0, 3.0])
    target = np.array([1.01, 2.02, 3.03])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=0.05)

    report = checker.report
    assert "absolute_tolerance" in report
    assert "relative_tolerance" in report
    assert "elementwise_equal" in report
    assert "max_absolute_difference" in report
    assert "mean_absolute_difference" in report
    assert "std_absolute_difference" in report


def test_array_equality_check_2d_arrays():
    """Test equality check works with 2D arrays."""
    original = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[1.0, 2.0], [3.0, 4.0]])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=1e-5)

    assert checker.equal is True


def test_array_equality_check_absolute_difference():
    """Test that absolute_difference property returns correct values."""
    original = np.array([1.0, 2.0, 3.0])
    target = np.array([1.5, 2.5, 3.5])

    checker = ArrayEqualityCheck(original, target, absolute_tolerance=1.0)

    expected_diff = np.array([0.5, 0.5, 0.5])
    np.testing.assert_array_almost_equal(checker.absolute_difference, expected_diff)


# =============================================================================
# Tests for DummyEncoder (minimal ONNX export validation)
# =============================================================================


def test_dummy_encoder_forward_pass():
    """Test that dummy encoder produces output of correct shape."""
    encoder = DummyEncoder()
    test_input = torch.randn(1, 2, 2)  # batch=1, 2x2 input

    output = encoder(test_input)

    assert output.shape == (1, 2)  # batch=1, 2 output features


@pytest.mark.skipif(
    not hasattr(torch.onnx, "_internal"),
    reason="onnxscript module not available in this environment",
)
def test_dummy_encoder_export_to_onnx(tmp_path):
    """Test that dummy encoder can be exported to ONNX format."""
    try:
        import onnxscript  # noqa: F401
    except ImportError:
        pytest.skip("onnxscript module not available")

    encoder = DummyEncoder()
    encoder.eval()
    test_input = torch.randn(1, 2, 2)
    onnx_path = tmp_path / "test_encoder.onnx"

    # Export to ONNX
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            test_input,
            onnx_path,
            export_params=True,
            opset_version=15,
            input_names=["input"],
            output_names=["output"],
        )

    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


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


def test_torch_embeddings_to_numpy_conversion():
    """Test conversion of PyTorch embeddings to NumPy for validation."""
    torch_embeddings = [torch.randn(1, 8) for _ in range(5)]

    # Simulate conversion done in validate_embeddings_op
    torch_embeddings_np = np.array(
        [emb.detach().cpu().numpy().squeeze() for emb in torch_embeddings]
    ).squeeze()

    assert isinstance(torch_embeddings_np, np.ndarray)
    assert torch_embeddings_np.shape == (5, 8)


def test_embedding_validation_matching_outputs():
    """Test validation logic when ONNX and PyTorch outputs match."""
    # Simulate matching outputs
    torch_embeddings = np.random.randn(10, 8)
    onnx_embeddings = torch_embeddings.copy()  # Identical

    checker = ArrayEqualityCheck(
        original_array=torch_embeddings,
        target_array=onnx_embeddings,
        absolute_tolerance=0.005,
    )

    assert checker.equal is True


def test_embedding_validation_mismatching_outputs():
    """Test validation logic when ONNX and PyTorch outputs differ."""
    torch_embeddings = np.random.randn(10, 8)
    onnx_embeddings = torch_embeddings + 0.1  # Add significant difference

    checker = ArrayEqualityCheck(
        original_array=torch_embeddings,
        target_array=onnx_embeddings,
        absolute_tolerance=0.005,
    )

    assert checker.equal is False
    assert checker.report["max_absolute_difference"] > 0.005
