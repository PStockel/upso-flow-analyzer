"""Unit tests for ONNX utility functions."""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference


class TestLoadOnnxSession:
    """Tests for load_onnx_session function."""

    @staticmethod
    def test_load_session_success():
        """Test successful ONNX session loading."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = True
        mock_file = BytesIO(b"fake_onnx_model_data")
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_file
        mock_storage.get.return_value = mock_cm

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = "input_tensor"
        mock_session.get_inputs.return_value = [mock_input]

        with patch("flowanalyzer.model.onnxutils.onnxruntime.InferenceSession") as mock_ort:
            mock_ort.return_value = mock_session

            # Act
            session, input_names = load_onnx_session(mock_storage, "model.onnx")

            # Assert
            assert session == mock_session
            assert input_names == ["input_tensor"]
            mock_storage.exists.assert_called_once()
            mock_storage.get.assert_called_once()
            mock_ort.assert_called_once_with(b"fake_onnx_model_data")

    @staticmethod
    def test_load_session_with_path_object():
        """Test loading with Path object instead of string."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = True
        mock_file = BytesIO(b"fake_model")
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_file
        mock_storage.get.return_value = mock_cm

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = "test_input"
        mock_session.get_inputs.return_value = [mock_input]

        with patch("flowanalyzer.model.onnxutils.onnxruntime.InferenceSession") as mock_ort:
            mock_ort.return_value = mock_session

            # Act
            _, input_names = load_onnx_session(mock_storage, Path("model.onnx"))

            # Assert
            assert input_names == ["test_input"]

    @staticmethod
    def test_load_session_invalid_extension():
        """Test error when file does not have .onnx extension."""
        # Arrange
        mock_storage = Mock()

        # Act & Assert
        with pytest.raises(ValueError, match="Provided file is not an ONNX model"):
            load_onnx_session(mock_storage, "model.txt")

        with pytest.raises(ValueError, match="Provided file is not an ONNX model"):
            load_onnx_session(mock_storage, "model")

    @staticmethod
    def test_load_session_file_not_found():
        """Test error when ONNX file does not exist."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = False

        # Act & Assert
        with pytest.raises(FileNotFoundError, match="ONNX model file not found"):
            load_onnx_session(mock_storage, "missing_model.onnx")

        mock_storage.exists.assert_called_once()

    @staticmethod
    def test_load_session_case_insensitive_extension():
        """Test that .ONNX extension works (case insensitive)."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = True
        mock_file = BytesIO(b"fake_model")
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_file
        mock_storage.get.return_value = mock_cm

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = "input"
        mock_session.get_inputs.return_value = [mock_input]

        with patch("flowanalyzer.model.onnxutils.onnxruntime.InferenceSession") as mock_ort:
            mock_ort.return_value = mock_session

            # Act
            session, input_names = load_onnx_session(mock_storage, "MODEL.ONNX")

            # Assert
            assert session == mock_session
            assert input_names == ["input"]


class TestRunOnnxInference:
    """Tests for run_onnx_inference function."""

    @staticmethod
    def test_inference_with_numpy_array():
        """Test inference with numpy array input."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([[1.0, 2.0, 3.0]])]
        inputs = {"test_input": np.array([[0.5, 0.6, 0.7]], dtype=np.float32)}

        # Act
        outputs = run_onnx_inference(mock_session, inputs)

        # Assert
        assert isinstance(outputs, list)
        assert len(outputs) == 1
        np.testing.assert_array_equal(outputs[0], np.array([[1.0, 2.0, 3.0]]))
        mock_session.run.assert_called_once()
        call_args = mock_session.run.call_args
        assert call_args[0][0] is None  # First arg should be None
        assert "test_input" in call_args[0][1]  # Second arg should contain input_name

    @staticmethod
    def test_inference_with_torch_tensor():
        """Test inference with PyTorch tensor input (auto-conversion)."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([[2.5]])]
        inputs = {"tensor_input": torch.tensor([[1.5]], dtype=torch.float32)}

        # Act
        outputs = run_onnx_inference(mock_session, inputs)

        # Assert
        assert isinstance(outputs, list)
        np.testing.assert_array_equal(outputs[0], np.array([[2.5]]))
        mock_session.run.assert_called_once()

    @staticmethod
    def test_inference_converts_to_float32():
        """Test that non-float32 arrays are converted."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([1.0])]
        inputs = {"input": np.array([1.0, 2.0, 3.0], dtype=np.float64)}  # float64

        # Act
        _ = run_onnx_inference(mock_session, inputs)

        # Assert
        mock_session.run.assert_called_once()
        call_args = mock_session.run.call_args[0][1]
        assert call_args["input"].dtype == np.float32

    @staticmethod
    def test_inference_preserves_float32():
        """Test that float32 arrays are not unnecessarily copied."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([1.0])]
        inputs = {"input": np.array([1.0, 2.0], dtype=np.float32)}

        # Act
        _ = run_onnx_inference(mock_session, inputs)

        # Assert
        mock_session.run.assert_called_once()
        call_args = mock_session.run.call_args[0][1]
        assert call_args["input"].dtype == np.float32

    @staticmethod
    def test_inference_returns_all_outputs():
        """Test that all outputs are returned from multi-output models."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [
            np.array([1.0]),
            np.array([2.0]),
            np.array([3.0]),
        ]
        inputs = {"input": np.array([0.5], dtype=np.float32)}

        # Act
        outputs = run_onnx_inference(mock_session, inputs)

        # Assert
        assert isinstance(outputs, list)
        assert len(outputs) == 3
        np.testing.assert_array_equal(outputs[0], np.array([1.0]))
        np.testing.assert_array_equal(outputs[1], np.array([2.0]))
        np.testing.assert_array_equal(outputs[2], np.array([3.0]))

    @staticmethod
    def test_inference_with_cuda_tensor():
        """Test inference with CUDA tensor (if available, otherwise skip)."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([1.0])]
        inputs = {"input": torch.tensor([1.0], device="cuda")}

        # Act
        outputs = run_onnx_inference(mock_session, inputs)

        # Assert
        assert isinstance(outputs, list)
        mock_session.run.assert_called_once()

    @staticmethod
    def test_inference_with_gradient_tensor():
        """Test inference with tensor that has gradients attached."""
        # Arrange
        mock_session = Mock()
        mock_session.run.return_value = [np.array([5.0])]
        inputs = {"input": torch.tensor([1.0], requires_grad=True)}

        # Act
        outputs = run_onnx_inference(mock_session, inputs)

        # Assert
        assert isinstance(outputs, list)
        np.testing.assert_array_equal(outputs[0], np.array([5.0]))


class TestIntegration:
    """Integration tests combining both functions."""

    @staticmethod
    def test_load_and_run_inference_workflow():
        """Test complete workflow: load session then run inference."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = True
        mock_file = BytesIO(b"model_data")
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_file
        mock_storage.get.return_value = mock_cm

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = "data"
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.run.return_value = [np.array([[0.1, 0.9]])]

        with patch("flowanalyzer.model.onnxutils.onnxruntime.InferenceSession") as mock_ort:
            mock_ort.return_value = mock_session

            # Act
            session, input_names = load_onnx_session(mock_storage, "classifier.onnx")
            inputs = {input_names[0]: np.array([[1.0, 2.0]])}
            outputs = run_onnx_inference(session, inputs)

            # Assert
            assert input_names == ["data"]
            np.testing.assert_array_equal(outputs[0], np.array([[0.1, 0.9]]))

    @staticmethod
    def test_reuse_session_multiple_inferences():
        """Test that session can be reused for multiple inferences."""
        # Arrange
        mock_storage = Mock()
        mock_storage.exists.return_value = True
        mock_file = BytesIO(b"model")
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_file
        mock_storage.get.return_value = mock_cm

        mock_session = Mock()
        mock_input = Mock()
        mock_input.name = "x"
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.run.side_effect = [
            [np.array([1.0])],
            [np.array([2.0])],
            [np.array([3.0])],
        ]

        with patch("flowanalyzer.model.onnxutils.onnxruntime.InferenceSession") as mock_ort:
            mock_ort.return_value = mock_session

            # Act
            session, input_names = load_onnx_session(mock_storage, "model.onnx")
            outputs1 = run_onnx_inference(session, {input_names[0]: np.array([0.1])})
            outputs2 = run_onnx_inference(session, {input_names[0]: np.array([0.2])})
            outputs3 = run_onnx_inference(session, {input_names[0]: np.array([0.3])})

            # Assert
            assert mock_ort.call_count == 1  # Session loaded only once
            assert mock_session.run.call_count == 3  # Inference called 3 times
            np.testing.assert_array_equal(outputs1[0], np.array([1.0]))
            np.testing.assert_array_equal(outputs2[0], np.array([2.0]))
            np.testing.assert_array_equal(outputs3[0], np.array([3.0]))
