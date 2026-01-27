"""Utility functions for handling ONNX models."""

from pathlib import Path

import numpy as np
import onnxruntime
import torch

from flowanalyzer.datastorage.datastoragebase import DataStorage


def load_onnx_session(
    storage: DataStorage, path: str | Path
) -> tuple[onnxruntime.InferenceSession, list[str]]:
    """Load ONNX model from storage and create inference session.

    Validates the path and loads the model into an ONNX Runtime session.
    The session can be reused for multiple inferences without reloading.

    Args:
        storage: DataStorage interface for model access.
        path: Path to the ONNX model file.

    Returns:
        Tuple of (InferenceSession, input_names) where:
            - InferenceSession: Ready-to-use ONNX Runtime session
            - input_names: List of all model input tensor names

    Raises:
        ValueError: If the provided file is not an ONNX model (.onnx extension).
        FileNotFoundError: If the ONNX model file does not exist in storage.

    Example:
        >>> session, input_names = load_onnx_session(storage, "model.onnx")
        >>> for data in dataset:
        ...     inputs = {input_names[0]: data}
        ...     result = run_onnx_inference(session, inputs)
    """
    path = Path(path) if isinstance(path, str) else path

    if path.suffix.lower() != ".onnx":
        raise ValueError(f"Provided file is not an ONNX model: {path}")
    if not storage.exists(path):
        raise FileNotFoundError(f"ONNX model file not found at: {path}")

    with storage.get(path) as model_file:
        session = onnxruntime.InferenceSession(model_file.read())

    input_names = [inp.name for inp in session.get_inputs()]
    return session, input_names


def run_onnx_inference(
    session: onnxruntime.InferenceSession,
    inputs: dict[str, np.ndarray | torch.Tensor],
    output_names: list[str] | None = None,
) -> list[np.ndarray]:
    """Run inference on input data using an ONNX Runtime session.

    Handles automatic conversion from PyTorch tensors to NumPy arrays
    and ensures data is in float32 format required by most ONNX models.

    Args:
        session: ONNX Runtime InferenceSession (from load_onnx_session).
        inputs: Dictionary mapping input names to input data (numpy arrays or torch tensors).
        output_names: Optional list of output names to retrieve. If None, returns all outputs.

    Returns:
        List of model outputs as numpy arrays. For single-output models, access with [0].

    Example:
        >>> session, input_names = load_onnx_session(storage, "model.onnx")
        >>> inputs = {input_names[0]: input_tensor}
        >>> outputs = run_onnx_inference(session, inputs)
        >>> result = outputs[0]  # First (or only) output
        >>> # Or specify specific outputs for multi-output models
        >>> outputs = run_onnx_inference(session, inputs, output_names=["output1", "output3"])
    """
    ort_inputs = {}
    for name, data in inputs.items():
        if isinstance(data, torch.Tensor):
            data_np = data.detach().cpu().numpy()
        else:
            data_np = data

        if data_np.dtype != np.float32:
            data_np = data_np.astype(np.float32)

        ort_inputs[name] = data_np

    return session.run(output_names, ort_inputs)
