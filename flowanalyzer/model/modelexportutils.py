"""Utility functions for ONNX export of PyTorch models."""

import io
from logging import Logger
from pathlib import Path
from typing import BinaryIO

import onnx
import onnxruntime
import torch
from torch.export import Dim

from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.filenames import Dirnames


def export_pytorch_to_onnx(
    model: torch.nn.Module, test_input: torch.Tensor, onnx_path: io.BytesIO | Path
) -> None:
    """Standard export with dynamic batch size.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        test_input (torch.Tensor): A sample input tensor for tracing the model.
        onnx_path (Path | io.BytesIO): Path or BytesIO stream to save the ONNX model.
    """
    batch_size = Dim("batch_size", min=1)
    with torch.no_grad():
        torch.onnx.export(
            model,
            test_input,
            onnx_path,
            export_params=True,
            opset_version=21,
            input_names=["input_tensor"],
            output_names=["output_tensor"],
            dynamic_shapes={"input_tensor": {0: batch_size}},
            training=torch.onnx.TrainingMode.EVAL,
            verify=True,
            optimize=True,
        )


def validate_onnx_model(
    onnx_file: str | Path | BinaryIO, test_input: torch.Tensor, logger: Logger | None = None
) -> None:
    """Validate ONNX model and compare with original if possible.
    Args:
        onnx_file (str | Path | BinaryIO): The ONNX model file.
        test_input (torch.Tensor): A sample input tensor for comparison.
        logger (Logger | None): Optional logger for logging messages.
    Raises:
        RuntimeError: If ONNX model loading or validation fails.
    """
    # Load and check ONNX model

    try:
        onnx_model = onnx.load(onnx_file)
    except Exception as e:
        raise RuntimeError(f"Failed to load ONNX model: {e}") from e

    try:
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        raise RuntimeError(f"ONNX model validation failed: {e}") from e

    success_msg = "✅ ONNX model structure validation successful"
    logger.info(success_msg) if logger else print(success_msg)

    # Test with ONNX Runtime
    ort_session = onnxruntime.InferenceSession(onnx_model.SerializeToString())

    ort_inputs = {ort_session.get_inputs()[0].name: test_input.detach().cpu().numpy()}
    ort_outputs = ort_session.run(None, ort_inputs)
    validation_msg = (
        f"✅ ONNX model runtime validation successful. Output shape: {ort_outputs[0].shape}"
    )
    logger.info(validation_msg) if logger else print(validation_msg)


def get_onnx_model_path(fp_model: BaseAutoEncoder) -> Path:
    """Generates an export directory path based on the model and configuration name.

    Args:
        fp_model (BaseAutoEncoder): The fingerprint model instance.

    Returns:
        Path: The generated export directory path.
    """

    export_dir = Path(
        *[
            Dirnames.onnx_export,
            f"{fp_model.registered_name}_Version{fp_model.version}_Run{fp_model.run_id[:7]}",
        ]
    )

    return export_dir
