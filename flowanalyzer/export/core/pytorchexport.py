"""Class for exporting PyTorch models to ONNX format."""

import io
from collections.abc import Callable
from logging import Logger
from pathlib import Path
from typing import BinaryIO

import torch

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.modelexportutils import (
    export_pytorch_to_onnx,
    validate_onnx_model,
)


class PytorchToOnnxExporter:
    """
    PyTorch to ONNX model exporter using multiple strategies of export.
    """

    strategies: list[tuple[str, Callable]]
    _stored_model_device: torch.device | None
    _stored_tensor_device: torch.device | None

    def __init__(self):
        """Initializes the exporter."""
        self._stored_model_device = None
        self._stored_tensor_device = None

    def export_to_storage(
        self,
        model: torch.nn.Module,
        test_input: torch.Tensor,
        data_storage: DataStorage,
        export_path: str | Path = "exported_models/model.onnx",
        logger: Logger | None = None,
    ) -> Path:
        """
        Exports the given PyTorch model to ONNX format using BytesIO and DataStorage.
        Uses dynamo_export as primary method with fallback strategies.

        Args:
            model (torch.nn.Module): The PyTorch model to export.
            test_input (torch.Tensor): A sample input tensor for tracing the model.
            data_storage (DataStorage): DataStorage instance for saving the model.

        Returns:
            Path: The path where the model was saved within the datastorage.
        """
        export_path = export_path if isinstance(export_path, Path) else Path(export_path)
        model, test_input = self._move_to_cpu(model=model, test_input=test_input)

        if logger:
            logger.info(f"🚀 Starting ONNX export to {export_path}...")

        with data_storage.open_write_stream(export_path) as buffer:
            self._export_model_to_onnx(
                model=model, test_input=test_input, onnx_path=buffer, logger=logger
            )

        with data_storage.get(export_path) as file:
            validate_onnx_model(onnx_file=file, test_input=test_input, logger=logger)

        finish_msg = f"📦 ONNX model exported to {export_path} in {data_storage.base_path}."
        logger.info(finish_msg) if logger else print(finish_msg)

        return export_path

    def export_to_binary(
        self, model: torch.nn.Module, test_input: torch.Tensor, logger: Logger | None = None
    ) -> BinaryIO:
        """
        Exports the given PyTorch model to ONNX format using BytesIO.

        Args:
            model (torch.nn.Module): The PyTorch model to export into onnx format.
            test_input (torch.Tensor): A sample input tensor for tracing the model.
        Returns:
            BinaryIO: A BytesIO stream containing the ONNX model.
        """
        model, test_input = self._move_to_cpu(model=model, test_input=test_input)

        buffer = io.BytesIO()
        self._export_model_to_onnx(model=model, test_input=test_input, onnx_path=buffer)
        buffer.seek(0)
        buffered = io.BufferedReader(buffer)
        validate_onnx_model(onnx_file=buffered, test_input=test_input, logger=logger)
        buffered.seek(0)

        finish_msg = "💾 ONNX model exported as BytesIO buffer"
        logger.info(finish_msg) if logger else print(finish_msg)

        return buffered

    def _export_model_to_onnx(
        self,
        model: torch.nn.Module,
        test_input: torch.Tensor,
        onnx_path: Path | io.BytesIO,
        logger: Logger | None = None,
    ):
        """Uses standard export strategy to export the model to ONNX.

        Args:
            model (torch.nn.Module): The PyTorch model to export.
            test_input (torch.Tensor): A sample input tensor for tracing the model.
            onnx_path (Path | io.BytesIO): Path or BytesIO stream to save the ONNX model.
            logger (Logger | None): Optional logger for logging messages.
        """
        try:
            export_pytorch_to_onnx(model=model, test_input=test_input, onnx_path=onnx_path)
            success_msg = "✅ Standard export strategy succeeded."
            logger.info(success_msg) if logger else print(success_msg)
        except Exception as e:
            exception_msg = f"❌ Standard export strategy failed with exception: {e}"
            logger.error(exception_msg) if logger else print(exception_msg)
            raise
        finally:
            model, test_input = self._restore_device(model=model, test_input=test_input)

    def _move_to_cpu(
        self, model: torch.nn.Module, test_input: torch.Tensor
    ) -> tuple[torch.nn.Module, torch.Tensor]:
        """Prepares the model and input tensor for ONNX export

        Args:
            model (torch.nn.Module): The PyTorch model to export.
            test_input (torch.Tensor): A sample input tensor for tracing the model.

        Returns:
            tuple[torch.nn.Module, torch.Tensor]: The model and input tensor on CPU.
        """
        model.eval()
        self._stored_model_device = next(model.parameters()).device
        self._stored_tensor_device = test_input.device
        return model.cpu(), test_input.cpu()

    def _restore_device(
        self, model: torch.nn.Module, test_input: torch.Tensor
    ) -> tuple[torch.nn.Module, torch.Tensor]:
        """Restores the model and input tensor to their original device.
        Args:
            model (torch.nn.Module): The PyTorch model to export.
            test_input (torch.Tensor): A sample input tensor for tracing the model.

        Returns:
            tuple[torch.nn.Module, torch.Tensor]: The model and input tensor on their
            original device.
        """
        model = model.to(self._stored_model_device)
        if test_input.device.type != self._stored_tensor_device.type:
            test_input = test_input.to(self._stored_tensor_device)
        return model, test_input
