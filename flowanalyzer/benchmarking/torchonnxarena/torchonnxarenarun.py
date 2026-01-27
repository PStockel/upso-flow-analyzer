"""Model benchmarking utilities for performance measurement and analysis."""

from logging import Logger
from pathlib import Path

import torch

from flowanalyzer.benchmarking.benchmark_results import BenchmarkResults, ComparisonReport
from flowanalyzer.benchmarking.torchonnxarena.onnxhardwarebench import OnnxHardwareBench
from flowanalyzer.benchmarking.torchonnxarena.torchhardwarebench import TorchHardwareBench
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.export.configs import TorchOnnxArenaConfig


class TorchOnnxArenaRun:
    """
    Comprehensive benchmarking class for comparing hardware performance of a
    PyTorch model and its ONNX conversion.
    """

    pytorch_benchmarker: TorchHardwareBench
    onnx_benchmarker: OnnxHardwareBench
    config: TorchOnnxArenaConfig
    pytorch_results: BenchmarkResults | None
    onnx_results: BenchmarkResults | None
    comparison_report: ComparisonReport | None

    def __init__(self, config: TorchOnnxArenaConfig):
        """Initialize benchmarker with device configuration."""
        self.pytorch_benchmarker = TorchHardwareBench("cpu")
        self.onnx_benchmarker = OnnxHardwareBench()
        self.config = config
        self.pytorch_results: BenchmarkResults | None = None
        self.onnx_results: BenchmarkResults | None = None
        self.comparison_report: ComparisonReport | None = None

    @property
    def recommendations(self) -> list[str]:
        """Get recommendations from comparison report.

        Returns:
            List of recommendation strings, empty if no comparison report exists.
        """
        return self.comparison_report.recommendations if self.comparison_report else []

    def benchmark_and_compare_models(  # noqa: PLR0913
        self,
        pytorch_model: torch.nn.Module,
        onnx_path: str | Path,
        test_input: torch.Tensor,
        output_storage: DataStorage,
        subfolder: str | Path,
        logger: Logger | None = None,
    ):
        """Benchmark ONNX model and create comparison report.

        Args:
            pytorch_model (torch.nn.Module): The original PyTorch model.
            onnx_path (str | Path): Path to the exported ONNX model.
            test_input (torch.Tensor): Sample input tensor for benchmarking.
            output_storage (DataStorage): Data storage interface.
            subfolder (str | Path): Directory to save benchmark results and reports.
            logger (Logger | None): Optional logger for logging messages.
        """

        if not (test_input is not None and onnx_path):
            return

        start_pytorch_msg = "[Benchmark]: 🚀 Starting benchmarking for Pytorch model..."
        logger.info(start_pytorch_msg) if logger else print(start_pytorch_msg)

        self.pytorch_results = self.pytorch_benchmarker.run_benchmark(
            model=pytorch_model, input_tensor=test_input, logger=logger
        )
        self.pytorch_results.save(
            output_storage=output_storage,
            subfolder=subfolder,
            name="pytorch_benchmark_results",
        )

        start_onnx_msg = "[Benchmark]: 🚀 Starting benchmarking for ONNX model..."
        logger.info(start_onnx_msg) if logger else print(start_onnx_msg)

        self.onnx_results = self.onnx_benchmarker.run_benchmark(
            onnx_storage=output_storage,
            onnx_path=onnx_path,
            test_input=test_input,
            logger=logger,
        )
        self.onnx_results.save(
            output_storage=output_storage,
            subfolder=subfolder,
            name="onnx_benchmark_results",
        )

        self._create_comparison_report(
            output_storage=output_storage,
            subfolder=subfolder,
            logger=logger,
        )

    def _create_comparison_report(
        self,
        output_storage: DataStorage,
        subfolder: str | Path,
        filename: str = "comparison_report.yaml",
        logger: Logger | None = None,
    ):
        """Create a detailed comparison report between PyTorch and ONNX models.

        Args:
            output_storage: DataStorage interface.
            subfolder: Directory to save report.
            filename: Report filename.
            logger: Optional logger for output messages.
        """

        # Create comparison report (automatically calculates gains and recommendations)
        self.comparison_report = ComparisonReport(
            pytorch_results=self.pytorch_results,
            onnx_results=self.onnx_results,
        )

        # Save report
        self.comparison_report.save(
            output_storage=output_storage,
            subfolder=subfolder,
            filename=filename,
        )

        msg = (
            f"✅ Model benchmark comparison report generated successfully. "
            f"Report saved to: {Path(subfolder) / filename}"
        )
        logger.info(msg) if logger else print(msg)
