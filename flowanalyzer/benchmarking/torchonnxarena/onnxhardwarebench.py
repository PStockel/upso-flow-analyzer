"""Class for benchmarking ONNX model performance on hardware devices."""

import time
from logging import Logger
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from flowanalyzer.benchmarking.benchmark_base import HardwareBenchmark
from flowanalyzer.benchmarking.benchmark_results import (
    BenchmarkResults,
    MemoryUsageStats,
    ModelInfo,
    ThroughputMetrics,
    TimingStats,
)
from flowanalyzer.benchmarking.benchmark_utils import (
    CPUMemoryMonitor,
    calculate_throughput_metrics,
    calculate_timing_statistics,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference


class OnnxHardwareBench(HardwareBenchmark):
    """Class for benchmarking ONNX model performance on hardware devices."""

    batch_dimension_count: int
    ort_session: onnxruntime.InferenceSession | None
    input_names: list[str] | None

    def __init__(self, batch_dimension_count: int = 4):
        """Initialize the benchmarker.

        Args:
            batch_dimension_count: Expected number of dimensions in batch inputs.
        """
        super().__init__()
        self.batch_dimension_count = batch_dimension_count
        self.ort_session = None
        self.input_names = None

    def run_benchmark(
        self,
        onnx_storage: DataStorage,
        onnx_path: str | Path,
        test_input: np.ndarray | torch.Tensor,
        model_name: str = "onnx_model",
        logger: Logger | None = None,
    ) -> BenchmarkResults:
        """Run comprehensive benchmark including timing, memory and throughput.

        Args:
            onnx_storage (DataStorage): Data storage interface
            onnx_path (str | Path): Path to the ONNX model file
            test_input (np.ndarray | torch.Tensor): Sample input tensor for benchmarking
            model_name (str): Name of the model for reporting
            logger (Logger | None): Optional logger for logging messages

        Returns:
            BenchmarkResults with complete benchmark data.
        """
        self._log_benchmark_start(model_name, logger)

        model_size_mb = self.get_model_size(onnx_storage=onnx_storage, onnx_path=onnx_path)
        self._log_model_size(model_size_mb, logger)

        timing_stats = self.measure_inference_time(
            onnx_storage=onnx_storage, onnx_path=onnx_path, test_input=test_input
        )
        self._log_timing(timing_stats, logger)

        memory_stats = self.measure_memory_usage(
            onnx_storage=onnx_storage, onnx_path=onnx_path, test_input=test_input
        )
        self._log_memory(memory_stats, logger)

        throughput_metrics = self.benchmark_throughput(
            onnx_storage=onnx_storage, onnx_path=onnx_path, test_input=test_input, logger=logger
        )
        for batch_size, results in throughput_metrics.items():
            self._log_throughput(batch_size, results, logger)

        # Build structured results
        model_info = ModelInfo(
            name=model_name,
            device="ONNX Runtime on CPU",
            model_size_mb=model_size_mb,
            input_shape=list(test_input.shape),
            onnx_path=str(onnx_path),
        )

        self.results = BenchmarkResults(
            model_info=model_info,
            timing=timing_stats,
            memory=memory_stats,
            throughput=throughput_metrics,
        )

        self._log_benchmark_complete(model_name, logger)
        return self.results

    @staticmethod
    def get_model_size(onnx_storage: DataStorage, onnx_path: str | Path) -> float:
        """Get ONNX model size in MB.

        Args:
            onnx_storage: DataStorage interface the onnx model is stored in.
            onnx_path: Path to the ONNX model file.

        Returns:
            Model size in MB.
        """
        with onnx_storage.get(onnx_path) as model_file:
            pos = model_file.tell()
            model_file.seek(0, 2)  # Move to end of file
            size = model_file.tell() - pos
            model_file.seek(pos)  # Restore position
        return size / 1024**2

    def measure_memory_usage(
        self,
        onnx_storage: DataStorage,
        onnx_path: str | Path,
        test_input: np.ndarray | torch.Tensor,
    ) -> MemoryUsageStats:
        """Measure memory usage during ONNX model inference.

        Args:
            onnx_storage: DataStorage interface.
            onnx_path: Path to the ONNX model file.
            test_input: Sample input tensor.

        Returns:
            MemoryUsageStats with memory statistics in MB.
        """
        self._ensure_session_loaded(onnx_storage=onnx_storage, onnx_path=onnx_path)
        test_input = (
            test_input.detach().cpu().numpy()
            if isinstance(test_input, torch.Tensor)
            else test_input
        )

        with CPUMemoryMonitor() as monitor:
            inputs = {self.input_names[0]: test_input}
            outputs = run_onnx_inference(self.ort_session, inputs)
            _ = outputs[0]

        return monitor.get_results()

    def measure_inference_time(
        self,
        onnx_storage: DataStorage,
        onnx_path: str | Path,
        test_input: np.ndarray | torch.Tensor,
        num_warmup: int = 10,
        num_runs: int = 100,
    ) -> TimingStats:
        """Measure average inference time of the ONNX model.

        Args:
            onnx_storage: Data storage interface.
            onnx_path: Path to the ONNX model file.
            test_input: Input data for the model.
            num_warmup: Number of warmup runs.
            num_runs: Number of measurement runs.

        Returns:
            TimingStats with inference time statistics.
        """
        self._ensure_session_loaded(onnx_storage, onnx_path)
        test_input = (
            test_input.detach().cpu().numpy()
            if isinstance(test_input, torch.Tensor)
            else test_input
        )

        # Warmup runs
        inputs = {self.input_names[0]: test_input}
        for _ in range(num_warmup):
            outputs = run_onnx_inference(self.ort_session, inputs)
            _ = outputs[0]

        # Measurement runs
        times = []
        for _ in range(num_runs):
            start_time = time.perf_counter()
            outputs = run_onnx_inference(self.ort_session, inputs)
            _ = outputs[0]
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)

        return calculate_timing_statistics(np.array(times))

    def benchmark_throughput(  # noqa: PLR0913
        self,
        onnx_storage: DataStorage,
        onnx_path: str | Path,
        test_input: np.ndarray | torch.Tensor,
        batch_sizes: list[int] | None = None,
        duration_seconds: float = 10.0,
        num_warmup: int = 10,
        logger: Logger | None = None,
    ) -> dict[int, ThroughputMetrics]:
        """Benchmark throughput of the ONNX model at different batch sizes.

        Args:
            onnx_storage: Data storage interface.
            onnx_path: Path to the ONNX model file.
            test_input: Input data for the model.
            batch_sizes: List of batch sizes to test.
            duration_seconds: How long to run each batch size test.
            num_warmup: Number of warmup runs before measurement.
            logger: Optional logger for output messages.

        Returns:
            Dictionary mapping batch_size to ThroughputMetrics.
        """
        self._ensure_session_loaded(onnx_storage, onnx_path)
        test_input = (
            test_input.detach().cpu().numpy()
            if isinstance(test_input, torch.Tensor)
            else test_input
        )

        batch_sizes = batch_sizes or [1, 2, 4, 8, 16, 32]
        throughput_results = {}

        for batch_size in batch_sizes:
            try:
                # Create batched input
                if test_input.ndim == self.batch_dimension_count:
                    if test_input.shape[0] == 1:
                        batched_input = np.repeat(test_input, batch_size, axis=0)
                    else:
                        batched_input = np.repeat(test_input[0:1], batch_size, axis=0)
                else:
                    batched_input = np.repeat(test_input[np.newaxis, :], batch_size, axis=0)

                # Warmup
                warmup_inputs = {self.input_names[0]: test_input}
                for _ in range(num_warmup):
                    outputs = run_onnx_inference(self.ort_session, warmup_inputs)
                    _ = outputs[0]

                # Benchmark
                start_time = time.time()
                num_inferences = 0
                batch_inputs = {self.input_names[0]: batched_input}

                while time.time() - start_time < duration_seconds:
                    outputs = run_onnx_inference(self.ort_session, batch_inputs)
                    _ = outputs[0]
                    num_inferences += 1

                elapsed_time = time.time() - start_time
                throughput_results[batch_size] = calculate_throughput_metrics(
                    num_inferences, batch_size, elapsed_time
                )

            except Exception as e:
                error_msg = f"Failed at batch size {batch_size}: {e}"
                logger.warning(error_msg) if logger else print(error_msg)
                break

        return throughput_results

    def _ensure_session_loaded(self, onnx_storage: DataStorage, onnx_path: str | Path) -> None:
        """Ensure ONNX session is loaded and cached for the given path.

        Args:
            onnx_storage: Data storage interface.
            onnx_path: Path to the ONNX model file.
        """
        onnx_path = Path(onnx_path)
        if self.ort_session is None or getattr(self, "_cached_path", None) != onnx_path:
            self.ort_session, self.input_names = load_onnx_session(onnx_storage, onnx_path)
            self._cached_path = onnx_path
