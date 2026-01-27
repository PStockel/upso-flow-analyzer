"""Abstract base class for hardware benchmarking."""

from abc import ABC, abstractmethod
from logging import Logger

from flowanalyzer.benchmarking.benchmark_results import (
    BenchmarkResults,
    MemoryUsageStats,
    ThroughputMetrics,
    TimingStats,
)


class HardwareBenchmark(ABC):
    """Abstract base class for hardware model benchmarking.

    Provides common infrastructure for benchmarking different model formats
    (PyTorch, ONNX, etc.) on various hardware devices.
    """

    results: BenchmarkResults | None

    def __init__(self):
        """Initialize the benchmark."""
        self.results = None

    @abstractmethod
    def measure_inference_time(self, *args, **kwargs) -> TimingStats:
        """Measure inference time with statistical analysis.

        Returns:
            TimingStats with timing statistics.
        """
        pass

    @abstractmethod
    def measure_memory_usage(self, *args, **kwargs) -> MemoryUsageStats:
        """Measure memory usage during inference.

        Returns:
            MemoryUsageStats with memory statistics in MB.
        """
        pass

    @abstractmethod
    def benchmark_throughput(self, *args, **kwargs) -> dict[int, ThroughputMetrics]:
        """Benchmark throughput at different batch sizes.

        Returns:
            Dictionary mapping batch_size to ThroughputMetrics.
        """
        pass

    @abstractmethod
    def get_model_size(self, *args, **kwargs) -> float:
        """Get model size in MB.

        Returns:
            Model size in MB.
        """
        pass

    @staticmethod
    def _log_benchmark_start(model_name: str, logger: Logger | None = None) -> None:
        """Log benchmark start message.

        Args:
            model_name: Name of the model being benchmarked.
            logger: Optional logger instance.
        """
        msg = f"[Benchmark]: 🔄 Running comprehensive benchmark for {model_name}..."
        logger.info(msg) if logger else print(msg)

    @staticmethod
    def _log_benchmark_complete(model_name: str, logger: Logger | None = None) -> None:
        """Log benchmark completion message.

        Args:
            model_name: Name of the model being benchmarked.
            logger: Optional logger instance.
        """
        msg = f"[Benchmark]: ✅ Benchmark completed for {model_name}"
        logger.info(msg) if logger else print(msg)

    @staticmethod
    def _log_model_size(size_mb: float, logger: Logger | None = None) -> None:
        """Log model size message.

        Args:
            size_mb: Model size in MB.
            logger: Optional logger instance.
        """
        msg = f"[Benchmark]: 📦 Model size: {size_mb:.2f} MB"
        logger.info(msg) if logger else print(msg)

    @staticmethod
    def _log_timing(timing_metrics: TimingStats, logger: Logger | None = None) -> None:
        """Log timing results message.

        Args:
            timing_metrics: TimingStats with timing statistics.
            logger: Optional logger instance.
        """
        msg = (
            f"[Benchmark]: ⏱️ Mean inference time: {timing_metrics.mean_ms:.2f} ms "
            f"(± {timing_metrics.std_ms:.2f} ms)"
        )
        logger.info(msg) if logger else print(msg)

    @staticmethod
    def _log_memory(memory_metrics: MemoryUsageStats, logger: Logger | None = None) -> None:
        """Log memory usage message.

        Args:
            memory_metrics: MemoryUsageStats with memory statistics.
            logger: Optional logger instance.
        """
        msg = f"[Benchmark]: 💾 Peak memory used: {memory_metrics.memory_peak_mb:.2f} MB"
        logger.info(msg) if logger else print(msg)

    @staticmethod
    def _log_throughput(
        batch_size: int, throughput_metrics: ThroughputMetrics, logger: Logger | None = None
    ) -> None:
        """Log throughput results for a specific batch size.

        Args:
            batch_size: Batch size used for this measurement.
            throughput_metrics: ThroughputMetrics with throughput metrics.
            logger: Optional logger instance.
        """
        msg = (
            f"[Benchmark]: 🚚 Throughput at batch size {batch_size}: "
            f"{throughput_metrics.samples_per_second:.2f} samples/s, "
            f"latency per sample: {throughput_metrics.latency_per_sample_ms:.2f} ms"
        )
        logger.info(msg) if logger else print(msg)
