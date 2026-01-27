"""Shared utilities for hardware benchmarking."""

import threading
import time

import numpy as np
import psutil

from flowanalyzer.benchmarking.benchmark_results import (
    MemoryUsageStats,
    ThroughputMetrics,
    TimingStats,
)


def calculate_timing_statistics(times: np.ndarray) -> TimingStats:
    """Calculate comprehensive timing statistics from inference measurements.

    Args:
        times: Array of inference times in milliseconds.

    Returns:
        Dictionary containing timing statistics (mean, std, min, max, median, percentiles, fps).
    """
    return TimingStats(
        mean_ms=np.mean(times),
        std_ms=np.std(times),
        min_ms=np.min(times),
        max_ms=np.max(times),
        median_ms=np.median(times),
        p95_ms=np.percentile(times, 95),
        p99_ms=np.percentile(times, 99),
        throughput_fps=1000.0 / float(np.mean(times)) if np.mean(times) > 0 else 0.0,
    )


def calculate_throughput_metrics(
    num_inferences: int, batch_size: int, elapsed_time: float
) -> ThroughputMetrics:
    """Calculate throughput metrics from benchmark measurements.

    Args:
        num_inferences: Total number of inference calls made.
        batch_size: Number of samples per inference.
        elapsed_time: Total elapsed time in seconds.

    Returns:
        ThroughputMetrics with throughput metrics.
    """
    total_samples = num_inferences * batch_size
    return ThroughputMetrics(
        samples_per_second=total_samples / elapsed_time,
        batches_per_second=num_inferences / elapsed_time,
        latency_per_sample_ms=elapsed_time / total_samples * 1000,
        num_inferences=num_inferences,
        elapsed_time_s=elapsed_time,
    )


class CPUMemoryMonitor:
    """Context manager for monitoring CPU memory usage during inference.

    Runs a background thread that continuously monitors memory usage and tracks the peak.

    Example:
        >>> with CPUMemoryMonitor() as monitor:
        ...     # Run inference
        ...     model(input)
        >>> print(monitor.get_results())
    """

    def __init__(self):
        """Initialize the memory monitor."""
        self.process = psutil.Process()
        self.memory_before = 0.0
        self.memory_after = 0.0
        self.peak_memory = 0.0
        self._monitoring = False
        self._monitor_thread = None

    def __enter__(self):
        """Start memory monitoring.

        Returns:
            Self for context manager protocol.
        """
        self.memory_before = self.process.memory_info().rss / 1024**2
        self.peak_memory = self.memory_before
        self._monitoring = True

        def memory_monitor():
            while self._monitoring:
                current_memory = self.process.memory_info().rss / 1024**2
                self.peak_memory = max(self.peak_memory, current_memory)
                time.sleep(0.01)

        self._monitor_thread = threading.Thread(target=memory_monitor, daemon=True)
        self._monitor_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop memory monitoring."""
        time.sleep(0.01)  # Allow final memory measurement
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)
        self.memory_after = self.process.memory_info().rss / 1024**2

    def get_results(self) -> MemoryUsageStats:
        """Get memory monitoring results.

        Returns:
            MemoryUsageStats with memory statistics in MB.
        """
        return MemoryUsageStats(
            memory_peak_mb=self.peak_memory,
            memory_used_mb=self.memory_after - self.memory_before,
            memory_before_mb=self.memory_before,
            memory_after_mb=self.memory_after,
        )
