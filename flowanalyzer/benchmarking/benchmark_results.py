"""Dataclasses for structured benchmark results and comparison reports."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.storeutils import store_in_yaml


@dataclass
class ModelInfo:
    """Model metadata and configuration."""

    name: str
    device: str
    model_size_mb: float
    input_shape: list[int]
    num_parameters: int | None = None  # PyTorch only
    onnx_path: str | None = None  # ONNX only


@dataclass
class TimingStats:
    """Inference timing statistics in milliseconds."""

    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    throughput_fps: float


@dataclass
class MemoryUsageStats:
    """Memory usage statistics in MB."""

    memory_peak_mb: float
    memory_used_mb: float = 0.0
    memory_before_mb: float = 0.0
    memory_after_mb: float = 0.0


@dataclass
class ThroughputMetrics:
    """Throughput metrics for a specific batch size."""

    samples_per_second: float
    batches_per_second: float
    latency_per_sample_ms: float
    num_inferences: int
    elapsed_time_s: float


@dataclass
class FLOPsMetrics:
    """FLOP count and efficiency metrics (PyTorch only).
    FLOPs: Floating Point Operations needed for one inference."""

    total_flops: int
    gflops: float
    flops_per_parameter: float


@dataclass
class EfficiencyMetrics:
    """Computational efficiency metrics (PyTorch only)."""

    gflops_per_second: float
    parameters_per_mb: float
    flops_per_mb: float


@dataclass
class BenchmarkResults:
    """Complete benchmark results for a single model (PyTorch or ONNX)."""

    model_info: ModelInfo
    timing: TimingStats
    memory: MemoryUsageStats
    throughput: dict[int, ThroughputMetrics] = field(default_factory=dict)
    flops: FLOPsMetrics | None = None  # PyTorch only
    efficiency_metrics: EfficiencyMetrics | None = None  # PyTorch only

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary representation compatible with YAML storage.
        """
        result = {
            "model_info": asdict(self.model_info),
            "timing": asdict(self.timing),
            "memory": asdict(self.memory),
            "throughput": {bs: asdict(metrics) for bs, metrics in self.throughput.items()},
        }
        if self.flops is not None:
            result["flops"] = asdict(self.flops)
        if self.efficiency_metrics is not None:
            result["efficiency_metrics"] = asdict(self.efficiency_metrics)
        return result

    def save(
        self, output_storage: DataStorage, subfolder: str | Path, name: str = "benchmark_results"
    ) -> None:
        """Save benchmark results to YAML file.

        Args:
            output_storage: DataStorage interface.
            subfolder: Directory to save results.
            name: Base filename (without extension).
        """
        file_path = Path(subfolder) / f"{name}.yaml"
        store_in_yaml(output_storage=output_storage, file_path=file_path, data=self.to_dict())

    @property
    def inference_time_ms(self) -> float:
        """Get mean inference time in milliseconds."""
        return self.timing.mean_ms

    @property
    def throughput_fps(self) -> float:
        """Get throughput in frames per second."""
        return self.timing.throughput_fps

    @property
    def model_size_mb(self) -> float:
        """Get model size in MB."""
        return self.model_info.model_size_mb

    @property
    def peak_memory_mb(self) -> float:
        """Get peak memory usage in MB."""
        return self.memory.memory_peak_mb

    @property
    def memory_used_mb(self) -> float:
        """Get memory used in MB."""
        return self.memory.memory_used_mb


@dataclass
class PerformanceGains:
    """Performance comparison metrics between PyTorch and ONNX."""

    inference_speedup: float
    throughput_improvement: float
    size_ratio: float
    size_reduction_percent: float
    memory_usage_ratio: float
    peak_memory_ratio: float


@dataclass
class ComparisonReport:
    """Comparison report between PyTorch and ONNX benchmark results."""

    # Threshold constants for recommendations
    EXCELLENT_SPEEDUP_THRESHOLD: ClassVar[float] = 2.0
    GOOD_SPEEDUP_THRESHOLD: ClassVar[float] = 1.5
    MODEST_SPEEDUP_THRESHOLD: ClassVar[float] = 1.1
    SIGNIFICANT_SIZE_REDUCTION: ClassVar[float] = 0.5
    GOOD_SIZE_REDUCTION: ClassVar[float] = 0.8
    EXCELLENT_THROUGHPUT_THRESHOLD: ClassVar[float] = 3.0
    GOOD_THROUGHPUT_THRESHOLD: ClassVar[float] = 2.0

    pytorch_results: BenchmarkResults
    onnx_results: BenchmarkResults
    performance_gains: PerformanceGains | None = None
    recommendations: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Calculate performance gains and generate recommendations."""
        if self.performance_gains is None:
            self.performance_gains = self._calculate_performance_gains()
        if not self.recommendations:
            self.recommendations = self._generate_recommendations()

    def _calculate_performance_gains(self) -> PerformanceGains:
        """Calculate performance comparison metrics.

        Returns:
            PerformanceGains with speedup, throughput, size, and memory comparisons.
        """
        pytorch_time = self.pytorch_results.inference_time_ms
        onnx_time = self.onnx_results.inference_time_ms
        speedup = pytorch_time / onnx_time if onnx_time > 0 else 1.0

        pytorch_throughput = self.pytorch_results.throughput_fps
        onnx_throughput = self.onnx_results.throughput_fps
        throughput_improvement = (
            onnx_throughput / pytorch_throughput if pytorch_throughput > 0 else 1.0
        )

        pytorch_size = self.pytorch_results.model_size_mb
        onnx_size = self.onnx_results.model_size_mb
        size_ratio = onnx_size / pytorch_size if pytorch_size > 0 else 1.0

        pytorch_memory = self.pytorch_results.memory_used_mb
        onnx_memory = self.onnx_results.memory_used_mb
        memory_usage_ratio = onnx_memory / pytorch_memory if pytorch_memory > 0 else 1.0

        pytorch_peak = self.pytorch_results.peak_memory_mb
        onnx_peak = self.onnx_results.peak_memory_mb
        peak_memory_ratio = onnx_peak / pytorch_peak if pytorch_peak > 0 else 1.0

        return PerformanceGains(
            inference_speedup=speedup,
            throughput_improvement=throughput_improvement,
            size_ratio=size_ratio,
            size_reduction_percent=(1 - size_ratio) * 100,
            memory_usage_ratio=memory_usage_ratio,
            peak_memory_ratio=peak_memory_ratio,
        )

    def _generate_recommendations(self) -> list[str]:
        """Generate deployment recommendations based on performance gains.

        Returns:
            List of recommendation strings with emoji indicators.
        """
        recommendations = []
        gains = self.performance_gains

        # Speedup recommendations
        if gains.inference_speedup > self.EXCELLENT_SPEEDUP_THRESHOLD:
            recommendations.append(
                f"✅ Excellent speedup achieved ({gains.inference_speedup:.2f}x faster) - "
                "ONNX is recommended for deployment"
            )
        elif gains.inference_speedup > self.GOOD_SPEEDUP_THRESHOLD:
            recommendations.append(
                f"✅ Good speedup ({gains.inference_speedup:.2f}x faster) - "
                "ONNX provides solid performance benefits"
            )
        elif gains.inference_speedup > self.MODEST_SPEEDUP_THRESHOLD:
            recommendations.append(
                f"⚠️ Modest speedup ({gains.inference_speedup:.2f}x faster) - "
                "consider edge deployment benefits vs complexity"
            )
        else:
            recommendations.append(
                f"❌ Poor speedup ({gains.inference_speedup:.2f}x) - "
                "investigate model complexity or try different optimization"
            )

        # Size reduction recommendations
        if gains.size_ratio < self.SIGNIFICANT_SIZE_REDUCTION:
            recommendations.append(
                f"✅ Significant size reduction ({gains.size_reduction_percent:.1f}% smaller) - "
                "great for edge deployment"
            )
        elif gains.size_ratio < self.GOOD_SIZE_REDUCTION:
            recommendations.append(
                f"✅ Good size reduction ({gains.size_reduction_percent:.1f}% smaller) - "
                "suitable for resource-constrained deployment"
            )
        else:
            recommendations.append(
                f"⚠️ Minimal size reduction ({gains.size_reduction_percent:.1f}% smaller) - "
                "benefits mainly from inference speed"
            )

        # Throughput recommendations
        if gains.throughput_improvement > self.EXCELLENT_THROUGHPUT_THRESHOLD:
            recommendations.append(
                f"🚀 Excellent throughput ({gains.throughput_improvement:.2f}x improvement) - "
                "ideal for high-volume inference"
            )
        elif gains.throughput_improvement > self.GOOD_THROUGHPUT_THRESHOLD:
            recommendations.append(
                f"📈 Good throughput improvement ({gains.throughput_improvement:.2f}x) - "
                "suitable for production workloads"
            )

        return recommendations

    def to_dict(self) -> dict:
        """Convert comparison report to dictionary for serialization.

        Returns:
            Dictionary representation compatible with YAML storage.
        """
        return {
            "pytorch_vs_onnx_comparison": {
                "pytorch_model": {
                    "inference_time_ms": self.pytorch_results.inference_time_ms,
                    "throughput_fps": self.pytorch_results.throughput_fps,
                    "model_size_mb": self.pytorch_results.model_size_mb,
                    "peak_memory_mb": self.pytorch_results.peak_memory_mb,
                },
                "onnx_model": {
                    "inference_time_ms": self.onnx_results.inference_time_ms,
                    "throughput_fps": self.onnx_results.throughput_fps,
                    "model_size_mb": self.onnx_results.model_size_mb,
                    "peak_memory_mb": self.onnx_results.peak_memory_mb,
                },
                "performance_gains": asdict(self.performance_gains),
                "recommendations": self.recommendations,
            }
        }

    def save(
        self,
        output_storage: DataStorage,
        subfolder: str | Path,
        filename: str = "comparison_report.yaml",
    ) -> None:
        """Save comparison report to YAML file.

        Args:
            output_storage: DataStorage interface.
            subfolder: Directory to save report.
            filename: Report filename.
        """
        file_path = Path(subfolder) / filename
        store_in_yaml(output_storage=output_storage, file_path=file_path, data=self.to_dict())
