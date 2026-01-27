"""Class for benchmarking hardware based PyTorch model performance on edge devices."""

import time
from logging import Logger

import numpy as np
import torch
from thop import profile

from flowanalyzer.benchmarking.benchmark_base import HardwareBenchmark
from flowanalyzer.benchmarking.benchmark_results import (
    BenchmarkResults,
    EfficiencyMetrics,
    FLOPsMetrics,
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


class TorchHardwareBench(HardwareBenchmark):
    """Class for benchmarking PyTorch model performance on hardware devices."""

    device: torch.device
    MIN_SPATIAL_DIMENSIONS = 3
    MIN_4D_DIMENSIONS = 4

    def __init__(self, device: str = "auto"):
        """Initialize the benchmarker with the specified device.

        Args:
            device: The device to run the benchmarks on (e.g., 'cpu', 'cuda', 'auto').
        """
        super().__init__()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def run_benchmark(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        model_name: str = "pytorch_model",
        logger: Logger | None = None,
    ) -> BenchmarkResults:
        """Run comprehensive benchmark including FLOPs, timing, memory, and throughput.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor.
            model_name: Name for logging purposes.
            logger: Optional logger for output messages.

        Returns:
            BenchmarkResults with complete benchmark data.
        """
        model.eval()
        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        self._log_benchmark_start(model_name, logger)

        # Model info
        num_parameters = sum(p.numel() for p in model.parameters())
        model_size_mb = self.get_model_size(model=model)
        self._log_model_size(model_size_mb, logger)

        # FLOPs measurement
        flops = self.count_flops(model=model, input_tensor=input_tensor, logger=logger)
        flops_msg = f"📊 Model requires {flops:,} FLOPs for one inference"
        logger.info(flops_msg) if logger else print(flops_msg)

        # Timing measurement
        timing_stats = self.measure_inference_time(model=model, input_tensor=input_tensor)
        self._log_timing(timing_stats, logger)

        # Memory measurement
        memory_stats = self.measure_memory_usage(
            model=model, input_tensor=input_tensor, logger=logger
        )
        self._log_memory(memory_stats, logger)

        # Throughput measurement
        throughput_metrics = self.benchmark_throughput(
            model=model, input_tensor=input_tensor, logger=logger
        )
        for batch_size, results in throughput_metrics.items():
            self._log_throughput(batch_size, results, logger)

        # Build structured results
        model_info = ModelInfo(
            name=model_name,
            device=str(self.device),
            model_size_mb=model_size_mb,
            input_shape=list(input_tensor.shape),
            num_parameters=num_parameters,
        )

        flops_metrics = FLOPsMetrics(
            total_flops=flops,
            gflops=flops / 1e9,
            flops_per_parameter=flops / num_parameters if num_parameters > 0 else 0,
        )

        efficiency = EfficiencyMetrics(
            gflops_per_second=(flops / 1e9) / (timing_stats.mean_ms / 1000)
            if timing_stats.mean_ms > 0
            else 0,
            parameters_per_mb=num_parameters / model_size_mb if model_size_mb > 0 else 0,
            flops_per_mb=flops / model_size_mb if model_size_mb > 0 else 0,
        )

        self.results = BenchmarkResults(
            model_info=model_info,
            timing=timing_stats,
            memory=memory_stats,
            throughput=throughput_metrics,
            flops=flops_metrics,
            efficiency_metrics=efficiency,
        )

        self._log_benchmark_complete(model_name, logger)
        return self.results

    @staticmethod
    def get_model_size(model: torch.nn.Module) -> float:
        """Get PyTorch model size in MB.

        Args:
            model: PyTorch model to measure.

        Returns:
            Model size in MB.
        """
        return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2

    def benchmark_throughput(  # noqa: PLR0913
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        batch_sizes: list[int] | None = None,
        duration_seconds: float = 10.0,
        num_warmup: int = 10,
        logger: Logger | None = None,
    ) -> dict[int, ThroughputMetrics]:
        """Benchmark throughput at different batch sizes.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor (batch_size=1).
            batch_sizes: List of batch sizes to test.
            duration_seconds: How long to run each batch size test.
            num_warmup: Number of warmup runs before measurement.
            logger: Optional logger for output messages.

        Returns:
            Dictionary mapping batch_size to ThroughputMetrics.

        Raises:
            RuntimeError: If out of memory occurs during benchmarking.
        """
        batch_sizes = batch_sizes or [1, 2, 4, 8, 16, 32]
        model.eval()
        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        results = {}

        for batch_size in batch_sizes:
            try:
                batched_input = (
                    (input_tensor if input_tensor.size(0) == 1 else input_tensor[0:1])
                    .repeat(*([batch_size] + [1] * (input_tensor.ndim - 1)))
                    .to(self.device)
                )

                # Warmup
                with torch.no_grad():
                    for _ in range(num_warmup):
                        _ = model(batched_input)

                # Benchmark for specified duration
                start_time = time.time()
                num_inferences = 0

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

                with torch.no_grad():
                    while time.time() - start_time < duration_seconds:
                        _ = model(batched_input)
                        num_inferences += 1

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

                elapsed_time = time.time() - start_time
                results[batch_size] = calculate_throughput_metrics(
                    num_inferences, batch_size, elapsed_time
                )

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    oom_msg = f"OOM at batch size {batch_size}, skipping larger sizes"
                    logger.warning(oom_msg) if logger else print(oom_msg)
                    break
                else:
                    raise e

        return results

    def measure_memory_usage(
        self, model: torch.nn.Module, input_tensor: torch.Tensor, logger: Logger | None = None
    ) -> MemoryUsageStats:
        """Measure memory usage during inference.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor.
            logger: Optional logger for output messages.

        Returns:
            MemoryUsageStats with memory statistics in MB.
        """
        model.eval()
        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        if self.device.type == "cuda":
            # GPU memory measurement
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            memory_before = torch.cuda.memory_allocated() / 1024**2

            with torch.no_grad():
                _ = model(input_tensor)

            memory_peak = torch.cuda.max_memory_allocated() / 1024**2
            memory_after = torch.cuda.memory_allocated() / 1024**2

            return MemoryUsageStats(
                memory_peak_mb=memory_peak,
                memory_used_mb=memory_peak - memory_before,
                memory_before_mb=memory_before,
                memory_after_mb=memory_after,
            )
        else:
            # CPU memory measurement
            with CPUMemoryMonitor() as monitor:
                with torch.no_grad():
                    _ = model(input_tensor)
            return monitor.get_results()

    def measure_inference_time(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        num_warmup: int = 10,
        num_runs: int = 100,
    ) -> TimingStats:
        """Measure inference time with statistical analysis.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor.
            num_warmup: Number of warmup runs.
            num_runs: Number of measurement runs.

        Returns:
            TimingStats with timing statistics.
        """
        model.eval()
        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        # Warmup runs
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(input_tensor)

        # Synchronize for accurate timing
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # Measurement runs
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = time.perf_counter()
                _ = model(input_tensor)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

                end_time = time.perf_counter()
                times.append((end_time - start_time) * 1000)

        return calculate_timing_statistics(np.array(times))

    def count_flops(
        self, model: torch.nn.Module, input_tensor: torch.Tensor, logger: Logger | None = None
    ) -> int:
        """Count FLOPs for PyTorch model using hook-based approach.

        FLOPs (Floating Point Operations) describes the number of operations (additions,
        multiplications) required to perform one inference pass through the model. The lesser
        FLOPs a model requires, the more efficient it is.

        FLOPs are often also referred to as MACs - Multiply-Accumulate Operations. The relation
        is that 1 MAC = 2 FLOPs (1 multiplication + 1 addition). Do not mistake FLOPs with
        FLOPS, which describes Floating Point Operations Per Second, a measure of performance.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor.
            logger: Optional logger for output messages.

        Returns:
            Total number of FLOPs.
        """
        model.eval()
        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        if profile is not None:
            flops, _ = profile(model=model, inputs=(input_tensor,), verbose=False)
            return int(flops)
        else:
            warn_msg = "thop unavailable, using manual FLOP estimation"
            logger.warning(warn_msg) if logger else print(warn_msg)
            return self._estimate_flops_manual(
                model=model, input_tensor=input_tensor, logger=logger
            )

    def _estimate_flops_manual(
        self, model: torch.nn.Module, input_tensor: torch.Tensor, logger: Logger | None = None
    ) -> int:
        """Manual FLOP estimation for common layer types.

        FLOPs (Floating Point Operations) describes the number of operations (additions,
        multiplications) required to perform one inference pass through the model. The lesser
        FLOPs a model requires, the more efficient it is.

        FLOPs are often also referred to as MACs - Multiply-Accumulate Operations. The relation
        is that 1 MAC = 2 FLOPs (1 multiplication + 1 addition). Do not mistake FLOPs with
        FLOPS, which describes Floating Point Operations Per Second, a measure of performance.

        Args:
            model: PyTorch model to benchmark.
            input_tensor: Sample input tensor.
            logger: Optional logger for output messages.

        Returns:
            Estimated total number of FLOPs.
        """
        total_flops = 0
        input_shape = input_tensor.shape
        skipped_layers = dict()

        model.to(self.device)
        input_tensor = input_tensor.to(self.device)

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                # Estimate output spatial dimensions (simplified)
                has_height = len(input_shape) >= self.MIN_SPATIAL_DIMENSIONS
                has_width = len(input_shape) >= self.MIN_4D_DIMENSIONS
                output_h = input_shape[-2] // module.stride[0] if has_height else 1
                output_w = input_shape[-1] // module.stride[1] if has_width else 1

                flops = (
                    module.in_channels
                    * module.kernel_size[0]
                    * module.kernel_size[1]
                    * output_h
                    * output_w
                    * module.out_channels
                ) // module.groups
                total_flops += flops

            elif isinstance(module, torch.nn.Linear):
                total_flops += module.in_features * module.out_features
            elif len(list(module.children())) == 0:  # Leaf module
                if any(True for _ in module.parameters(recurse=False)):  # Has parameters
                    skipped_layers[name] = type(module).__name__

        if skipped_layers:
            layer_types = set(skipped_layers.values())
            warn_msg = f"Skipped FLOP estimation for: {', '.join(sorted(layer_types))}"
            logger.warning(warn_msg) if logger else print(warn_msg)

        return total_flops
