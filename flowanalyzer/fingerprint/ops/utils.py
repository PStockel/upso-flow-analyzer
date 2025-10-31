"""Utility functions for fingerprint operations."""

from logging import Logger

import numpy as np
import psutil
import torch

from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile


def check_batch_size(
    sensor_file: EmatSensorDataFile, measurements_to_load: int, batch_size_in: int, logger: Logger
) -> int:
    """
    Check and adjust the batch size based on available memory.

    Args:
        sensor_file (EmatSensorDataFile): The sensor file to load.
        measurements_to_load (int): The number of measurements to load.
        batch_size_in (int): The initial batch size.
        logger (Logger): The logger to use for warnings.

    Returns:
        int: The adjusted batch size.
    """

    bscans = load_bscans_from_file_list(
        sensor_files=[sensor_file],
        measurements_to_load=measurements_to_load,
    )

    max_batch_size = get_max_batch_size(
        bscan_size=bscans[0].scan_data.shape[1:],
        bscan_channels=bscans[0].scan_data.shape[0],
        bscans_per_file=len(bscans),
    )
    logger.info(f"Maximum batch size for current configuration: {max_batch_size}")
    batch_size = min(
        batch_size_in,
        max_batch_size,
    )
    if batch_size < batch_size_in:
        logger.warning(
            f"Reducing batch size from {batch_size_in} to {batch_size} due to memory constraints.",
        )
    return batch_size


def get_max_batch_size(
    bscan_size: tuple[int, int],
    bscan_channels: int,
    bscans_per_file: int = 10,
    device_type: str = "cpu",
) -> int:
    """
    Get the maximum batch size for training based on input size, input channel number and
    compute capabilities.

    Args:
        input_size (tuple[int, int]): The size of the input B-scan (height, width).
        input_channels (int): The number of channels in the input data.
    Returns:
        int: The maximum batch size that can be used for training.
    """

    bscan_memory = (
        int(np.prod(bscan_size)) * bscan_channels * bscans_per_file * 4
    )  # 4 bytes for float32
    if device_type == "cpu":
        memory_info = psutil.virtual_memory()
        total_memory = memory_info.total
    elif device_type == "cuda":
        total_memory = torch.cuda.mem_get_info()[1]
    else:
        raise ValueError(f"Unsupported device: {device_type}. Use 'cpu' or 'cuda'.")
    usable_memory = total_memory * 0.25  # Use only 25% of total GPU memory
    max_batch_size = int(usable_memory / bscan_memory)
    return max_batch_size
