"""Utils for IO operations"""

from logging import Logger

import numpy as np
import psutil
import torch

from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile


def get_max_batch_size(bscan_memory: int, device_type: str = "cuda") -> int:
    """
    Get the maximum batch size for training based on memory of single BScan and
    compute capabilities.

    Args:
        bscan_memory (int): Memory of single BScan .
        device (str): Device for computation.

    Returns:
        int: The maximum batch size that can be used for training.
    """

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


def check_batch_size(
    sensor_file: EmatSensorDataFile,
    measurements_to_load: list[str],
    batch_size_in: int,
    logger: Logger,
    cleaned_file: bool = False,
) -> int:
    """
    Check and adjust the batch size based on available memory.

    Args:
        sensor_file (EmatSensorDataFile): The sensor file to load.
        measurements_to_load (int): The number of measurements to load.
        batch_size_in (int): The initial batch size.
        logger (Logger): The logger to use for warnings.
        cleaned_file (bool, optional): Whether to clean the data. Defaults to False.

    Returns:
        int: The adjusted batch size.
    """

    bscans = load_bscans_from_file_list(
        sensor_files=[sensor_file],
        measurements_to_load=measurements_to_load,
        cleaned=cleaned_file,
    )

    bscan_memory = (
        int(np.prod(bscans[0].scan_data.shape[1:])) * bscans[0].scan_data.shape[0] * len(bscans) * 4
    )  # 4 bytes for float32
    max_batch_size = get_max_batch_size(
        bscan_memory=bscan_memory,
        device_type="cpu",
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
