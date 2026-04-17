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


def check_batch_size_for_bscan(
    sensor_files: list[EmatSensorDataFile],
    measurements_to_load: list[str],
    batch_size_in: int,
    cleaned: bool = False,
    device_type: str = "cpu",
    logger: Logger | None = None,
) -> int:
    """
    Check given batch size for loading individual bscans and adjust based on available memory and
    input bscan size.

    Args:
        sensor_files (list[EmatSensorDataFile]): The sensor files to load.
        measurements_to_load (list[str]): The measurements to load.
        batch_size_in (int): The initial batch size.
        cleaned (bool, optional): Whether the input bscan are cleaned or raw. Defaults to False.
        device_type (Optional[str], optional): The device for computation. Defaults to "cpu".
        logger (Logger): The logger to use for warnings.

    Returns:
        int: The adjusted batch size.
    """

    bscans = []
    for sensor_file in sensor_files:
        try:
            bscans = load_bscans_from_file_list(
                sensor_files=[sensor_file],
                measurements_to_load=measurements_to_load,
                cleaned=cleaned,
            )
            if len(bscans) > 0:
                break
        except Exception as e:
            if logger:
                logger.warning(f"Could not load bscans from file {sensor_file.filename}: {e}")
            continue

    if len(bscans) == 0:
        raise ValueError("No bscans could be loaded from the provided sensor files.")
    bscan_memory = (
        int(np.prod(bscans[0].scan_data.shape))  # bscan shape
        * np.dtype(bscans[0].scan_data.dtype).itemsize
    )
    max_batch_size = get_max_batch_size(
        bscan_memory=bscan_memory,
        device_type=device_type,
    )
    if logger:
        logger.info(f"Maximum batch size for current configuration: {max_batch_size}")
    batch_size = min(
        batch_size_in,
        max_batch_size,
    )
    if batch_size < batch_size_in:
        if logger:
            logger.warning(
                f"Reducing batch size from {batch_size_in} to {batch_size} "
                "due to memory constraints.",
            )
    return batch_size


def check_batch_size_for_file(
    sensor_files: list[EmatSensorDataFile],
    measurements_to_load: list[str],
    batch_size_in: int,
    cleaned: bool = False,
    device_type: str = "cpu",
    logger: Logger | None = None,
) -> int:
    """
    Check given batch size for loading complete files and adjust based on available memory and
    input file size.

    Args:
        sensor_files (list[EmatSensorDataFile]): The sensor files to load.
        measurements_to_load (int): The number of measurements to load.
        batch_size_in (int): The initial batch size.
        cleaned (bool, optional): Whether the input bscan are cleaned or raw. Defaults to False.
        device_type (Optional[str], optional): The device for computation. Defaults to "cpu".
        logger (Logger): The logger to use for warnings.

    Returns:
        int: The adjusted batch size.
    """

    # get bscans of one file to estimate memory usage
    bscans = []
    for sensor_file in sensor_files:
        try:
            bscans = load_bscans_from_file_list(
                sensor_files=[sensor_file],
                measurements_to_load=measurements_to_load,
                cleaned=cleaned,
            )
            if len(bscans) > 0:
                break
        except Exception as e:
            if logger:
                logger.warning(f"Could not load bscans from file {sensor_file.filename}: {e}")
            continue

    if len(bscans) == 0:
        raise ValueError("No bscans could be loaded from the provided sensor files.")
    bscan_memory = (
        int(np.prod(bscans[0].scan_data.shape))  # bscan shape
        * len(bscans)  # number of bscans in file
        * np.dtype(bscans[0].scan_data.dtype).itemsize
    )
    max_batch_size = get_max_batch_size(
        bscan_memory=bscan_memory,
        device_type=device_type,
    )
    if logger:
        logger.info(f"Maximum batch size for current configuration: {max_batch_size}")
    batch_size = min(
        batch_size_in,
        max_batch_size,
    )
    if batch_size < batch_size_in:
        if logger:
            logger.warning(
                f"Reducing batch size from {batch_size_in} to {batch_size} "
                "due to memory constraints.",
            )
    return batch_size
