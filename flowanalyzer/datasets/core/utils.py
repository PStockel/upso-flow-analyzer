"""Utility functions for dataset operations."""

import hashlib
from pathlib import Path

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import DatasetPipelineConfig


def get_batch_list[T](items: list[T], batch_size: int) -> list[list[T]]:
    """Split a list into batches of specified size.

    Args:
        items: List to split into batches.
        batch_size: Maximum number of items per batch.

    Returns:
        List of batches, where each batch is a list of items.

    Example:
        >>> batch_list([1, 2, 3, 4, 5], 2)
        [[1, 2], [3, 4], [5]]
    """
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def compute_sensor_files_hash(sensor_files: list[EmatSensorDataFile]) -> str:
    """Compute a deterministic SHA-256 hash over the sensor file paths.

    The hash is computed from the sorted string representations of the full
    relative filepaths.  Sorting ensures that the same set of files always
    produces the same hash regardless of the order in which they are supplied.

    Args:
        sensor_files: List of sensor data files whose paths to hash.

    Returns:
        Hex-encoded SHA-256 digest of the sorted file paths.
    """
    sorted_paths = sorted(f.filepath.as_posix() for f in sensor_files)
    joined = "\n".join(sorted_paths)
    return hashlib.sha256(joined.encode()).hexdigest()


def get_dataset_config_dict(
    sensor_files: list[EmatSensorDataFile], dataset_config: DatasetPipelineConfig
) -> dict:
    """Generate dataset config based on the registered raw sensor files and pipeline config.

    The returned dictionary contains the preprocessing parameters, file metadata,
    and a ``sensor_files_hash`` that uniquely identifies the exact set of input
    files.  This hash ensures that different file selections (e.g. different time
    ranges) trigger a new dataset version even when preprocessing parameters are
    identical.

    Args:
        sensor_files: List of registered raw sensor files.
        dataset_config: DatasetPipelineConfig object.

    Returns:
        dict: Dataset configuration dictionary.
    """
    config = dataset_config.to_dict()

    example_file = sensor_files[0]
    config["filter_str"] = example_file.config_type
    config["file_extension"] = Path(example_file.filepath).suffix
    config["sensor_files_hash"] = compute_sensor_files_hash(sensor_files)
    return config
