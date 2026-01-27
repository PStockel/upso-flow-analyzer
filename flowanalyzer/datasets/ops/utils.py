"""Utility functions for dataset operations."""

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


def get_dataset_config_dict(
    sensor_files: list[EmatSensorDataFile], dataset_config: DatasetPipelineConfig
) -> dict:
    """Generate dataset config based on the registered raw sensor files and pipeline config.
    Args:
        sensor_files: List of registered raw sensor files.
        dataset_config: DatasetPipelineConfig object.
    Returns:
        dict: Dataset configuration dictionary.
    """
    dataset_config = dataset_config.to_dict()

    example_file = sensor_files[0]
    filter_str = example_file.config_type
    file_extension = Path(example_file.filepath).suffix
    dataset_config["file_extension"] = file_extension
    dataset_config["filter_str"] = filter_str
    return dataset_config
