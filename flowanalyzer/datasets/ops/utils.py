"""Utility functions for dataset operations."""

from pathlib import Path

from flowanalyzer.backbone.configs import DatasetPipelineConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile


def get_sampling_factor(number_of_files: int) -> float:
    """Calculate the sampling factor based on the number of registered sensor files and the
    maximum number of measurements that can be processed (dependent on machine but currently set to
    2 hours).
    Args:
        number_of_files: Number of registered sensor files.
    Returns:
        Sampling factor between 0 and 1.
    """
    # 2 hours of data = 2 * 3600 seconds
    # 1 measurement every 66 seconds = 2 * 3600 / 66
    max_meas_num = 2.0 * 3600 / 66
    meas_num = number_of_files * 10
    sampling_factor = min(1.0, max_meas_num / meas_num)
    return sampling_factor


def get_dataset_config(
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
