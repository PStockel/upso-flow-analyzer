"""Utils for reading and writing yaml files in data storage"""

import json
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from flowanalyzer.datastorage.datastoragebase import DataStorage


def _convert_numpy_types(data: Any) -> Any:  # noqa: PLR0911
    """Recursively convert numpy types to native Python types for serialization.

    Args:
        data: Data structure potentially containing numpy types.

    Returns:
        Data structure with numpy types converted to native Python types.

    Note:
        Special float values (NaN, Inf, -Inf) are converted to strings for JSON compatibility.
    """
    if isinstance(data, np.integer):
        return int(data)
    if isinstance(data, np.floating):
        val = float(data)
        # Handle NaN/Inf for JSON compatibility
        if not np.isfinite(val):
            return str(val)
        return val
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, np.bool_):
        return bool(data)
    if isinstance(data, (np.complexfloating, complex)):
        return {"real": float(data.real), "imag": float(data.imag)}
    if isinstance(data, dict):
        return {key: _convert_numpy_types(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_convert_numpy_types(item) for item in data]
    return data


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types."""

    def default(self, obj) -> Any:
        """Convert numpy types to native Python types.

        Args:
            obj: Object to encode.

        Returns:
            JSON-serializable representation of obj.
        """
        converted = _convert_numpy_types(obj)
        if converted is not obj:
            return converted
        return super().default(obj)


def store_in_yaml(output_storage: DataStorage, file_path: str | Path, data: dict):
    """
    Saves a dictionary to a YAML file in the specified output storage.

    Handles numpy types (float32, int64, etc.) by converting to native Python types.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    converted_data = _convert_numpy_types(data)
    with output_storage.open_write_stream(file_path) as file:
        text_wrapper = TextIOWrapper(file, encoding="utf-8", write_through=True)
        yaml.dump(converted_data, text_wrapper)
        text_wrapper.flush()


def store_in_json(
    output_storage: DataStorage, file_path: str | Path, data: dict, indent: int | None = None
):
    """Save dictionary to JSON file in output storage.

    Handles numpy types (float32, int64, etc.) by converting to native Python types.

    Args:
        output_storage: The output storage to save the JSON file.
        file_path: The file path for the JSON file.
        data: The data to save in the JSON file.
        indent: The indentation level for pretty-printing the JSON file (default: None).
    """
    with output_storage.open_write_stream(file_path) as file:
        text_wrapper = TextIOWrapper(file, encoding="utf-8", write_through=True)
        json.dump(data, text_wrapper, cls=NumpyJSONEncoder, indent=indent)
        text_wrapper.flush()


def save_numpy(output_storage: DataStorage, file_path: str | Path, data: dict):
    """
    Saves a dictionary to a Numpy file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the Numpy file.
        file_path (str): The file path for the Numpy file.
        data (dict): The data to save in the Numpy file.
    """

    with output_storage.open_write_stream(file_path) as file:
        np.save(file, data, allow_pickle=True)


def load_from_yaml(input_storage: DataStorage, file_path: str | Path) -> dict:
    """
    Loads a dictionary from a YAML file in the specified input storage.

    Args:
        input_storage (DataStorage): The input storage to load the YAML file from.
        file_path (str): The file path for the YAML file.

    Returns:
        dict: The data loaded from the YAML file.
    """

    with input_storage.get(file_path) as file:
        return yaml.safe_load(file)


def load_from_json(input_storage: DataStorage, file_path: str | Path) -> dict:
    """
    Loads a dictionary from a JSON file in the specified input storage.

    Args:
        input_storage (DataStorage): The input storage to load the JSON file from.
        file_path (str): The file path for the JSON file.

    Returns:
        dict: The data loaded from the JSON file.
    """

    with input_storage.get(file_path) as file:
        return json.load(file)


def ts_to_str(t_unix: float) -> str:
    """
    Convert unix timestamp in seconds to 'YYYYMMDD_HHMMSS_mmm' format,
    e.g., 20250101_123456_123).

    Args:
        ts_seconds: Unix timestamp
    """

    seconds = int(t_unix)
    milliseconds = round((t_unix - seconds) * 1000) % 1000

    dt = datetime.fromtimestamp(seconds, tz=UTC)

    return f"{dt:%Y%m%d_%H%M%S}_{milliseconds:03d}"
