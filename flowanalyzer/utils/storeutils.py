"""Utils fir reading and writing yaml files in data storage"""

import json
from io import BytesIO, TextIOWrapper

import yaml

from flowanalyzer.datastorage.datastoragebase import DataStorage


def store_in_yaml(output_storage: DataStorage, file_path: str, data: dict):
    """
    Saves a dictionary to a YAML file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    with BytesIO() as buffer:
        with TextIOWrapper(buffer, encoding="utf-8", write_through=True) as f:
            yaml.dump(data, f)
            f.flush()
            buffer.seek(0)
            output_storage.put(file_path, buffer)


def store_in_json(output_storage: DataStorage, file_path: str, data: dict):
    """
    Saves a dictionary to a YAML file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    with BytesIO() as buffer:
        with TextIOWrapper(buffer, encoding="utf-8", write_through=True) as f:
            json.dump(data, f)
            f.flush()
            buffer.seek(0)
            output_storage.put(file_path, buffer)


def load_from_yaml(input_storage: DataStorage, file_path: str) -> dict:
    """
    Loads a dictionary from a YAML file in the specified input storage.

    Args:
        input_storage (DataStorage): The input storage to load the YAML file from.
        file_path (str): The file path for the YAML file.

    Returns:
        dict: The data loaded from the YAML file.
    """

    if input_storage.exists(file_path):
        with input_storage.get(file_path) as f:
            return yaml.safe_load(f)
    else:
        return {}


def load_from_json(input_storage: DataStorage, file_path: str) -> dict:
    """
    Loads a dictionary from a JSON file in the specified input storage.

    Args:
        input_storage (DataStorage): The input storage to load the JSON file from.
        file_path (str): The file path for the JSON file.

    Returns:
        dict: The data loaded from the JSON file.
    """

    if input_storage.exists(file_path):
        with input_storage.get(file_path) as f:
            return json.load(f)
    else:
        return []
