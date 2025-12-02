"""Utils for reading and writing yaml files in data storage"""

import json
from io import TextIOWrapper
from pathlib import Path

import numpy as np
import yaml

from flowanalyzer.datastorage.datastoragebase import DataStorage


def store_in_yaml(output_storage: DataStorage, file_path: str | Path, data: dict):
    """
    Saves a dictionary to a YAML file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    with output_storage.open_write_stream(file_path) as file:
        text_wrapper = TextIOWrapper(file, encoding="utf-8", write_through=True)
        yaml.dump(data, text_wrapper)
        text_wrapper.flush()


def store_in_json(output_storage: DataStorage, file_path: str | Path, data: dict):
    """
    Saves a dictionary to a JSON file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    with output_storage.open_write_stream(file_path) as file:
        text_wrapper = TextIOWrapper(file, encoding="utf-8", write_through=True)
        json.dump(data, text_wrapper)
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
