"""Utility functions for saving and retrieving configuration objects related to data
processing routines."""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from dagster import Config

from flowanalyzer.autocalibration.ops.normalization_embedding import (
    EmbeddingNormalizationParameters,
)
from flowanalyzer.autocalibration.ops.normalization_flow import FlowNormalizationParameters
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.ops.preprocessing import EmbeddingPreprocessionParameters
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.postprocessing import EmbeddingPostprocessionParameters
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.mlflowutils import get_run_artifact_storage
from flowanalyzer.utils.storeutils import save_numpy, store_in_json, store_in_yaml


def get_config_path(config: Config | type[Config], subdir: str | Path = "") -> Path:
    """
    Get the absolute path to a config file.

    Args:
        config: Config object to get the path for.
        subdir: Subdirectory where the config file should be located.

    Returns:
        Path: The absolute path of the config file.
    """
    config_name = config.__name__ if isinstance(config, type) else config.__class__.__name__
    if "cleaning" in config_name.lower():
        return Path(*[subdir, Dirnames.routines, Filenames.cleaning_routine])
    if "sampling" in config_name.lower():
        return Path(*[subdir, Dirnames.routines, Filenames.sampling_routine])
    if "loadmeasurements" in config_name.lower():
        return Path(*[subdir, Dirnames.routines, Filenames.loading_routine])
    if "loadembeddings" in config_name.lower():
        return Path(*[subdir, Dirnames.routines, Filenames.load_embedding_routine])
    if "aggregation" in config_name.lower():
        return Path(*[subdir, Dirnames.routines, Filenames.aggregation_routine])
    raise ValueError(f"Unknown config type: {config_name}")


# SAVE CONFIG/PARAMS FUNCTIONS
def save_standard_config(
    config: Config | dict,
    file_path: Path,
    data_storage: DataStorage,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Save a standard config object to a specified file path in the given data storage.

    Args:
        config (Config): Configuration object to save.
        file_path (Path): The file path where the config should be saved.
        data_storage: The data storage backend to use for saving the config.
        logger (logging.Logger): A logger object to use for logging messages.
    """
    if not data_storage:
        raise ValueError("data_storage must be provided.")

    config_dict = config.__dict__ if isinstance(config, Config) else config

    if file_path.suffix not in {".json", ".yaml", ".npy"}:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    save_functions = {".json": store_in_json, ".yaml": store_in_yaml, ".npy": save_numpy}

    # Select and execute the appropriate save function
    save_func = save_functions[file_path.suffix]
    logger.info(f"Saving config to {file_path} of current MLFlow run.")

    save_func(output_storage=data_storage, file_path=file_path, data=config_dict)

    if logger:
        logger.info(f"{config.__class__.__name__} saved to: {file_path}")


def save_config_to_run(
    config: Config,
    run_id: str,
    subdir: str | Path = "",
    logger: Optional[logging.Logger] = None,
):
    """
    Logs the config parameters to artifact of the MLFlow run.

    Args:
        config (Config): Configuration object to save
        run_id (str): The MLFlow run ID to log the routine under.
        subdir (str | Path): Subdirectory where the config file should be located.
        logger (logging.Logger): A logger object to use for logging messages.
    """
    if run_id is None:
        raise ValueError("'run_id' must be provided for saving artifacts to run.")
    config_path = get_config_path(config=config, subdir=subdir)
    data_storage = get_run_artifact_storage(run_id=run_id)
    save_standard_config(
        config=config,
        file_path=config_path,
        data_storage=data_storage,
        logger=logger,
    )


def save_parameter_to_run(
    parameter: NormalizationParameters
    | EmbeddingPostprocessionParameters
    | EmbeddingNormalizationParameters
    | EmbeddingPreprocessionParameters
    | OutlierDetectionModel
    | FlowNormalizationParameters,
    run_id: str,
    subdir: str = "",
    logger: Optional[logging.Logger] = None,
):
    """
    Logs the parameter object to artifact of the MLFlow run.

    Args:
        parameter: Parameters object to save (EmbeddingNormalizationParameters,
            NormalizationParameters or EmbeddingPostprocessionParameters).
        run_id: The MLFlow run ID to log the routine under.
        subdir: Subdirectory where the parameter file should be located.
        logger: A logger object to use for logging messages.
    """
    if run_id is None:
        raise ValueError("'run_id' must be provided for saving artifacts to run.")
    data_storage = get_run_artifact_storage(run_id=run_id)
    file_path = parameter.get_file_path(subdir=subdir)
    with data_storage.open_write_stream(file_path) as file:
        np.save(file, parameter.as_dict(), allow_pickle=True)
    if logger:
        logger.info(f"{parameter.__class__.__name__} saved to: {file_path}")


# LOAD CONFIG/PARAMS FUNCTIONS
def load_standard_config(
    config_class: type[Config],
    file_path: Path,
    data_storage: DataStorage,
    logger: Optional[logging.Logger] = None,
) -> Config:
    """
    Load the routine from MLFlow artifact file.

    Args:
        config_class: The configuration class to instantiate.
        file_path: The file path where the config is saved.
        data_storage: The data storage backend to use for saving the parameters.
        logger: A logger object to use for logging messages.
    """
    if logger:
        logger.info(f"Load {config_class.__class__.__name__} from: {file_path}")
    if file_path.suffix == ".npy":
        with data_storage.get(file_path) as file:
            attribute_dict = np.load(file, allow_pickle=True)
            return config_class(**attribute_dict)
    elif file_path.suffix == ".json":
        with data_storage.get(file_path) as file:
            attribute_dict = json.load(file)
            return config_class(**attribute_dict)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def load_config_from_run(
    config_class: type[Config],
    run_id: str,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
) -> Config:
    """
    Load the config parameters from artifact of the MLFlow run.

    Args:
        config_class: The configuration class to instantiate.
        run_id (str): The MLFlow run ID to log the routine under.
        subdir (str | Path): Subdirectory where the config file should be located.
        logger (logging.Logger): A logger object to use for logging messages.

    Returns:
        An instance of the specified config_class loaded from the MLFlow run artifacts.
    """

    data_storage = get_run_artifact_storage(run_id=run_id)
    config_path = get_config_path(config=config_class, subdir=subdir)
    return load_standard_config(
        config_class=config_class,
        file_path=config_path,
        data_storage=data_storage,
        logger=logger,
    )


def load_parameters(
    parameters_class: type[
        NormalizationParameters
        | EmbeddingPostprocessionParameters
        | EmbeddingNormalizationParameters
        | FlowNormalizationParameters
        | OutlierDetectionModel
        | EmbeddingPreprocessionParameters
    ],
    data_storage: DataStorage,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
) -> (
    NormalizationParameters
    | EmbeddingPostprocessionParameters
    | EmbeddingNormalizationParameters
    | FlowNormalizationParameters
    | OutlierDetectionModel
    | EmbeddingPreprocessionParameters
):
    """
    Load the parameter object from a specified file path in the given data storage.

    Args:
        parameters_class: The parameter class to instantiate (NormalizationParameters,
            EmbeddingPostprocessionParameters or EmbeddingNormalizationParameters).
        subdir: Subdirectory where the parameter file are located.
        data_storage: The data storage backend to use for saving the parameters.
        logger: A logger object to use for logging messages.

    Returns:
        An instance of the specified parameters_class loaded from the data storage.
    """
    file_path = parameters_class.get_file_path(subdir=subdir)
    with data_storage.get(file_path) as data:
        loaded_data = np.load(data, allow_pickle=True).item()
    log_msg = f"{parameters_class.__class__.__name__} loaded from: {file_path}"
    logger.info(log_msg) if logger else print(log_msg)
    if isinstance(loaded_data, dict):
        return parameters_class(**loaded_data)
    if isinstance(loaded_data, parameters_class):
        return loaded_data
    raise ValueError(
        f"Loaded data type {type(loaded_data)} does not match expected "
        f"type {parameters_class} or dict.",
    )


def load_parameters_from_run(
    parameters_class: type[
        NormalizationParameters
        | EmbeddingPostprocessionParameters
        | EmbeddingNormalizationParameters
        | FlowNormalizationParameters
        | OutlierDetectionModel
        | EmbeddingPreprocessionParameters
    ],
    run_id: str,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
) -> (
    NormalizationParameters
    | EmbeddingPostprocessionParameters
    | EmbeddingNormalizationParameters
    | FlowNormalizationParameters
    | OutlierDetectionModel
    | EmbeddingPreprocessionParameters
):
    """
    Load the parameter object from artifact of the MLFlow run.

    Args:
        parameters_class: The parameter class to instantiate (NormalizationParameters or
            EmbeddingPostprocessionParameters).
        run_id: The MLFlow run ID to load the parameters from.
        subdir: Subdirectory where the parameter file is located.
        logger: A logger object to use for logging messages.

    Returns:
        An instance of the specified parameters_class loaded from the MLFlow run artifacts.
    """
    data_storage = get_run_artifact_storage(run_id=run_id)
    try:
        return load_parameters(
            parameters_class=parameters_class,
            data_storage=data_storage,
            subdir=subdir,
            logger=logger,
        )
    except FileNotFoundError as e:
        error_msg = f"Failed to load {parameters_class.__name__} from MLFlow run {run_id}: {e}"
        if logger:
            logger.error(error_msg)
        raise FileNotFoundError(error_msg) from e
