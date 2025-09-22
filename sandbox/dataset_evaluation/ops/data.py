"""
functions to load data using the functions from flowanalyzer framework
"""

from pathlib import Path

import numpy as np
import pandas as pd

from flowanalyzer.data.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.file import collect_files
from flowanalyzer.data.flow.flowdata import FlowData, load_flowdata_from_file
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Jobnames


class MiscData:
    """
    Class to hold flow data of a phase.
    """

    timestamp: float
    flowrate: float

    def __init__(self, timestamps: float, values: float):
        """
        Initialize the data object with values and corresponding timestamps.

        Args:

            timestamps (float): timestamp.
            values (float): data points.
        """
        self.timestamps = timestamps
        self.values = values


def load_embeddings(data_storage: DataStorage, config: LoadEmbeddingsConfig) -> list[Embedding]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (LoadEmbeddingsConfig): The configuration for loading embeddings.
    Returns:
        list[Embedding]: The loaded embeddings.
    """
    sub_directory = Path(
        *[
            Jobnames.fingerprint_inference,
            Dirnames.embedding if config.use_full_embeddings else Dirnames.embedding_postprocessed,
        ]
    )
    print(f"Loading embeddings from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_embedding_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
    )

    embeddings = []
    for embedding_file in collected_embedding_files:
        embeddings.extend(
            load_embeddings_from_file(data_storage=data_storage, embedding_file=embedding_file)
        )
    return embeddings


def load_flowestimations(
    data_storage: DataStorage, config: LoadEmbeddingsConfig
) -> dict[str, list[FlowData]]:
    """function to load flow estimations from files.
    Args:
        data_storage (DataStorage): The data storage instance to load flowestimations from.
        config (LoadEmbeddingsConfig): The configuration for loading embeddings.
    Returns:
        dict[str, list[FlowData]]: The loaded flow estimations.
    """
    sub_directory = Path(*[Jobnames.autocalibration_inference])
    print(f"Loading flowestimations from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_flowestimation_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
    )

    flowestimation_data = load_flowdata_from_file(
        data_storage=data_storage, flowdata_file=collected_flowestimation_files[0]
    )

    for flowestimation_file in collected_flowestimation_files[1:]:
        flowdata = load_flowdata_from_file(
            data_storage=data_storage, flowdata_file=flowestimation_file
        )
        for phase in flowestimation_data.keys():
            flowestimation_data[phase].extend(flowdata[phase])

    return flowestimation_data


def load_reference_data(
    reference_storage: DataStorage, embeddings_loaded: list[Embedding], config: LoadReferencesConfig
) -> dict[str, list[FlowData]]:
    """
    Asset to load reference data

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        embeddings_loaded (list[Embedding]): The list of loaded embeddings.
        config (LoadReferencesConfig): The configuration for loading reference data.

    Returns:
        dict[str, list[FlowData]]: The loaded reference data.
    """

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    sub_directory = Path(*[Jobnames.preprocess_reference])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=reference_storage,
        sub_directory=sub_directory,
        file_pattern=config.reference_file_pattern,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
    )
    print(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[reference_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.reference_file_pattern}."
    )
    return phase_reference


def load_environment_data(
    data_storage: DataStorage,
    sub_directory: Path,
    embeddings_loaded: list[Embedding],
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """
    Asset to load reference data

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        embeddings_loaded (list[Embedding]): The list of loaded embeddings.
        config (LoadReferencesConfig): The configuration for loading reference data.

    Returns:
        dict[str, list[FlowData]]: The loaded reference data.
    """

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    environment_data = load_injection_data_from_file(
        data_storage=data_storage,
        sub_directory=sub_directory,
        file_pattern=config.reference_file_pattern,
        start_time=start_time,
        stop_time=stop_time,
    )

    temperature_data = load_temperature_data_from_file(
        data_storage=data_storage,
        sub_directory=sub_directory,
        file_pattern="OpenMeteo",
        start_time=start_time,
        stop_time=stop_time,
    )
    if temperature_data:
        environment_data["temperature"] = temperature_data

    return environment_data


def load_temperature_data_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    start_time: float,
    stop_time: float,
    sub_directory: str | Path = "",
) -> MiscData:
    """
    Load temperature data from files.

    Args:
        data_storage (DataStorage): The data storage instance to load data from.
        file_pattern (str): The file pattern to match.
        start_time (float): The start time for filtering data.
        stop_time (float): The stop time for filtering data.
        sub_directory (str | Path, optional): The subdirectory to search in.

    Returns:
        MiscData: The loaded temperature data.
    """
    temperature_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=".csv",
    )
    if temperature_files:
        temp_file = temperature_files[0]
    else:
        return None

    with data_storage.get(temp_file.filepath) as file:
        frame = pd.read_csv(file, skiprows=3)
        datetime_format = "%Y-%m-%dT%H:%M"
        frame = frame.rename(columns={"time": "time", frame.columns[1]: "temperature"})
        frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
        frame["time"] = pd.to_datetime(frame["time"], format=datetime_format, errors="coerce")
        frame.dropna(subset=["time"], inplace=True)
        frame.drop_duplicates(subset=["time"], inplace=True)
        frame["unix_timestamp"] = frame["time"].apply(lambda x: x.timestamp())
        frame.sort_values(by="unix_timestamp", inplace=True)
        timestamps = frame["unix_timestamp"].to_numpy()
        values = frame["temperature"].to_numpy()
        values = values[np.bitwise_and(timestamps >= start_time, timestamps <= stop_time)]
        timestamps = timestamps[np.bitwise_and(timestamps >= start_time, timestamps <= stop_time)]

        temperature_data = MiscData(
            timestamps=timestamps,
            values=values,
        )

    return temperature_data


def load_injection_data_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    start_time: float,
    stop_time: float,
    sub_directory: str | Path = "",
) -> dict[str, MiscData]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        start_time (float): Start time for filtering the data (unix).
        stop_time (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, FlowData]: Dictionary containing FlowData objects for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    injection_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=".csv",
    )

    injection_timestamps = {}
    injection_values = {}
    for injection_file in injection_files:
        name = injection_file.filename.split(".")[-2].split("_")[-3]
        with data_storage.get(injection_file.filepath) as file:
            data = pd.read_csv(file)
            injection_timestamps[name] = data["unix_timestamp"].to_numpy().astype(float)

            injection_values[name] = data["value"].to_numpy()

    injection_data = {}
    for name, timestamps in injection_timestamps.items():
        injection_data[name] = MiscData(
            timestamps=np.array(timestamps)[(timestamps >= start_time) & (timestamps < stop_time)],
            values=np.array(injection_values[name])[
                (timestamps >= start_time) & (timestamps < stop_time)
            ],
        )

    return injection_data
