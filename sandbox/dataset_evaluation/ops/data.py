"""
functions to load data using the functions from flowanalyzer framework
"""

import io
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from flowanalyzer.data.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.file import collect_files
from flowanalyzer.data.flow.flowdata import FlowData, load_flowdata_from_file
from flowanalyzer.data.flow.gaslift import load_cleaned_gaslift_from_file
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.feature import Feature, load_features_from_file
from flowanalyzer.utils.filenames import Dirnames, Jobnames


class MiscData:
    """
    Class to hold flow data of a phase.
    """

    timestamp: np.ndarray
    values: np.ndarray

    def __init__(self, timestamps: np.ndarray, values: np.ndarray):
        """
        Initialize the data object with values and corresponding timestamps.

        Args:

            timestamps (float): timestamp.
            values (float): data points.
        """
        self.timestamps = timestamps
        self.values = values


def save_misc_to_hdf5(
    data_storage: DataStorage,
    filename: str,
    misc_data: MiscData,
):
    """
    Save the misc data object to a hdf5 file.

    Args:
        data_storage (DataStorage): The data storage instance to save the data to.
        filename (str): The name of the file to save the data to.
        misc_data (MiscData): The misc data object to save.
    """
    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as file:
            file.create_dataset("timestamps", data=misc_data.timestamps)
            file.create_dataset("values", data=misc_data.values)

        buffer.seek(0)
        data_storage.put(filename, buffer)


def load_embedding_timestamps(
    data_storage: DataStorage, config: LoadEmbeddingsConfig
) -> list[Embedding]:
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
            Dirnames.embedding_postprocessed,
        ]
    )
    print(f"Loading embeddings timestamps from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_embedding_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
    )

    embedding_timestamps = []
    for embedding_file in collected_embedding_files:
        with data_storage.get(embedding_file.filepath) as file:
            with h5py.File(file, "r") as hdf5_file:
                data_group_in_hdf5 = hdf5_file["data"]
                for group_name in data_group_in_hdf5.keys():
                    group = data_group_in_hdf5[group_name]
                    timestamp = group.attrs["timestamp"]
                    embedding_timestamps.append(timestamp)

    print(f"Loaded {len(embedding_timestamps)} embeddings timestamps from files.")
    return embedding_timestamps


def load_bscan_timestamps(
    data_storage: DataStorage, config: LoadEmbeddingsConfig
) -> list[Embedding]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (LoadEmbeddingsConfig): The configuration for loading embeddings.
    Returns:
        list[Embedding]: The loaded embeddings.
    """

    collected_sensor_files = collect_sensor_files(
        data_storage=data_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
    )

    print(f"Loading bscan timestamps from {Path(*[data_storage.base_path])!s}")

    bscan_timestamps = []
    for sensor_file in collected_sensor_files:
        with data_storage.get(sensor_file.filepath) as file:
            with h5py.File(file, "r") as iq_file:
                state_data = iq_file["state_data"]

                for state_idx, state_name in enumerate(state_data.keys()):
                    current_state_data = state_data[state_name]

                    current_timestamp = current_state_data.attrs["timestamp"]

                    bscan_timestamps.append(current_timestamp)

    print(f"Loaded {len(bscan_timestamps)} bscan timestamps from files.")

    return bscan_timestamps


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


def load_features(data_storage: DataStorage, config: LoadEmbeddingsConfig) -> list[Feature]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (LoadEmbeddingsConfig): The configuration for loading embeddings.
    Returns:
        list[Feature]: The loaded features.
    """
    sub_directory = Path(
        *[
            Jobnames.feature_extraction,
        ]
    )
    print(f"Loading features from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_feature_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
    )

    features = []
    for feature_file in collected_feature_files:
        features.extend(
            load_features_from_file(data_storage=data_storage, feature_file=feature_file)
        )
    return features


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
        file_extension=".parquet",
    )

    flowestimation_data = defaultdict(list)
    for file in collected_flowestimation_files:
        phase = file.filename.split("_", 1)[0]
        flowestimation_data[phase].extend(
            load_flowdata_from_file(data_storage=data_storage, flowdata_file=file)
        )

    return flowestimation_data


def load_reference_data(
    reference_storage: DataStorage,
    start_time: float,
    stop_time: float,
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """
    Asset to load reference data

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        start_time (float): The start time for loading reference data.
        stop_time (float): The stop time for loading reference data.
        config (LoadReferencesConfig): The configuration for loading reference data.

    Returns:
        dict[str, list[FlowData]]: The loaded reference data.
    """

    sub_directory = Path(*[Jobnames.preprocess_reference])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=reference_storage,
        sub_directory=sub_directory,
        file_pattern=config.filter_str,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
    )
    print(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[reference_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.filter_str!r}."
    )
    return phase_reference


def load_gaslift_data(
    reference_storage: DataStorage,
    start_time: float,
    stop_time: float,
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """
    Asset to load gaslift data

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        start_time (float): The start time for loading reference data.
        stop_time (float): The stop time for loading reference data.
        config (LoadReferencesConfig): The configuration for loading reference data.

    Returns:
        dict[str, list[FlowData]]: The loaded gaslift data.
    """
    sub_directory = Path(*[Jobnames.preprocess_gaslift])

    gaslift_data = load_cleaned_gaslift_from_file(
        data_storage=reference_storage,
        sub_directory=sub_directory,
        file_pattern=config.filter_str,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        file_extension=config.file_extension,
    )
    print(
        f"Loaded {len(gaslift_data)} gaslift data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[reference_storage.base_path])!s} "
        f"with file pattern {config.filter_str!r}."
    )
    return gaslift_data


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
        file_pattern=config.filter_str,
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
