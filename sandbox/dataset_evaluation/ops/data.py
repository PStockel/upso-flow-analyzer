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
    EmatSensorFilesConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flow.flowdata import FlowData, load_flowdata_from_file
from flowanalyzer.data.flow.process_data import load_cleaned_gaslift_from_file
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.data.temperature.openmeteo_temperature import fetch_temperature_data_from_api
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.data.flow.feature import Feature, load_features_for_embedding_file
from flowanalyzer.reference.core.schema import PHASE_LIST
from flowanalyzer.utils.filenames import Dirnames, Jobnames


class MiscData:
    """
    Class to hold flow data of a phase.
    """

    timestamps: np.ndarray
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
    data_storage: DataStorage, config: EmatSensorFilesConfig
) -> list[Embedding]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (EmatSensorFilesConfig): The configuration for loading embeddings.
    Returns:
        list[Embedding]: The loaded embeddings.
    """
    sub_directory = Path(
        *[
            Jobnames.fingerprint_inference,
            Dirnames.embedding,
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


def load_temperature_data(
    start_time: int,
    stop_time: int,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """Load temperature data from the Open-Meteo archive API.

    Args:
        start_time (int): Start time in unix timestamp.
        stop_time (int): Stop time in unix timestamp.
        latitude (float): Latitude of the location.
        longitude (float): Longitude of the location.
        logger (Logger | None, optional): Logger for logging messages. Defaults to None.
    Returns:
        pd.DataFrame: DataFrame containing the temperature data
    """

    frame = fetch_temperature_data_from_api(
        start_time=start_time,
        stop_time=stop_time,
        latitude=latitude,
        longitude=longitude,
    )
    temperature_data = MiscData(
        timestamps=frame["unix_timestamp"].to_numpy(),
        values=frame["temperature"].to_numpy(),
    )
    return temperature_data


def load_bscan_timestamps(
    data_storage: DataStorage, config: EmatSensorFilesConfig
) -> list[Embedding]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (EmatSensorFilesConfig): The configuration for loading embeddings.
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
        with sensor_file.get() as file:
            with h5py.File(file, "r") as iq_file:
                state_data = iq_file["state_data"]

                for state_idx, state_name in enumerate(state_data.keys()):
                    current_state_data = state_data[state_name]

                    current_timestamp = current_state_data.attrs["timestamp"]

                    bscan_timestamps.append(current_timestamp)

    print(f"Loaded {len(bscan_timestamps)} bscan timestamps from files.")

    return bscan_timestamps


def load_embeddings(data_storage: DataStorage, config: EmatSensorFilesConfig) -> list[Embedding]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (EmatSensorFilesConfig): The configuration for loading embeddings.
    Returns:
        list[Embedding]: The loaded embeddings.
    """
    sub_directory = Path(
        *[
            Jobnames.fingerprint_inference,
            Dirnames.embedding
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
        embeddings.extend(load_embeddings_from_file(embedding_file=embedding_file))
    return embeddings


def load_features(data_storage: DataStorage, 
                  config: EmatSensorFilesConfig,
                  feature_selection: list[str],
                  sub_directory: Path|str) -> list[Feature]:
    """function to load embeddings from files.
    Args:
        data_storage (DataStorage): The data storage instance to load embeddings from.
        config (EmatSensorFilesConfig): The configuration for loading embeddings.
        feature_selection (list[str]): List of feature names to load.
        sub_directory (Path|str): Subdirectory to load features from.
    Returns:
        list[Feature]: The loaded features.
    """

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
            load_features_for_embedding_file(data_storage=data_storage, 
                                             embedding_file=feature_file,
                                             feature_selection=feature_selection,)
        )
    return features


def load_flowestimations(
    data_storage: DataStorage, config: EmatSensorFilesConfig, phase_list: list[str] = PHASE_LIST
) -> dict[str, list[FlowData]]:
    """function to load flow estimations from files.
    Args:
        data_storage (DataStorage): The data storage instance to load flowestimations from.
        config (LoadEmbeddingsConfig): The configuration for loading embeddings.
    Returns:
        dict[str, list[FlowData]]: The loaded flow estimations.
    """
    sub_directory = Path(*[Jobnames.autocalibration_inference, Dirnames.flows])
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
    for idx,file in enumerate(collected_flowestimation_files):
        if idx % 1000 == 0:
            print(f"Loading file {idx+1} of {len(collected_flowestimation_files)} files")
        phase = file.filename.split("_", 1)[0]
        if phase in phase_list:
            flowestimation_data[phase].extend(
                load_flowdata_from_file(data_storage=data_storage, flowdata_file=file)
            )

    return flowestimation_data



def load_csv_data(storage: DataStorage) -> dict:
    """
    Load data from csv files in the given storage and return it as a dictionary.
    Args:
        storage (DataStorage): The data storage instance to load data from.
    Returns:
        dict: A dictionary containing the loaded data.
    """

    with storage.get("well_changes.csv") as file:
        df = pd.read_csv(file)
    data = {col: df[col].to_numpy() for col in df.columns}
    well_change_timestamps = data["well_change_timestamps"]


    with storage.get("full_estimation_data.csv") as file:
        df = pd.read_csv(file)
    flow_estimations = {col: df[col].to_numpy() for col in df.columns}
    timestamps = flow_estimations["timestamps"]    
    well_change_idxs = [np.where(abs(timestamps - ts) < 60)[0] for ts in well_change_timestamps]
    well_change_idxs = [idx[0] for idx in well_change_idxs if len(idx) > 0]
    segments_ids = np.zeros(timestamps.shape, dtype=int)
    segments_ids[well_change_idxs] = 1
    segments_ids = np.cumsum(segments_ids)
    flow_estimations = {col.split("_")[-1]: [FlowData(phase_name=col.split("_")[-1], 
                                                      segment=segments_ids[i],
                                                      timestamp=ts, 
                                                      flowrate=flow_estimations[col][i]) 
                                                      for i, ts in enumerate(timestamps)]
                        for col in flow_estimations.keys() if col != "timestamps"}
    

    with storage.get("full_reference_data.csv") as file:
        df = pd.read_csv(file)
    flowreference = {col: df[col].to_numpy() for col in df.columns}
    timestamps = flowreference["timestamps"]
    
    well_change_idxs = [np.where(abs(timestamps - ts) < 60)[0] for ts in well_change_timestamps]
    well_change_idxs = [idx[0] for idx in well_change_idxs if len(idx) > 0]
    segments_ids = np.zeros_like(timestamps)
    segments_ids[well_change_idxs] = 1
    segments_ids = np.cumsum(segments_ids)
    flow_reference = {col.split("_")[-1]: [FlowData(phase_name=col.split("_")[-1], 
                                                    segment=segments_ids[i],
                                                    timestamp=ts, 
                                                    flowrate=flowreference[col][i]) 
                                                    for i, ts in enumerate(timestamps)]
                    for col in flowreference.keys() if col != "timestamps"}
    
    return flow_estimations, flow_reference


def load_reference_data(
    reference_storage: DataStorage,
    start_time: float,
    stop_time: float,
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """
    Function to load reference data

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        start_time (float): The start time for loading reference data.
        stop_time (float): The stop time for loading reference data.
        config (LoadReferencesConfig): The configuration for loading reference data.

    Returns:
        dict[str, list[FlowData]]: The loaded reference data.
    """

    directory = Path(*[ Dirnames.cleaned_reference])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=reference_storage,
        sub_directory=directory,
        file_pattern=config.filter_str,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        file_extension=config.file_extension,
    )
    print(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[reference_storage.base_path, directory])!s} "
        f"with file pattern {config.filter_str!r}."
    )

    if config.well_id:
        phase_reference = {
            phase: [ref for ref in refs if ref.well_id == config.well_id]
            for phase, refs in phase_reference.items()
        }
        print(
            f"Filtered reference data for well_id {config.well_id!r}. "
            f"Remaining reference data count: {sum(len(refs) for refs in phase_reference.values())}."
        )
    return phase_reference


def load_environment_data(   
    data_storage: DataStorage,
    sub_directory: Path,
    embeddings_loaded: list[Embedding],
    config: LoadReferencesConfig,
    latitude: float,
    longitude: float,
) -> dict[str, list[FlowData]]:
    """
    Function to load environment data

    Args:
        data_storage (DataStorage): The data storage instance to load environment data from.
        sub_directory (Path): The subdirectory to load the data from.
        embeddings_loaded (list[Embedding]): The list of loaded embeddings.
        config (LoadReferencesConfig): The configuration for loading reference data.
        latitude (float): The latitude for temperature data retrieval.
        longitude (float): The longitude for temperature data retrieval.

    Returns:
        dict[str, list[FlowData]]: The loaded reference data.
    """

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    environment_data = load_cleaned_gaslift_from_file(
        data_storage=data_storage,
        sub_directory=sub_directory,
        file_pattern=config.filter_str,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        file_extension=config.file_extension,
    )
    for key in environment_data.keys():
        environment_data[key] = MiscData(
            timestamps=np.array(environment_data[key][0]),
            values=np.array(environment_data[key][1]),
        )
    environment_data["temperature"] = load_temperature_data(
        start_time=start_time,
        stop_time=stop_time,
        latitude=latitude,
        longitude=longitude,
    )

    return environment_data
