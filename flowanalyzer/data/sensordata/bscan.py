"""Module for BScan for EMAT sensor data and its utility functions."""

import io
import json
from abc import ABC
from logging import Logger
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch

from flowanalyzer.data.sensordata.file import EmatSensorDataFile, UnknownStateError
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.schema import Measurements


class BScan(ABC):
    """Class representing a superloop in the EMAT sensor data."""

    timestamp: float
    ascan_sampling_time: float
    scan_data: np.ndarray
    source_file: EmatSensorDataFile
    measurement_names: list[str]

    def __init__(
        self,
        timestamp: float,
        scan_data: np.ndarray,
        ascan_sampling_time: float,
        source_file: EmatSensorDataFile,
        measurement_names: list[str] = [],
    ):
        """
        Initialize a BScan instance.

        Args:
            timestamp: Timestamp of the BScan in seconds
            scan_data: Scan data of the BScan
            ascan_sampling_time: Sampling time of the ascans in seconds
            source_file: DataFile object of data source
            measurement_names: List of measurement names
        """

        self.timestamp = timestamp
        self.scan_data = scan_data
        self.ascan_sampling_time = ascan_sampling_time
        self.source_file = source_file
        self.measurement_names = measurement_names

    def __len__(self):
        """Get the number of ascans in the BScan."""
        return self.scan_data.shape[1]


def get_bscan_tensor(sensor_data: list[BScan]) -> torch.Tensor:
    """
    Convert a list of BScan objects to a PyTorch tensor.

    Args:
        sensor_data: List of BScan objects.

    Returns:
        torch.Tensor: Tensor of shape (num_bscans, num_measurements, len_bscan, num_samples).
    """
    bscan_data = np.array([bscan.scan_data for bscan in sensor_data])
    return torch.from_numpy(bscan_data).float()


def get_bscans_in_time(bscans: list[BScan], start_time: int, end_time: int | None) -> list[BScan]:
    """
    Get the BScan objects from a given time range. If end_time is None, it will return all BScans
    form start_time to the end of the list.

    Args:
        bscans (list[BScan]): List of BScan objects
        start_time (int): Start time in seconds
        end_time (int | None): End time in seconds
            If None, it will return all BScans from start_time to the end

    Returns:
        list[BScan]: List of BScan objects within the specified time range
    """
    if end_time:
        bscans_in_file = [bscan for bscan in bscans if start_time <= bscan.timestamp < end_time]
    else:
        bscans_in_file = [bscan for bscan in bscans if start_time <= bscan.timestamp]
    return bscans_in_file


def save_bscans_to_hdf5(
    data_storage: DataStorage,
    logger: Logger,
    bscans: list[BScan],
    sensor_files: list[EmatSensorDataFile],
    subdir: Optional[str | Path] = "",
):
    """
    Save list of BScan objects to an HDF5 file.

    Args:
        logger: Logger instance for warnings and infos
        bscans: List of BScan objects to save
        sensor_files: List of the HDF5 files to save the BScans to
    """

    for sensor_file_idx, sensor_file in enumerate(sensor_files):
        bscans_in_file = [
            bscan for bscan in bscans if bscan.source_file.filename == sensor_file.filename
        ]

        filepath = Path(subdir, Dirnames.iq_cleaned, sensor_file.filename)
        with io.BytesIO() as buffer:
            with h5py.File(buffer, "w") as file:
                data_group_in_hdf5 = file.create_group("data")

                for i, bscan in enumerate(bscans_in_file):
                    group_name = f"bscan_{i:03d}"
                    group = data_group_in_hdf5.create_group(group_name)
                    group.attrs["timestamp"] = bscan.timestamp
                    group.attrs["ascan_sampling_time"] = bscan.ascan_sampling_time
                    group.create_dataset("data", data=bscan.scan_data)
                    group.create_dataset(
                        "measurement_names", data=np.array(bscan.measurement_names, dtype="S")
                    )
            buffer.seek(0)
            data_storage.mkdir(filepath.parent, exist_ok=True)
            data_storage.put(filepath, buffer)

        logger.info(f"Saving {len(bscans_in_file)} BScan objects to {filepath}")


def load_bscans_from_file_list(
    sensor_files: list[EmatSensorDataFile],
    data_storage: DataStorage,
    measurements_to_load: list[str],
) -> list[BScan]:
    """
    Load bscans from the sensor HDF5 file.

    Args:
        sensor_files: List of files to be loaded
        data_storage: DataStorage object to access the files
        measurements_to_load: List of measurement indices that are loaded

    Returns:
        list[BScan]: list of BScan objects.
    """

    bscans_loaded = []

    for sensor_file in sensor_files:
        loaded_bscans = load_bscans_from_hdf5(
            sensor_file=sensor_file,
            data_storage=data_storage,
            measurements_to_load=measurements_to_load,
        )

        bscans_loaded.extend(loaded_bscans)

    return bscans_loaded


def get_timeslot_list(sensor_file: h5py._hl.files.File) -> list[dict]:
    """
    Get the list timeslots from an EMAT sensor data file.

    Args:
        sensor_file: HDF5 file containing the EMAT sensor data.

    Returns:
        list[dict]: List of timeslot dictionaries
    """

    mpf_config_bytes = sensor_file["meta"]["config"]["mpf_measurement"][()]

    if isinstance(mpf_config_bytes, bytes):
        mpf_config_bytes = mpf_config_bytes.decode("utf-8")

    measurement_config_dict = json.loads(mpf_config_bytes)

    timeslot_list = measurement_config_dict["StateList"][0]["TimeslotList"]

    return timeslot_list


def get_sampling_time(sensor_file: h5py._hl.files.File) -> float:
    """
    Get the total sampling time of the ascans in the EMAT sensor data file.

    Args:
        sensor_file: HDF5 file containing the EMAT sensor data.

    Returns:
        float: Total sampling time in seconds.
    """

    timeslots = get_timeslot_list(sensor_file)

    sampling_time = sum([timeslot["Duration"] for timeslot in timeslots])

    return sampling_time


def load_bscans_from_hdf5(
    sensor_file: EmatSensorDataFile,
    data_storage: DataStorage,
    measurements_to_load: list[str],
) -> list[BScan]:
    """
    Load bscans from sensor_file (hdf5). Multiple bscan per sensor_file are possible.

    Args:
        sensor_file: EmatSensorDataFile object containing the file path to the HDF5 file.
        data_storage: DataStorage object to access the files.
        measurements_to_load: List of measurement names to beloaded

    Returns:
        list[BScan]: List of BScan objects.
    """

    if sensor_file.filepath.suffix not in [".hdf5", ".hdf5.keep"]:
        raise ValueError(
            f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath.suffix}."
        )

    indices_to_load = Measurements().get_index_from_names(measurements_to_load)

    with data_storage.get(sensor_file.filepath) as file:
        with h5py.File(file, "r") as iq_file:
            state_data = iq_file["state_data"]

            if len(iq_file["meta"]["states"]) > 1:
                raise UnknownStateError(state_cnt=len(iq_file["meta"]["states"]))

            bscans: list[BScan] = []

            ascan_sampling_time = get_sampling_time(sensor_file=iq_file)

            for state_idx, state_name in enumerate(state_data.keys()):
                current_state_data = state_data[state_name]

                current_scan_data = (
                    current_state_data[()].view(dtype=">i2").astype(dtype=float).view(dtype=complex)
                )

                current_scan_data = current_scan_data[indices_to_load]

                current_timestamp = current_state_data.attrs["timestamp"]

                current_bscan = BScan(
                    timestamp=current_timestamp,
                    scan_data=current_scan_data,
                    ascan_sampling_time=ascan_sampling_time,
                    source_file=sensor_file,
                    measurement_names=measurements_to_load,
                )

                bscans.append(current_bscan)

    return bscans
