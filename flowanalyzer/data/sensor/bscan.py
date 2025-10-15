"""Module for BScan for EMAT sensor data and its utility functions."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch

from flowanalyzer.data.sensor.file import EmatSensorDataFile, UnknownStateError
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.schema import Measurements


@dataclass
class BScan:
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

    def to_dict(self) -> dict:
        """Convert the BScan instance to a dictionary."""
        return {
            "timestamp": self.timestamp,
            "ascan_sampling_time": self.ascan_sampling_time,
            "filepath": str(self.source_file.filepath) if self.source_file else None,
            "storage_base_path": str(self.source_file.storage.base_path)
            if self.source_file
            else None,
            "filename": self.source_file.filename if self.source_file else None,
            "measurement_names": self.measurement_names,
        }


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


# TODO: I think here is a proper load method of the BScan list missing. This has to be
# improved if reloading of stored BScan lists gets more important
def save_bscans_to_hdf5(
    data_storage: DataStorage,
    logger: Logger,
    bscans: list[BScan],
    subdir: Optional[str | Path] = "",
):
    """
    Save groupings of BScan objects from the same EmatSensorFile source to a new HDF5
    file having the same name at a different subpath.

    Args:
        data_storage: DataStorage the BScans are saved to.
        logger: Logger instance for warnings and infos.
        bscans: List of BScan objects to save.
        subdir: Optional subdirectory or Path to save the file in.
    """
    # group bscans for each filename of source file
    bscans_by_file = defaultdict(list)
    for bscan in bscans:
        bscans_by_file[bscan.source_file.filename].append(bscan)

    for filename, bscans_in_file in bscans_by_file.items():
        filepath = Path(subdir, Dirnames.iq_cleaned, filename)

        with data_storage.open_write_stream(filepath) as file:
            with h5py.File(file, "w") as h5_file:
                data_group_in_hdf5 = h5_file.create_group("data")

                for i, bscan in enumerate(bscans_in_file):
                    group_name = f"bscan_{i:03d}"
                    group = data_group_in_hdf5.create_group(group_name)
                    group.attrs["timestamp"] = bscan.timestamp
                    group.attrs["ascan_sampling_time"] = bscan.ascan_sampling_time

                    scan_data = bscan.scan_data.real.astype(
                        np.float16
                    ) + 1j * bscan.scan_data.imag.astype(np.float16)
                    group.create_dataset("data", data=scan_data, compression="gzip")
                    group.create_dataset(
                        "measurement_names", data=np.array(bscan.measurement_names, dtype="S")
                    )

        logger.info(f"Saving {len(bscans_in_file)} BScan objects to {filepath}")


def load_bscans_from_file_list(
    sensor_files: list[EmatSensorDataFile],
    measurements_to_load: list[str],
    sampling_factor: float = 1.0,
    cleaned: bool = False,
    logger: Optional[Logger] = None,
) -> list[BScan]:
    """
    Load bscans from the sensor HDF5 file. When random_sampling is True, the bscans are randomly
    sampled to achieve a broader coverage. The sampling factor is calculated based on the number
    of measurements and the total number of bscans.

    Args:
        sensor_files: List of EmatSensorDataFile to be loaded into a list of BScans
        measurements_to_load: List of measurement indices that are loaded
        sampling_factor: Sampling factor to randomly sample the bscans. sampling_factor = 1 means
            all bscans are loaded. (eg. sampling_factor = 0.5 means on average every second bscan
            is loaded).
        cleaned: If True, load cleaned bscans from the cleaned data group.
        logger: Logger instance for warnings and infos.

    Returns:
        list[BScan]: list of BScan objects.
    """
    np.random.seed(42)  # For reproducibility

    bscans_loaded = []
    samples_per_file = 10
    if sampling_factor < 1 / samples_per_file:
        n_files = len(sensor_files)
        sensor_files = random.sample(
            sensor_files, int(n_files * samples_per_file * sampling_factor)
        )
        if logger:
            logger.info(
                f"Randomly sampled {len(sensor_files)} from {n_files} sensor files with "
                f"sampling factor {sampling_factor}"
            )
        sampling_factor = 1 / samples_per_file
    elif logger:
        logger.info(
            f"Loading all {len(sensor_files)} sensor files with sampling factor {sampling_factor}"
        )

    for sensor_file in sensor_files:
        if cleaned:
            loaded_bscans = load_cleaned_bscans(
                sensor_file=sensor_file,
                measurements_to_load=measurements_to_load,
                sampling_factor=sampling_factor,
            )
        else:
            loaded_bscans = load_bscans(
                sensor_file=sensor_file,
                measurements_to_load=measurements_to_load,
                sampling_factor=sampling_factor,
            )
        if logger:
            logger.info(f"Loaded {len(loaded_bscans)} BScans from file {sensor_file.filepath}")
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


def load_bscans(
    sensor_file: EmatSensorDataFile,
    measurements_to_load: list[str],
    sampling_factor: float = 1.0,
) -> list[BScan]:
    """
    Load bscans from sensor_file (hdf5). Multiple bscans per sensor_file are possible.
    If sampling_factor is > 1, only the data is downsampled randomly with the sampling factor.

    Args:
        sensor_file: EmatSensorDataFile object containing storage and file information.
        measurements_to_load: List of measurement names to be loaded.
        sampling_factor: Factor to randomly sample the bscans. sampling_factor = 1 means all
        bscans are loaded. (eg. sampling_factor = 2 means on average every second bscan is loaded).

    Returns:
        list[BScan]: List of BScan objects.
    """

    if sensor_file.filepath.suffix not in [".hdf5", ".hdf5.keep"]:
        raise ValueError(
            f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath.suffix}."
        )

    indices_to_load = Measurements().get_index_from_names(measurements_to_load)

    with sensor_file.open_hdf5() as h5_file:
        if len(h5_file["meta"]["states"]) > 1:
            raise UnknownStateError(state_cnt=len(h5_file["meta"]["states"]))

        bscans: list[BScan] = []

        ascan_sampling_time = get_sampling_time(sensor_file=h5_file)

        for state_idx, state_name in enumerate(h5_file["state_data"].keys()):
            # Loads all bscans if sampling_factor is 1. Otherwise, it randomly samples bscans
            # with a probability of 1/sampling_factor to downsample the dataset.
            if sampling_factor == 1 or np.random.uniform(0, 1, 1) < sampling_factor:
                current_state_data = h5_file["state_data"][state_name]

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


def load_cleaned_bscans(
    sensor_file: EmatSensorDataFile,
    measurements_to_load: list[str],
    sampling_factor: float = 1.0,
) -> list[BScan]:
    """
    Load cleaned bscans from sensor_file (hdf5). Multiple bscans per sensor_file are possible.
    If sampling_factor is > 1, only the data is downsampled randomly with the sampling factor.
    It is assumed that all measurements in the file are desired since they were already processed

    Args:
        sensor_file: EmatSensorDataFile object containing storage and file information.
        measurements_to_load: List of measurement names to be loaded.
        sampling_factor: Factor to randomly sample the bscans. sampling_factor = 1 means all
        bscans are loaded. (eg. sampling_factor = 2 means on average every second bscan is loaded).
        normalized: If True, the data is normalized to the range [-1, 1].

    Returns:
        list[BScan]: List of BScan objects.
    """

    if sensor_file.filepath.suffix not in [".hdf5", ".hdf5.keep"]:
        raise ValueError(
            f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath.suffix}."
        )
    cleaned_measuement_names = []
    with sensor_file.open_hdf5() as h5_file:
        data_group = h5_file["data"]

        bscans: list[BScan] = []
        for bscan_data in data_group.values():
            if not cleaned_measuement_names:
                cleaned_measuement_names = bscan_data["measurement_names"][()].astype(str).tolist()
                measurement_mapping = Measurements().re_init__(
                    name_to_index_dict={
                        name: idx for idx, name in enumerate(cleaned_measuement_names)
                    }
                )
                indices_to_load = measurement_mapping.get_index_from_names(measurements_to_load)

            if sampling_factor == 1 or np.random.uniform(0, 1, 1) < sampling_factor:
                scan_data = bscan_data["data"][()][indices_to_load]
                bscan = BScan(
                    timestamp=bscan_data.attrs["timestamp"],
                    scan_data=scan_data,
                    ascan_sampling_time=bscan_data.attrs["ascan_sampling_time"],
                    source_file=sensor_file,
                    measurement_names=measurements_to_load,
                )
                bscans.append(bscan)

    return bscans
