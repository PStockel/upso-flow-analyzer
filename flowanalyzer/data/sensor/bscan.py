"""Module for BScan for EMAT sensor data and its utility functions."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from logging import Logger
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from flowanalyzer.data.sensor.file import EmatSensorDataFile, UnknownStateError
from flowanalyzer.datasets.core.datasetmetadata import DatasetMetadata
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.schema import Measurements


@dataclass
class BScan:
    """Class representing a superloop in the EMAT sensor data."""

    timestamp: float
    ascan_sampling_time: float
    scan_data: np.ndarray
    source_file: EmatSensorDataFile
    measurement_names: list[str]
    temperature: float | None = None

    def __init__(
        self,
        timestamp: float,
        scan_data: np.ndarray,
        ascan_sampling_time: float,
        source_file: EmatSensorDataFile,
        measurement_names: list[str] = [],
        temperature: float | None = None,
    ):
        """
        Initialize a BScan instance.

        Args:
            timestamp: Timestamp of the BScan in seconds
            scan_data: Scan data of the BScan
            ascan_sampling_time: Sampling time of the ascans in seconds
            source_file: DataFile object of data source
            measurement_names: List of measurement names
            temperature: Temperature value associated with the BScan
        """

        self.timestamp = timestamp
        self.scan_data = scan_data
        self.ascan_sampling_time = ascan_sampling_time
        self.source_file = source_file
        self.measurement_names = measurement_names
        self.temperature = temperature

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
            "temperature": self.temperature,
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
    subdir: str | Path = "",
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
        filepath = Path(subdir, filename)

        with data_storage.open_write_stream(filepath) as file:
            with h5py.File(file, "w") as h5_file:
                data_group_in_hdf5 = h5_file.create_group("data")

                for i, bscan in enumerate(bscans_in_file):
                    group_name = f"bscan_{i:03d}"
                    group = data_group_in_hdf5.create_group(group_name)
                    group.attrs["timestamp"] = bscan.timestamp
                    group.attrs["ascan_sampling_time"] = bscan.ascan_sampling_time

                    scan_data = bscan.scan_data.real.astype(
                        np.float16,
                    ) + 1j * bscan.scan_data.imag.astype(np.float16)
                    group.create_dataset("data", data=scan_data, compression="gzip")
                    group.create_dataset(
                        "measurement_names",
                        data=np.array(bscan.measurement_names, dtype="S"),
                    )
                    if bscan.temperature is not None:
                        group.attrs["temperature"] = bscan.temperature

        logger.info(f"Saving {len(bscans_in_file)} BScan objects to {filepath}")


def load_bscans_from_file_list(
    sensor_files: list[EmatSensorDataFile],
    measurements_to_load: list[str],
    cleaned: bool = False,
    logger: Logger | None = None,
) -> list[BScan]:
    """
    Load all bscans from the sensor HDF5 file. Can load either cleaned or raw bscans.
    Loads measurements as specified in measurements_to_load.

    Args:
        sensor_files: List of EmatSensorDataFile to be loaded into a list of BScans
        measurements_to_load: List of measurement indices that are loaded
        cleaned: If True, load cleaned bscans from the cleaned data group.
        logger: Logger instance for warnings and infos.

    Returns:
        list[BScan]: list of BScan objects.
    """
    bscans_loaded = []
    for sensor_file in sensor_files:
        if cleaned:
            loaded_bscans = load_cleaned_bscans_from_file(
                sensor_file=sensor_file,
                measurements_to_load=measurements_to_load,
                bscans_to_load=None,
            )
        else:
            loaded_bscans = load_bscans_from_file(
                sensor_file=sensor_file,
                measurements_to_load=measurements_to_load,
                bscans_to_load=None,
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


def load_bscans_from_file(
    sensor_file: EmatSensorDataFile,
    measurements_to_load: list[str],
    bscans_to_load: list[int] | None = None,
    logger: Logger | None = None,
) -> list[BScan]:
    """
    Load bscans from sensor_file (hdf5). Multiple bscans per sensor_file are possible.
    If bscans_to_load is None, all bscans are loaded, otherwise only the specified bscan indices
    are loaded.

    Args:
        sensor_file: EmatSensorDataFile object containing storage and file information.
        measurements_to_load: List of measurement names to be loaded.
        bscans_to_load: List of bscan indices to be loaded. If None, all bscans are loaded.
        logger: Logger instance for warnings and infos. Optional.
    Returns:
        list[BScan]: List of BScan objects.
    """

    if sensor_file.filepath.suffix not in [".hdf5", ".hdf5.keep"]:
        raise ValueError(
            f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath.suffix}.",
        )

    indices_to_load = Measurements().get_index_from_names(measurements_to_load)

    with sensor_file.open_hdf5() as h5_file:
        if len(h5_file["meta"]["states"]) > 1:
            raise UnknownStateError(state_cnt=len(h5_file["meta"]["states"]))

        bscans: list[BScan] = []

        ascan_sampling_time = get_sampling_time(sensor_file=h5_file)

        # filter for the bscans/state_names which should be loaded
        state_names = list(h5_file["state_data"].keys())

        state_names_to_load = []
        if not bscans_to_load:
            state_names_to_load = state_names
        else:
            for bscan_idx in bscans_to_load:
                if bscan_idx < len(state_names):
                    state_names_to_load.append(state_names[bscan_idx])
                elif logger:
                    logger.warning(
                        f"BScan index {bscan_idx} not found in file {sensor_file.filepath} ."
                    )

        for state_name in state_names_to_load:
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


def load_cleaned_bscans_from_file(
    sensor_file: EmatSensorDataFile,
    measurements_to_load: list[str],
    bscans_to_load: list[int] | None = None,
    logger: Logger | None = None,
) -> list[BScan]:
    """
    Load cleaned bscans from sensor_file (hdf5). Multiple bscans per sensor_file are possible.
    If bscans_to_load is None, all bscans are loaded, otherwise only the specified bscan indices
    are loaded.
    It is assumed that all measurements in the file are desired since they were already processed

    Args:
        sensor_file: EmatSensorDataFile object containing storage and file information.
        measurements_to_load: List of measurement names to be loaded.
        bscans_to_load: List of bscan indices to be loaded. If None, all bscans are loaded.
        logger: Logger instance for warnings and infos. Optional.
    Returns:
        list[BScan]: List of BScan objects.
    """

    if sensor_file.filepath.suffix not in [".hdf5", ".hdf5.keep"]:
        raise ValueError(
            f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath.suffix}.",
        )
    measurement_indices_to_load: list[int] = []
    with sensor_file.open_hdf5() as h5_file:
        data_group = h5_file["data"]

        bscans: list[BScan] = []
        if not bscans_to_load:
            # load all bscans if no specific indices are provided
            bscans_to_load = data_group.keys()
        for bscan_to_load in bscans_to_load:
            if isinstance(bscan_to_load, str) and not bscan_to_load.startswith("bscan_"):
                raise ValueError(
                    f"When providing bscan_to_load as string, it must start with 'bscan_', "
                    f"got {bscan_to_load}.",
                )
            bscan_key = (
                f"bscan_{bscan_to_load:03d}" if isinstance(bscan_to_load, int) else bscan_to_load
            )

            if bscan_key in data_group:
                bscan_data = data_group[bscan_key]
                if not measurement_indices_to_load:
                    measurement_indices_to_load = get_measurement_indices_to_load(
                        bscan_data=bscan_data,
                        measurements_to_load=measurements_to_load,
                    )
                scan_data = bscan_data["data"][()][measurement_indices_to_load]
                temperature = bscan_data.attrs.get("temperature", None)
                bscan = BScan(
                    timestamp=bscan_data.attrs["timestamp"],
                    scan_data=scan_data,
                    ascan_sampling_time=bscan_data.attrs["ascan_sampling_time"],
                    source_file=sensor_file,
                    measurement_names=measurements_to_load,
                    temperature=temperature,
                )
                bscans.append(bscan)
            elif logger:
                logger.warning(f"BScan {bscan_key} not found in data file {sensor_file.filepath}.")

    return bscans


def get_measurement_indices_to_load(bscan_data, measurements_to_load: list[str]) -> list[int]:
    """
    Get the BScan specific measurement indices to load from the bscan data based on the
    measurement names.

    Args:
        bscan_data: Example BScan data group from HDF5 file.
        measurements_to_load: List of measurement names to be loaded.

    Returns:
        Measurement indices to load from the bscan data group.
    """
    cleaned_measurement_names = bscan_data["measurement_names"][()].astype(str).tolist()
    measurement_mapping = Measurements().re_init__(
        name_to_index_dict={name: idx for idx, name in enumerate(cleaned_measurement_names)},
    )
    measurement_indices_to_load = measurement_mapping.get_index_from_names(measurements_to_load)
    return measurement_indices_to_load


def get_measurement_indices(bscan: BScan, measurements_to_load: list[str]) -> list[int]:
    """
    Get the BScan specific measurement indices to load from the bscan data based on the
    measurement names.

    Args:
        bscan_data: Example BScan data group from HDF5 file.
        measurements_to_load: List of measurement names to be loaded.

    Returns:
        Measurement indices to load from the bscan data group.
    """
    cleaned_measurement_names = bscan.measurement_names
    measurement_mapping = Measurements().re_init__(
        name_to_index_dict={name: idx for idx, name in enumerate(cleaned_measurement_names)},
    )
    measurement_indices_to_load = measurement_mapping.get_index_from_names(measurements_to_load)
    return measurement_indices_to_load


class BScanInfo:
    """Class representing metadata information of a BScan in the EMAT sensor data."""

    file: EmatSensorDataFile
    index: int


def get_all_bscans_of_files(
    emat_sensor_files: list[EmatSensorDataFile],
) -> list[BScanInfo]:
    """Get all BScans from a list of EMAT sensor data files.

    Args:
        emat_sensor_files: List of EMAT sensor data files.

    Returns:
        List of BScanInfo objects representing all BScans in the files.
    """

    bscan_list = []
    for sensor_file in emat_sensor_files:
        num_bscans = sensor_file.get_bscan_count()
        for bscan_index in range(num_bscans):
            bscan_info = BScanInfo()
            bscan_info.file = sensor_file
            bscan_info.index = bscan_index
            bscan_list.append(bscan_info)
    return bscan_list


class BscanDataset(Dataset):
    """Dataset for loading cleaned BScans from EMAT sensor data files."""

    dataset_metadata: DatasetMetadata | None = None
    bscan_list: list[BScanInfo]
    shuffle: bool
    measurements_to_load: list[str]
    mpfloop_reference: pd.DataFrame | None
    camera_reference: pd.DataFrame | None

    def __init__(
        self,
        files: list[EmatSensorDataFile],
        measurements_to_load: list[str],
        shuffle: bool = False,
        dataset_metadata: DatasetMetadata | None = None,
        mpfloop_reference: pd.DataFrame | None = None,
        camera_reference: pd.DataFrame | None = None,
    ):
        """
        Initialize the BscanDataset.

        Args:
            files: List of EmatSensorDataFile objects
            measurements_to_load: List of string identifier of measurements
                to load
            shuffle: Flag whether the data must be shuffled.
            dataset_metadata: Metadata of dataset
            mpfloop_reference: DataFrame with reference data from MPF loop (can be None)
            camera_reference: DataFrame with camera data from MPF loop (can be None)
        """

        self.dataset_metadata = dataset_metadata
        self.bscan_list = get_all_bscans_of_files(emat_sensor_files=files)
        self.shuffle = shuffle
        if self.shuffle:
            random.shuffle(self.bscan_list)
        self.measurements_to_load = measurements_to_load

        self.mpfloop_reference = mpfloop_reference
        if self.mpfloop_reference is not None:
            self.mpfloop_reference = self.mpfloop_reference.set_index("Time").sort_index()

        self.camera_reference = camera_reference
        if self.camera_reference is not None:
            self.camera_reference = self.camera_reference.set_index("Time").sort_index()

    def __getitem__(self, idx):
        """
        Return BScans from the dataset. If available, also MPF loop and/or camera reference
        data is returned. Else, both are 'None'.

        Args:
            idx: Index of item that must be returned.

        Returns:
            Tuple of Bscans, MPF loop reference (can be 'None'),
                and camera reference (can be 'None')

        """
        bscan_info = self.bscan_list[idx]
        loaded_bscan = load_cleaned_bscans_from_file(
            sensor_file=bscan_info.file,
            measurements_to_load=self.measurements_to_load,
            bscans_to_load=[bscan_info.index],
        )

        loaded_mpfloop_reference = (
            self.load_mpfloop_reference(bscan_info=bscan_info)
            if (self.mpfloop_reference is not None)
            else None
        )

        loaded_camera_reference = (
            self.load_camera_reference(bscan_info=bscan_info)
            if (self.camera_reference is not None)
            else None
        )

        return loaded_bscan[0], loaded_mpfloop_reference, loaded_camera_reference

    def __len__(self):
        """Return the number of BScans in the dataset."""
        return len(self.bscan_list)

    def load_mpfloop_reference(self, bscan_info: BScanInfo) -> dict[str, pd.DataFrame | None]:
        """
        Load the MPF loop reference that corresponds to the current Bscan. The
        reference data is interpolated to fit the target timestamp from
        the 'bscan_info' instance.

        Args:
            bscan_info: Object containing information of current Bscan

        Returns:
            Dictionary of reference data from MPF loop. If no reference data is present,
                'None' is returned.
        """

        if self.mpfloop_reference is not None:
            target_ts = pd.Timestamp(bscan_info.file.dt_timestamp)
            target_ts = target_ts.tz_localize(self.mpfloop_reference.index.tz)

            row = (
                self.mpfloop_reference.reindex(self.mpfloop_reference.index.union([target_ts]))
                .sort_index()
                .select_dtypes(include="number")
                .interpolate(method="time")
                .loc[target_ts]
            )

            row_dict = row.to_dict()
        else:
            row_dict = {"default", None}

        return row_dict

    def load_camera_reference(self, bscan_info: BScanInfo) -> pd.DataFrame | None:
        """
        Load the camera reference that corresponds to the current Bscan by
        selecting the closest timestamp compared to target timestamp from
        the 'bscan_info' instance.

        Args:
            bscan_info: Object containing information of current Bscan

        Returns:
            List of file paths to camera data. If no camera data is present,
                'None' is returned.
        """

        if self.camera_reference is not None:
            target_ts = pd.to_datetime(bscan_info.file.dt_timestamp)
            target_ts = target_ts.tz_localize(self.camera_reference.index.tz)

            time_difference = self.camera_reference.index - target_ts
            nearest_idx = np.argmin(np.abs(time_difference.values))
            closest_value = self.camera_reference.iloc[nearest_idx].to_dict()

        else:
            closest_value = None

        return closest_value


class BscanSampler(Sampler):
    """Sampler for BScans loaded from EMAT sensor data files."""

    len_dataset: int
    len_sampler: int
    indices: np.ndarray[int]

    def __init__(self, dataset: Dataset, fraction: float = 0.0, max_samples: int | None = None):
        """
        Initialize the BscanSampler to sample BScan data from a dataset.

        Args:
            dataset: Dataset to be sampled from.
            fraction: Fraction of dataset to return as sample (optional). Ignored if
                max_samples is provided.
            max_samples: Maximum number of BScans to return as sample (optional).
                If None, fraction must be provided. If max_samples is bigger than
                len(dataset), the maximum available number of BScans is used.
        Raises:
            ValueError: If fraction results in no samples or fraction and max_samples are not
                provided.
        """
        super().__init__()
        self.len_dataset = len(dataset)
        if max_samples:
            samples = min(max_samples, self.len_dataset)
        else:
            if fraction == 0.0:
                raise ValueError(
                    "Either max_samples or fraction must be provided to create valid Sampler."
                )
            samples = int(self.len_dataset * fraction)

        self.len_sampler = samples

        if self.len_sampler == 0:
            raise ValueError(
                f"Fraction {fraction} too small for dataset of size {self.len_dataset}. "
                f"Fraction must be at larger than {1.0 / self.len_dataset}.",
            )

        self.indices = np.sort(np.random.choice(self.len_dataset, self.len_sampler, replace=False))

    def __iter__(self):
        """Iterate over the indices in the dataset."""
        return iter(self.indices)

    def __len__(self):
        """Return the number of BScans in the sampled dataset."""
        return self.len_sampler


class RawBscanDataset(Dataset):
    """Dataset for loading raw BScans from Emat sensor data files."""

    bscan_list: list[BScanInfo]
    shuffle: bool
    measurements_to_load: list[str]
    logger: Logger | None

    def __init__(
        self,
        files: list[EmatSensorDataFile],
        measurements_to_load: list[str],
        shuffle: bool = False,
        logger: Logger | None = None,
    ):
        """Initialize the RawBscanDataset."""
        self.bscan_list = get_all_bscans_of_files(emat_sensor_files=files)
        self.shuffle = shuffle
        if self.shuffle:
            random.shuffle(self.bscan_list)
        self.measurements_to_load = measurements_to_load
        self.logger = logger

    def __getitem__(self, idx):
        """Return BScans from the dataset."""
        bscan_info = self.bscan_list[idx]

        loaded_bscan = load_bscans_from_file(
            sensor_file=bscan_info.file,
            measurements_to_load=self.measurements_to_load,
            bscans_to_load=[bscan_info.index],
            logger=self.logger,
        )
        return loaded_bscan[0] if loaded_bscan else None

    def __len__(self):
        """Return the number of BScans in the dataset."""
        return len(self.bscan_list)


def collate_skip_none(batch):
    """collate function that skips None entries in the batch"""
    return [x for x in batch if x is not None]
