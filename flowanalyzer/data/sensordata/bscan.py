"""Module for BScan for EMAT sensor data and its utility functions."""

import subprocess
from abc import ABC
from os.path import join

import h5py
import numpy as np
import torch

from flowanalyzer.data.sensordata.file import EmatSensorDataFile
from flowanalyzer.preprocessing.ops.load import get_measurement_descriptions, get_sampling_time
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class BScan(ABC):
    """Class representing a superloop in the EMAT sensor data."""

    timestamp: float
    ascan_sampling_time: float
    scan_data: np.ndarray
    measurement_descriptions: list[str]

    def __init__(
        self,
        timestamp: float,
        scan_data: np.ndarray,
        ascan_sampling_time: float,
        measurement_descriptions: list[str] = [],
    ):
        """
        Initialize a BScan instance.

        Args:
            timestamp: timestamp of the BScan in seconds.
            scan_data: scan data of the BScan
            ascan_sampling_time: Sampling time of the ascans in seconds.
        """
        self.timestamp = timestamp
        self.scan_data = scan_data
        self.ascan_sampling_time = ascan_sampling_time
        self.measurement_descriptions = measurement_descriptions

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
        bscans (list[BScan]): List of BScan objects.
        start_time (int): Start time in seconds.
        end_time (int | None): End time in seconds.
            If None, it will return all BScans from start_time to the end.

    Returns:
        list[BScan]: List of BScan objects within the specified time range.
    """
    if end_time:
        bscans_in_file = [bscan for bscan in bscans if start_time <= bscan.timestamp < end_time]
    else:
        bscans_in_file = [bscan for bscan in bscans if start_time <= bscan.timestamp]
    return bscans_in_file


def save_bscans_to_hdf5(context, bscans: list[BScan], filename: str = "bscans.hdf5"):
    """
    Save list of BScan objects to an HDF5 file.
    Args:
        context: The context for logging and file handling.
        bscans: list[BScan]: List of BScan objects to save.
        filename: str: Name of the output HDF5 file. Default is "bscans.hdf5".

    """
    filepath = join(get_data_path(subdir=Dirnames.iq_cleaned), filename)
    with h5py.File(filepath, "w") as file:
        data_group_in_hdf5 = file.create_group("data")
        for i, bscan in enumerate(bscans):
            group_name = f"bscan_{i:03d}"
            group = data_group_in_hdf5.create_group(group_name)
            group.attrs["timestamp"] = bscan.timestamp
            group.attrs["ascan_sampling_time"] = bscan.ascan_sampling_time
            group.create_dataset("data", data=bscan.scan_data)
            group.create_dataset(
                "measurement_descriptions", data=np.array(bscan.measurement_descriptions, dtype="S")
            )

        config_grp = file.create_group("config")
        commit_hash = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode("ascii").strip()  # noqa: S603, S607
        )
        config_grp.create_dataset("git_commit_hash", data=commit_hash)
        config_grp.create_dataset("dagster_run_id", data=context.run_id)
    context.log.info(f"Saving {len(bscans)} BScan objects to {filepath}")


def load_bscans_from_file(sensor_file: EmatSensorDataFile) -> list[BScan]:
    """
    Load bscans from the Emat sensor HDF5 file.

    Args:
        sensor_file (EmatSensorDataFile): The sensor data file to load.

    Returns:
        list of BScan objects.
    """

    if not (sensor_file.filepath.endswith(".hdf5") or sensor_file.filepath.endswith(".hdf5.keep")):
        raise ValueError(f"Path must end with '.hdf5' or 'hdf5.keep', got {sensor_file.filepath}.")

    with open(sensor_file.filepath, "rb") as file:
        with h5py.File(file, "r") as iq_file:
            state_data = iq_file["state_data"]

            if len(iq_file["meta"]["states"]) > 1 or sensor_file.config_type != "short_config":
                raise UnknownStateError(state_cnt=len(iq_file["meta"]["states"]))

            bscans: list[BScan] = []

            ascan_sampling_time = get_sampling_time(iq_file=iq_file)
            measurement_descriptions = get_measurement_descriptions(iq_file=iq_file)

            for state_idx, state_name in enumerate(state_data.keys()):
                cur_state_data = state_data[state_name]
                cur_scan_data = (
                    cur_state_data[()].view(dtype=">i2").astype(dtype=float).view(dtype=complex)
                )
                cur_timestamp = cur_state_data.attrs["timestamp"]

                bscans.append(
                    BScan(
                        timestamp=cur_timestamp,
                        scan_data=cur_scan_data,
                        ascan_sampling_time=ascan_sampling_time,
                        measurement_descriptions=measurement_descriptions,
                    )
                )
                # TODO: add more meta information

    return bscans


def get_multi_state_bscans_from_file(sensor_file: EmatSensorDataFile) -> dict[str, list[BScan]]:
    """
    Get the sensor data from an HDF5 file containing multiple different states.
    Args:
        sensor_file (EmatSensorDataFile): The sensor data file to load.
    Returns:
        dict: A dictionary where keys are state numbers (as strings like '000', '001')
        and the corresponding values are lists of BScan objects for that state, where the
        number of elements in the list corresponds to the number of ascans in that state.
    """
    with h5py.File(sensor_file.filepath, "r") as iq_file:
        state_data = iq_file["state_data"]
        state_dict = dict()

        ascan_sampling_time = get_sampling_time(iq_file=iq_file)
        measurement_descriptions = get_measurement_descriptions(iq_file=iq_file)

        for state_key in state_data.keys():
            # Extract the state number from the key, e.g., "state_000" -> "000"
            state_number = state_key.split("_")[-1]
            if state_number not in state_dict:
                state_dict[state_number] = list()

        for index, current_state in enumerate(state_data.keys()):
            state_number = current_state.split("_")[-1]
            data = (
                state_data[current_state][()]
                .view(dtype=">i2")
                .astype(dtype=float)
                .view(dtype=complex)
            )
            state_dict[state_number].append(
                BScan(
                    timestamp=state_data[current_state].attrs["timestamp"],
                    scan_data=data,
                    ascan_sampling_time=ascan_sampling_time,
                    measurement_descriptions=measurement_descriptions,
                )
            )

    return state_dict


class UnknownStateError(Exception):
    """Custom exception for unknown state errors."""

    def __init__(self, state_cnt: int):
        """Initialize an UnknownStateError instance."""
        super().__init__(f"Unknow number of states: {state_cnt}.")
        self.state_cnt = state_cnt
