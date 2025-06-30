"""Load data from files."""

import glob
import json
import os
from datetime import datetime, timezone
from logging import Logger, getLogger
from typing import Optional

import h5py
import numpy as np

from flowanalyzer.data.sensordata.file import EmatSensorDataFile


def get_timeslot_list(iq_file: h5py._hl.files.File) -> list[dict]:
    """
    Get the list timeslots from an EMAT sensor data file.
    Args:
        iq_file: HDF5 file containing the EMAT sensor data.

    Returns:
        list[dict]: list of timeslot dictionaries
    """

    mpf_config_bytes = iq_file["meta"]["config"]["mpf_measurement"][()]

    if isinstance(mpf_config_bytes, bytes):
        mpf_config_bytes = mpf_config_bytes.decode("utf-8")

    measurement_config_dict = json.loads(mpf_config_bytes)

    timeslot_list = measurement_config_dict["StateList"][0]["TimeslotList"]

    return timeslot_list


def get_sampling_time(iq_file: h5py._hl.files.File) -> float:
    """
    Get the total sampling time of the ascans in the EMAT sensor data file.

    Args:
        iq_file: HDF5 file containing the EMAT sensor data.

    Returns:
        float: Total sampling time in seconds.
    """

    timeslots = get_timeslot_list(iq_file)

    sampling_time = sum([timeslot["Duration"] for timeslot in timeslots])

    return sampling_time


def get_measurement_descriptions(iq_file: h5py._hl.files.File) -> list[str]:
    """
    Get the measurement description from the EMAT sensor data file.

    Args:
        iq_file: HDF5 file containing the EMAT sensor data.

    Returns:
        str: Measurement description.
    """

    timeslots = get_timeslot_list(iq_file)

    measurement_descriptions = []

    for timeslot in timeslots:
        timeslot_name = timeslot["TimeslotName"]
        sensor_settings = timeslot["SensorTimeslots"]

        if sensor_settings[0]["Rx"]["Direction"] > 0:  # Check if first receiver is active
            measurement_descriptions.append(f"{timeslot_name}_firstRx")

        if sensor_settings[1]["Rx"]["Direction"] > 0:  # Check if second receiver is active
            measurement_descriptions.append(f"{timeslot_name}_secondRx")

    return measurement_descriptions


def collect_sensor_files(  # noqa: PLR0913
    data_path: str,
    start_time: str,
    stop_time: str,
    filter_str: Optional[str] = None,
    file_extension: str = "*.hdf5",
    config_type: str = "short_config",
    logger: Optional[Logger] = None,
) -> list[EmatSensorDataFile]:
    """
    Collect sensor data files with the specified extension between start and stop time.

    Args:
        data_path (str): Path to the directory containing sensor data files.
        start_time (str): Start time for filtering files.
        stop_time (str): Stop time for filtering files.
        filter_str (str): Optional string to filter files by name.
        file_extension (str): The file extension to look for.
        config_type (str): Type of configuration used for the data.
        logger (Logger): Logger for logging warnings.

    Returns:
        List[EmatSensorDataFile]: A list of sensor data files.
    """

    start_time = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    start_time = start_time.replace(tzinfo=timezone.utc)

    stop_time = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    stop_time = stop_time.replace(tzinfo=timezone.utc)

    file_list = glob.glob(
        os.path.join(data_path, "**", file_extension),
        recursive=True,
    )
    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    if not file_list:
        if not logger:
            logger = getLogger(__name__)
        logger.warning(
            f"No sensor files found in {data_path} " + f"with extension {file_extension}"
        )
        return []
    else:
        selected_files = []
        for file in file_list:
            sensor_file = EmatSensorDataFile(filepath=file, config_type=config_type)

            if start_time.timestamp() <= sensor_file.unix_timestamp < stop_time.timestamp():
                selected_files.append(sensor_file)

        if not selected_files:
            if not logger:
                logger = getLogger(__name__)
            logger.warning(
                f"No sensor files found in {data_path} "
                f"between {start_time} and {stop_time} with extension {file_extension}"
            )
            return []

        file_timestamps = [file.unix_timestamp for file in selected_files]
        selected_files = [selected_files[i] for i in np.argsort(file_timestamps)]
        return selected_files
