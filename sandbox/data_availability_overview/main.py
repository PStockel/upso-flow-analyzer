"""
Module to give an overview of the available data on the iothub.
"""

import datetime
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.sensor.file import collect_all_sensor_files
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path


def check_data_availability(  # noqa PLR0915, PLR0912, C901
    sensor_ids: list[str],
    experiment_ids: list[str],
    sensor_filter_str: str,
    reference_filter_str: str,
    subfolder: str,
    sensor_file_extension: str,
    reference_file_extension: str,
):
    """
    This function checks the data availability on the iothub by crawling through the
    iothub for the given sensor and experiment IDs. Therefore, the function requires
    a list of all sensor and experiment IDs as strings that shall be checked as input.
    All (sub)folders in the iothub are then searched for data (also in parent and wf
    subfolders). The data is not loaded; only the available file names are used.
    Therefore, there is currently no check whether the data is usable or corrupted.
    Moreover, a filter string and file extension can be passed as argument to specify
    which files should be included in the search. Additionally, the function also checks
    whether reference data (water, oil, and gas) is available for that experiment. Note
    that the runtime scales with both the length of the sensor and experiment IDs and may
    become very long for extensive searches. More information can be found on the Loop
    page under 'Flow Performance Analytics/Documentation of Frameworks/Work packages/
    Overview on available sensor and reference data'.

    Args:
        sensor_ids: List of sensor IDs as string, e.g. '["rofm-n01-0006", "rofm-n01-0008", ...]'
        experiment_ids: List of experiment IDs as string, e.g.
            '["LCU_Foster_Federal_2_28H", "LCU_Foster_Separator_801", ...]'. Note that the
            experiment_id is also used to check if reference data is available
        sensor_filter_str: String to filter the sensor file names, e.g. 'mux_config'
        reference_filter_str: String to filter the reference file names, e.g. 'fosterctb'
        subfolder: String of subfolder, e.g. 'wf'. The function checks the available
            data in the subfolder and parent path.
        sensor_file_extension: String of sensor file extension, e.g. 'hdf5'
        reference_file_extension: String of reference file extension, e.g. 'parquet'
    """

    # Define the colors and offsets of plots
    data_colors = {
        "sensor_subfolder": "navy",
        "sensor_parent": "cornflowerblue",
        "embedding": "firebrick",
    }
    data_offsets = {"sensor": 0.1, "embedding": 0.2}
    reference_colors = {"water": "darkgreen", "oil": "forestgreen", "gas": "limegreen"}
    reference_offsets = {"water": 0.0, "oil": -0.1, "gas": -0.2}

    fig, ax = plt.subplots(1, 1)
    yoffset = 0
    ylabels_pos = []
    ylabels = []

    for sensor_id in sensor_ids:
        for experiment_id in experiment_ids:
            (
                sensor_file_parent_timestamps,
                sensor_file_subfolder_timestamps,
                embedding_file_timestamps,
                reference_file_timestamps,
            ) = get_data_timestamps(
                sensor_id=sensor_id,
                experiment_id=experiment_id,
                sensor_filter_str=sensor_filter_str,
                reference_filter_str=reference_filter_str,
                subfolder=subfolder,
                sensor_file_extension=sensor_file_extension,
                reference_file_extension=reference_file_extension,
            )

            if sensor_file_parent_timestamps:
                ax.scatter(
                    sensor_file_parent_timestamps,
                    yoffset * np.ones(len(sensor_file_parent_timestamps)) + data_offsets["sensor"],
                    marker="s",
                    color=data_colors["sensor_parent"],
                )

            if sensor_file_subfolder_timestamps:
                ax.scatter(
                    sensor_file_subfolder_timestamps,
                    yoffset * np.ones(len(sensor_file_subfolder_timestamps))
                    + data_offsets["sensor"],
                    marker="s",
                    color=data_colors["sensor_subfolder"],
                )

            if embedding_file_timestamps:
                ax.scatter(
                    embedding_file_timestamps,
                    yoffset * np.ones(len(embedding_file_timestamps)) + data_offsets["embedding"],
                    marker="s",
                    color=data_colors["embedding"],
                )

            for phase, reference in reference_file_timestamps.items():
                if reference and (
                    sensor_file_parent_timestamps
                    or sensor_file_subfolder_timestamps
                    or embedding_file_timestamps
                ):
                    ax.scatter(
                        reference,
                        yoffset * np.ones(len(reference)) + reference_offsets[phase],
                        marker="s",
                        color=reference_colors[phase],
                    )

            # Add data path and offset to labels if data is plotted
            if (
                sensor_file_parent_timestamps
                or sensor_file_subfolder_timestamps
                or embedding_file_timestamps
            ):
                ylabels.append(f"Sensor: {sensor_id}\n Experiment: {experiment_id}")
                ylabels_pos.append(yoffset)
                yoffset += 0.8

    ax.plot([], [], color=data_colors["sensor_parent"], label="Raw sensor data (parent folder)")
    ax.plot([], [], color=data_colors["sensor_subfolder"], label="Raw sensor data (subfolder)")
    ax.plot([], [], color=data_colors["embedding"], label="Embedding data")
    for phase, color in reference_colors.items():
        ax.plot([], [], color=color, label=f"Reference data ({phase})")

    ax.set_yticks(ylabels_pos)
    ax.set_yticklabels(ylabels)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=6)
    ax.tick_params(axis="y", labelsize=6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M:%S"))
    fig.autofmt_xdate()  # Automatically rotates and aligns labels
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


def get_data_timestamps(  # noqa PLR0913
    sensor_id: list[str],
    experiment_id: list[str],
    sensor_filter_str: str,
    reference_filter_str: str,
    subfolder: str,
    sensor_file_extension: str,
    reference_file_extension: str,
) -> tuple[list[datetime.datetime]]:
    """
    This function checks the sensor and reference data availability on the iothub by crawling
    through the iothub for the given sensor and experiment IDs. If no data is found, an empty
    list is returned.

    Args:
        sensor_ids: List of sensor IDs as string, e.g. '["rofm-n01-0006", "rofm-n01-0008", ...]'
        experiment_ids: List of experiment IDs as string, e.g.
            '["LCU_Foster_Federal_2_28H", "LCU_Foster_Separator_801", ...]'. Note that the
            experiment_id is also used to check if reference data is available
        sensor_filter_str: String to filter the sensor file names, e.g. 'mux_config'
        reference_filter_str: String to filter the reference file names, e.g. 'fosterctb'
        subfolder: String of subfolder, e.g. 'wf'. The function checks the available
            data in the subfolder and parent path.
        sensor_file_extension: String of sensor file extension, e.g. 'hdf5'
        reference_file_extension: String of reference file extension, e.g. 'parquet'

    Returns:
        sensor_file_timestamps: List of available sensor file timestamps
        embedding_file_timestamps: List of available embedding file timestamps
        reference_file_timestamps: List of available reference file timestamps
    """

    sensor_file_parent_timestamps = []
    sensor_file_subfolder_timestamps = []
    embedding_file_timestamps = []
    reference_file_timestamps = {}

    try:
        sensor_file_parent_timestamps = get_raw_sensor_data_list(
            sensor_id, experiment_id, sensor_filter_str, sensor_file_extension, subfolder=""
        )
    except Exception:
        print(
            f"No raw sensor data found for {sensor_id=} and {experiment_id=} in parent folder. "
            f"Data crawling will be continued with the next parameter input."
        )

    try:
        sensor_file_subfolder_timestamps = get_raw_sensor_data_list(
            sensor_id, experiment_id, sensor_filter_str, sensor_file_extension, subfolder=subfolder
        )
    except Exception:
        print(
            f"No raw sensor data found for {sensor_id=} and {experiment_id=} in subfolder. "
            f"Data crawling will be continued with the next parameter input."
        )

    try:
        embedding_file_timestamps = get_embedded_sensor_data_list(
            sensor_id, experiment_id, sensor_filter_str, sensor_file_extension
        )
    except Exception:
        print(
            f"No embedding data found for {sensor_id=} and {experiment_id=}. "
            f"Data crawling will be continued with the next parameter input."
        )

    if (
        sensor_file_parent_timestamps
        or sensor_file_subfolder_timestamps
        or embedding_file_timestamps
    ):
        try:
            reference_file_timestamps = get_reference_data_list(
                separator_id=experiment_id,
                reference_filter_str=reference_filter_str,
                reference_file_extension=reference_file_extension,
            )
        except Exception:
            print(
                f"No reference data found for separator_id={experiment_id}."
                f"Data crawling will be continued with the next parameter input."
            )

    return (
        sensor_file_parent_timestamps,
        sensor_file_subfolder_timestamps,
        embedding_file_timestamps,
        reference_file_timestamps,
    )


def extract_timestamp_from_sensor(input_str: str) -> datetime.datetime:
    """
    Extracts a timestamp from a string formatted as
    filename_YYYYMMDD_hhmmss_msmsms.hdf5 and converts it into a Python
    datetime.datetime object. Note that this method may raise a ValueError if the
    filename format changes in the future.

    Args:
        input_str (str): A string containing a timestamp in the format
            filename_YYYYMMDD_hhmmss_msmsms.hdf5. The function ignores
            the filename prefix and .hdf5 file extension.

    Returns:
        datetime.datetime: A datetime object representing the extracted timestamp.

    Raises:
        ValueError if input_str format does not match expected format
    """

    # Split and extract the datetime part
    parts = input_str.split(".")[0].split("_")
    date_str = parts[-3]  # YYYYMMDD
    time_str = parts[-2]  # hhmmss
    ms_str = parts[-1]  # msmsms

    # Combine into full datetime string
    full_str = f"{date_str}{time_str}{ms_str}"

    # Parse into datetime object
    try:
        dt = datetime.datetime.strptime(full_str, "%Y%m%d%H%M%S%f")
    except Exception:
        raise ValueError(
            f"Cannot convert string to datetime object. Consider checking"
            f"if string format was changed. Got {input_str=}."
        )
    return dt


def extract_timestamp_from_reference(input_str: str) -> tuple[str, list[datetime.datetime]]:
    """
    Extracts a timestamp from a string formatted as 'experiment_id/
    10_job_preprocess_reference/cleaned reference/filename.fileextension
    and converts it into a Python datetime object. Note that this method
    may raise a ValueError if the filename format changes in the future.

    Args:
        input_str (str): A string containing a timestamp in the format
            filename_YYYYMMDD_hhmmss_msmsms.hdf5. The function ignores
            the filename prefix and .hdf5 file extension.

    Returns:
        tuple[str, list[datetime.datetime]]: A tuple containing the phase
            (water, oil, gas) and a list of datetime objects representing
            the extracted timestamps.

    Raises:
        ValueError if input_str format does not match expected format
    """

    # Split and extract the datetime part
    filename = input_str.split("/")[-1].split(".")[0]
    phase = filename.split("_")[-2]

    time_str = filename.split("_")[-1].split("-")

    # Extract start parts
    start_year = int(time_str[0])
    start_month = int(time_str[1])
    start_day = int(time_str[2].split("T")[0])  # "13T1243"
    start_hour = int(time_str[2].split("T")[1][:2])
    start_minute = int(time_str[2].split("T")[1][2:])

    # Extract end parts
    end_year = int(time_str[3])
    end_month = int(time_str[4])
    end_day = int(time_str[5].split("T")[0])  # "13T1243"
    end_hour = int(time_str[5].split("T")[1][:2])
    end_minute = int(time_str[5].split("T")[1][2:])

    # Create datetime object
    try:
        start_dt = datetime.datetime(start_year, start_month, start_day, start_hour, start_minute)
        end_dt = datetime.datetime(end_year, end_month, end_day, end_hour, end_minute)
    except Exception:
        raise ValueError(
            f"Cannot convert string to datetime object. Consider checking"
            f"if string format was changed. Got {input_str=}."
        )

    # Generate list of datetime objects with 1-hour increments
    dt = []
    current = start_dt
    while current <= end_dt:
        dt.append(current)
        current += datetime.timedelta(hours=1)

    return phase, dt


def get_embedded_sensor_data_list(
    sensor_id: str, experiment_id: str, filter_str: str, file_extension: str
) -> list[datetime.datetime]:
    """
    Extracts a list of datetime objects where embedding data was found in the iothub.

    Args:
        sensor_id (str): The ID of the sensor to be checked
        experiment_id (str): The ID of the sensor to be checked
        filter_str (str): String to filter filenames
        file_extension (str): String to filter for file extentions

    Returns:
        list[datetime.datetime]: A list of datetime objects representing the extracted timestamps.
    """

    output_data_path = get_joined_path(
        os.getenv("OUTPUT_DATA_LOCATION"),
        [sensor_id, experiment_id],
    )

    output_data_storage = create_data_storage(output_data_path)

    # List all files from respective storages
    output_files = collect_all_sensor_files(
        data_storage=output_data_storage, filter_str=filter_str, file_extension=file_extension
    )
    output_file_timestamps = [
        extract_timestamp_from_sensor(output_file.filename) for output_file in output_files
    ]

    return output_file_timestamps


def get_raw_sensor_data_list(
    sensor_id: str, experiment_id: str, filter_str: str, file_extension: str, subfolder: str
) -> list[datetime.datetime]:
    """
    Extracts a list of datetime objects where sensor data was found in the iothub.

    Args:
        sensor_id (str): The ID of the sensor to be checked
        experiment_id (str): The ID of the sensor to be checked
        filter_str (str): String to filter filenames
        file_extension (str): String to filter for file extentions
        subfolder (str): Subfolder name (if applicable)

    Returns:
        list[datetime.datetime]: A list of datetime objects representing the extracted timestamps.
    """

    input_data_path = get_joined_path(
        os.getenv("INPUT_DATA_LOCATION"),
        [sensor_id, subfolder, experiment_id] if subfolder else [sensor_id, experiment_id],
    )

    input_data_storage = create_data_storage(input_data_path)

    # List all files from respective storages
    input_files = collect_all_sensor_files(
        data_storage=input_data_storage, filter_str=filter_str, file_extension=file_extension
    )

    input_file_timestamps = [
        extract_timestamp_from_sensor(input_file.filename) for input_file in input_files
    ]

    return input_file_timestamps


def get_reference_data_list(
    separator_id: str,
    job_id: str = "10_job_preprocess_reference",
    subfolder: str = "cleaned_reference",
    reference_filter_str: str = "fosterctb",
    reference_file_extension: str = "parquet",
) -> dict[str, list[datetime.datetime]]:
    """
    Extracts a list of datetime objects where reference data was found in the iothub.

    Args:
        separator_id (str): The ID of the separator to be checked
        job_id (str): Name of the job
        subfolder (str): Name of the subfolder (if applicable)
        reference_filter_str (str): String to filter filenames
        reference_file_extension (str): String to filter for file extensions

    Returns:
        dict[str, list[datetime.datetime]]: A dictionary with keys 'water', 'oil', and 'gas',
            each containing a list of datetime objects representing the extracted timestamps.
    """

    reference_data_path = get_joined_path(
        os.getenv("OUTPUT_DATA_LOCATION"),
        [separator_id, job_id, subfolder],
    )
    reference_data_storage = create_data_storage(reference_data_path)
    reference_files = reference_data_storage.ls(recursive=True)
    if reference_file_extension:
        reference_files = [
            reference_file
            for reference_file in reference_files
            if reference_file.endswith(reference_file_extension)
        ]
    if reference_filter_str:
        reference_files = [
            reference_file
            for reference_file in reference_files
            if reference_filter_str in reference_file
        ]

    reference_file_timestamps = {"water": [], "oil": [], "gas": []}

    for reference_file in reference_files:
        phase, timestamps = extract_timestamp_from_reference(reference_file)
        reference_file_timestamps[phase] += timestamps

    return reference_file_timestamps


if __name__ == "__main__":
    # Define list of sensor IDs that should be checked
    sensor_ids = [
        "rofm-n01-0003",
        "rofm-n01-0005",
        "rofm-n01-0006",
        "rofm-n01-0007",
        "rofm-n01-0008",
        "rofm-n01-0012",
    ]

    # Define list of experiment IDs chat should be checked
    experiment_ids = [
        "LCU_Foster_Federal_3_28H1",  # rofm-n01-0003
        "LCU_Foster_Federal_8_28H1",  # rofm-n01-0005
        "LCU_Foster_Separator_801",  # rofm-n01-0006
        "LCU_Foster_Federal_9_28H",  # rofm-n01-0007
        "LCU_Foster_Federal_2_28H",  # rofm-n01-0008
        "EM71__mux_config_v12",  # rofm-n01-0012
    ]

    # Define filter_str to filter files found
    sensor_filter_str = "mux_config"
    reference_filter_str = "fosterctb"

    # Define subfolder of sensor data
    subfolder = "wf"

    # Define file extention to filter files found
    sensor_file_extension = ".hdf5"
    reference_file_extension = "parquet"

    check_data_availability(
        sensor_ids=sensor_ids,
        experiment_ids=experiment_ids,
        sensor_filter_str=sensor_filter_str,
        reference_filter_str=reference_filter_str,
        subfolder=subfolder,
        sensor_file_extension=sensor_file_extension,
        reference_file_extension=reference_file_extension,
    )
