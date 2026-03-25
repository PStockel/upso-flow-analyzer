"""This module contains functions to load reference data (raw and cleaned) from files."""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import interpolate

from flowanalyzer.constants import MPFLOOP_REFERENCE_ENCODING
from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.utils import STORAGE_ENV_VAR_BY_KEY
from flowanalyzer.preprocess_reference.configs import (
    LoadRawReferencesConfig,
)
from flowanalyzer.preprocess_reference.core.constants import PHASE_LIST, UNIX_TIMESTAMP_COLUMN
from flowanalyzer.preprocess_reference.core.dataclasses import (
    ReferenceDataGroup,
    ReferenceIndicesGroup,
)
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.tabularutils import get_time_range_tag, load_and_split_tabular_file


def load_cleaned_reference_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: logging.Logger | None = None,
) -> dict[str, list[FlowData]]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.
        phase_list (list[str]): List of phases to load.
    Returns:
        dict[str, list[FlowData]]: Dictionary containing lists of FlowData objects for each phase.

    Raises:
        ValueError: If any phase has no valid timestamps or if flowrate values contain NaNs.
    """

    reference_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=file_extension,
        logger=logger,
    )

    separator_dfs = {}
    for phase in PHASE_LIST:
        phase_file_list = [file for file in reference_files if phase in file.filename]
        if phase_file_list:
            separator_dfs[phase] = get_separator_dataframe_in_timerange(
                reference_files=phase_file_list,
                start_time=time_of_first_measurement,
                stop_time=time_of_last_measurement,
            )

    # Iterate through the filtered rows and create FlowData objects
    flow_data = {}
    for phase, separator_df in separator_dfs.items():
        # Check for NaN flowrate values and raise error if found
        nan_mask = separator_df["flowrate"].isna()
        nan_count = nan_mask.sum()
        total_count = len(separator_df)

        if nan_count > 0:
            nan_percentage = (nan_count / total_count) * 100
            raise ValueError(
                f"Reference data for phase '{phase}' contains {nan_count} NaN flowrate values "
                f"({nan_percentage:.1f}% of {total_count} total). "
                f"Please check the reference data quality or rerun the preprocessing pipeline."
            )

        for _, row in separator_df.iterrows():
            segment_value = row.get("segment", -1)
            if pd.isna(segment_value):
                segment_value = -1
            flow_data.setdefault(phase, []).append(
                FlowData(
                    phase_name=phase,
                    timestamp=float(row[UNIX_TIMESTAMP_COLUMN]),
                    flowrate=float(row["flowrate"]),
                    source_file=row["source_file"],
                    segment=int(segment_value),
                )
            )

    return flow_data


def load_cleaned_reference_dataframe_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: logging.Logger | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, pd.DataFrame]: Dictionary containing DataFrames for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    reference_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=file_extension,
        logger=logger,
    )

    separator_dfs = {}
    for phase in PHASE_LIST:
        phase_file_list = [file for file in reference_files if phase in file.filename]
        if phase_file_list:
            separator_dfs[phase] = get_separator_dataframe_in_timerange(
                reference_files=phase_file_list,
                start_time=time_of_first_measurement,
                stop_time=time_of_last_measurement,
            )

    return separator_dfs


def get_separator_dataframe_in_timerange(
    reference_files: list[DataFile],
    start_time: float,
    stop_time: float,
) -> pd.DataFrame:
    """
    Get the reference phase data in a specified time range.
    This function reads the reference files and extracts the flow data for the given phase
    within the specified time range.
    Args:
        phase (str): The phase name.
        data_storage (DataStorage): Data storage object to access the files.
        reference_files (List[DataFile]): List of reference files to read.
        start_time (float): Start time for filtering the data (unix).
        stop_time (float): End time for filtering the data (unix).

    Returns:
        list[FlowData]: List FlowData objects for given phase.
    """
    filtered_df = pd.DataFrame()
    for reference_file in reference_files:
        with reference_file.get() as file:
            if reference_file.filepath.suffix in {".csv", "csv"}:
                separator_data_df = pd.read_csv(file)
            elif reference_file.filepath.suffix in {".parquet", "parquet"}:
                separator_data_df = pd.read_parquet(file)
            else:
                raise ValueError(
                    f"{reference_file.filepath.suffix=} not supported. "
                    "Use 'parquet' or 'csv' instead."
                )

            df_section = separator_data_df[
                (separator_data_df[UNIX_TIMESTAMP_COLUMN] >= start_time)
                & (separator_data_df[UNIX_TIMESTAMP_COLUMN] < stop_time)
            ]
            df_section["source_file"] = reference_file

            filtered_df = pd.concat(
                [
                    filtered_df,
                    df_section,
                ],
                ignore_index=True,
            )

    return filtered_df


def load_raw_reference_files(
    reference_storage: DataStorage,
    config: LoadRawReferencesConfig,
    logger: logging.Logger,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw volume data from a file path or blob storage
    and parse the files to a pandas DataFrame dict.
    """

    reference_files = collect_files(
        data_storage=reference_storage,
        sub_directory="",
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=logger,
    )

    df_dict = load_raw_reference_data_from_files(
        data_storage=reference_storage,
        reference_files=reference_files,
        config=config,
    )
    return df_dict


def load_raw_reference_data_from_files(
    data_storage: DataStorage,
    reference_files: list[DataFile],
    config: LoadRawReferencesConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw reference data from tabular files (CSV or XLSX), optionally
    splitting them into logical groups.
    If an Excel file has only one sheet, the group prefix is the file stem;
    otherwise, the sheet name is appended.
    """

    ref_data_dict: dict[str, ReferenceDataGroup] = {}

    for reference_file in reference_files:
        column_groups = _get_volume_column_conversion_dict(config)

        ref_data_dict.update(
            load_and_split_tabular_file(
                data_storage=data_storage,
                file_path=reference_file.filepath,
                header=config.header,
                column_groups=column_groups,
            )
        )
    return ref_data_dict


def _get_volume_column_conversion_dict(
    raw_ref_config: LoadRawReferencesConfig,
) -> dict[str, ReferenceIndicesGroup]:
    """
    Get column groups and unit conversions for loading reference data.
    Args:
        raw_ref_config (LoadRawReferencesConfig): The raw reference configuration.
    Returns:
        dict[str, ReferenceIndicesGroup]: A mapping of reference group names
        to their column indices and units.
    """

    column_groups: dict[str, ReferenceIndicesGroup] = {}

    specs = {
        "water": (
            raw_ref_config.water_unit.lower(),
            raw_ref_config.water_time_column,
            raw_ref_config.water_data_column,
        ),
        "oil": (
            raw_ref_config.oil_unit.lower(),
            raw_ref_config.oil_time_column,
            raw_ref_config.oil_data_column,
        ),
        "gas": (
            raw_ref_config.gas_unit.lower(),
            raw_ref_config.gas_time_column,
            raw_ref_config.gas_data_column,
        ),
    }

    for group_name, (unit_raw, t_col, d_col) in specs.items():
        unit = (unit_raw or "").lower()

        column_groups[group_name] = ReferenceIndicesGroup(
            column_indices=(t_col, d_col),
            unit=unit,
        )

    return column_groups


def save_reference_data(
    data_storage: DataStorage,
    reference_data_dict: dict[str, pd.DataFrame],
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    sub_directory: str | Path = "",
    job_name: str | Path = "",
):
    """
    Store a DataFrame as a Parquet file in local or Azure Blob Storage.
    Output naming convention: "{well_name}_{time[optional]}.{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        reference_data_dict (dict[str, pd.DataFrame]): Dictionary of DataFrames to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger): Logger for logging information.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    for data_name, data in reference_data_dict.items():
        if data.empty:
            if logger:
                logger.warning(f"Skipping empty DataFrame for key: {data_name}")
            continue

        time_range_tag = get_time_range_tag(data["time"])
        file_path = Path(
            *[
                job_name,
                sub_directory,
                f"{data_name}_{time_range_tag}.{file_extension}",
            ],
        )

        with data_storage.open_write_stream(file_path) as file:
            # Save DataFrame to the specified format
            ext = file_extension.lower().lstrip(".")
            if ext == "csv":
                data.to_csv(file, index=False)
            elif ext == "parquet":
                data.to_parquet(file, index=False)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")

        if logger:
            logger.info(f"Reference data saved to {file_path}")


def _compute_common_time_range(
    reference_flowdata: dict[str, list[FlowData]],
) -> tuple[float, float]:
    """
    Compute the overlapping time range across all phases.

    Finds the maximum of all minimum timestamps and the minimum of all maximum timestamps
    to get the time range where all phases have data.

    Args:
        reference_flowdata: Dictionary of FlowData objects indexed by phase.

    Returns:
        Tuple of (min_time, max_time) representing the common time range.

    Raises:
        ValueError: If any phase has no valid timestamps.
    """
    min_time = -1.0
    max_time = np.inf

    for phase, flowdata_list in reference_flowdata.items():
        timestamps = [flowdata.timestamp for flowdata in flowdata_list]
        if not timestamps:
            raise ValueError(
                f"No valid timestamps found for phase: {phase}. "
                f"Make sure that reference data of all phases and embedding data "
                f"overlap in time."
            )
        min_time = max(min_time, np.min(timestamps))
        max_time = min(max_time, np.max(timestamps))

    return min_time, max_time


def _filter_timestamps_covered_by_all_phases(
    common_timestamps: np.ndarray,
    flowdata_timestamps_per_phase: dict[str, np.ndarray],
    sampling_time: float,
) -> np.ndarray:
    """
    Filter timestamps to keep only those covered by all phases.

    A timestamp is considered "covered" by a phase if there is at least one data point
    within 1.5 * sampling_time of that timestamp.

    Args:
        common_timestamps: Array of candidate timestamps.
        flowdata_timestamps_per_phase: Dictionary mapping phase names to timestamp arrays.
        sampling_time: The sampling time interval in seconds.

    Returns:
        Filtered array of timestamps covered by all phases.
    """
    coverage_threshold = 1.5 * sampling_time
    valid_mask = np.ones(len(common_timestamps), dtype=bool)

    for timestamp_idx, timestamp in enumerate(common_timestamps):
        for phase_timestamps in flowdata_timestamps_per_phase.values():
            if not np.any(np.abs(phase_timestamps - timestamp) < coverage_threshold):
                valid_mask[timestamp_idx] = False
                break

    return common_timestamps[valid_mask]


def _interpolate_flowrates(
    reference_times: list[float],
    reference_flowrates: np.ndarray,
    target_timestamps: np.ndarray,
    phase: str,
) -> np.ndarray:
    """
    Interpolate flowrates to target timestamps using linear interpolation.

    Uses strict bounds checking to prevent extrapolation, which could introduce NaN values.

    Args:
        reference_times: Original timestamps from the reference data.
        reference_flowrates: Original flowrate values.
        target_timestamps: Target timestamps to interpolate to.
        phase: Phase name for error messages.

    Returns:
        Array of interpolated flowrate values.

    Raises:
        ValueError: If target timestamps are outside the interpolation bounds.
    """
    try:
        interpolator = interpolate.interp1d(
            x=np.squeeze(reference_times),
            y=np.squeeze(reference_flowrates),
            bounds_error=True,
        )
        return interpolator(target_timestamps)
    except ValueError as error:
        raise ValueError(
            f"Interpolation failed for phase '{phase}': target timestamps are outside "
            f"the valid data range. This indicates a gap in the reference data coverage. "
            f"Original error: {error}"
        ) from error


def _interpolate_segments(
    reference_times: list[float],
    reference_segments: list[int | None],
    target_timestamps: np.ndarray,
) -> np.ndarray:
    """
    Interpolate segment IDs to target timestamps using nearest-neighbor interpolation.

    Args:
        reference_times: Original timestamps from the reference data.
        reference_segments: Original segment IDs.
        target_timestamps: Target timestamps to interpolate to.

    Returns:
        Array of interpolated segment IDs.
    """
    interpolator = interpolate.interp1d(
        x=np.squeeze(reference_times),
        y=np.squeeze(reference_segments),
        kind="nearest",
        bounds_error=False,
        fill_value="extrapolate",
    )
    return interpolator(target_timestamps)


def interpolate_reference_data(
    reference_flowdata: dict[str, list[FlowData]],
    separator_sampling_time: float,
) -> dict[str, list[FlowData]]:
    """
    Interpolate the reference data to a common time base.

    This function:
    1. Computes the overlapping time range across all phases
    2. Generates common timestamps at the specified sampling interval
    3. Filters out timestamps not covered by all phases
    4. Interpolates flowrates and segments to the common time base

    Args:
        reference_flowdata: Dictionary of FlowData objects indexed by phase.
        separator_sampling_time: The time interval for interpolation in seconds.

    Returns:
        Dictionary of FlowData objects with interpolated timestamps and flowrates
        indexed by phase.

    Raises:
        ValueError: If any phase has no valid timestamps or if interpolation fails.
    """
    # Step 1: Compute overlapping time range
    min_time, max_time = _compute_common_time_range(reference_flowdata)
    common_reference_time = np.arange(min_time, max_time, separator_sampling_time)

    # Step 2: Extract timestamps per phase for coverage checking
    flowdata_timestamps_per_phase = {
        phase: np.array([flowdata.timestamp for flowdata in flowdata_list])
        for phase, flowdata_list in reference_flowdata.items()
    }

    # Step 3: Filter to timestamps covered by all phases
    common_reference_time = _filter_timestamps_covered_by_all_phases(
        common_timestamps=common_reference_time,
        flowdata_timestamps_per_phase=flowdata_timestamps_per_phase,
        sampling_time=separator_sampling_time,
    )

    # Step 4: Interpolate each phase to the common time base
    for phase, flowdata_list in reference_flowdata.items():
        reference_times = [flowdata.timestamp for flowdata in flowdata_list]
        reference_flowrates = np.array([flowdata.flowrate for flowdata in flowdata_list])
        reference_segments = [flowdata.segment for flowdata in flowdata_list]

        interpolated_flowrates = _interpolate_flowrates(
            reference_times=reference_times,
            reference_flowrates=reference_flowrates,
            target_timestamps=common_reference_time,
            phase=phase,
        )

        interpolated_segments = _interpolate_segments(
            reference_times=reference_times,
            reference_segments=reference_segments,
            target_timestamps=common_reference_time,
        )

        # Create new FlowData objects with interpolated values
        # Note: FlowData validator will raise ValueError if any flowrate is NaN/infinite
        reference_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=common_reference_time[idx],
                flowrate=interpolated_flowrates[idx],
                segment=interpolated_segments[idx],
            )
            for idx in range(len(common_reference_time))
        ]

    return reference_flowdata


def load_mpfloop_reference(
    mpfloop_files: list[DataFile], start_time: str, stop_time: str
) -> pd.DataFrame:
    """
    Load all available reference data from the mpflow loop Blob storage into pandas
    dataframe. Then, the data frame is filtered for values from 'start_time' to 'end_time'.

    Args:
        mpfloop_files: List of DataFile objects where the mpfloop data is stored
        start_time: Start time of measurement
        stop_time: Stop time of measurement

    Returns:
        Dataframe object with mpfloop reference data
    """

    if not len(mpfloop_files):
        return pd.DataFrame({"Time": []})

    data_list = []
    start_time = pd.to_datetime(start_time)
    stop_time = pd.to_datetime(stop_time)

    for mpfloop_file in mpfloop_files:
        with mpfloop_file.get() as f:
            data_list.append(pd.read_csv(f, encoding=MPFLOOP_REFERENCE_ENCODING))

    full_data = pd.concat(data_list, ignore_index=True)

    full_data["Time"] = pd.to_datetime(
        full_data["Time"],
        format="%Y-%m-%d %H:%M:%S.%f",
        errors="coerce",
    ).dt.tz_localize(None)

    full_data = full_data.sort_values("Time", ascending=True, na_position="last").reset_index(
        drop=True
    )

    mask = (full_data["Time"] >= pd.to_datetime(start_time).tz_localize(None)) & (
        full_data["Time"] <= pd.to_datetime(stop_time).tz_localize(None)
    )

    return full_data.loc[mask].reset_index(drop=True)


def load_camera_reference(
    camera_files: list[DataFile], start_time: str, stop_time: str
) -> pd.DataFrame:
    """
    Load the camera reference data that is stored in the 'camera_data_location'
    and return pandas dataframe. The data frame is filtered for values from 'start_time'
    to 'end_time'.

    Args:
        camera_files: List of DataFile objects where the camera data is stored
        start_time: Start time of measurement
        stop_time: Stop time of measurement

    Returns:
        Dataframe object with camera reference data
    """

    times = []
    blobs = []
    experiments = []
    filenames = []
    for camera_file in camera_files:
        blobs.append(os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"]))
        times.append(Path(camera_file.filename).stem.split("raw_file_")[1])
        experiments.append(Path(camera_file.storage.base_path).parts[-1])
        filenames.append(camera_file.filename)

    full_data = pd.DataFrame(
        {"Time": times, "Blobs": blobs, "Experiment": experiments, "Filename": filenames}
    )

    full_data["Time"] = pd.to_datetime(
        full_data["Time"],
        format="%Y_%m_%d_%H_%M_%S.%f",
        errors="coerce",
    ).dt.tz_localize(None)

    full_data = full_data.sort_values("Time", ascending=True, na_position="last").reset_index(
        drop=True
    )

    mask = (full_data["Time"] >= pd.to_datetime(start_time).tz_localize(None)) & (
        full_data["Time"] <= pd.to_datetime(stop_time).tz_localize(None)
    )

    return full_data.loc[mask].reset_index(drop=True)


def save_mpfloop_reference(
    base_path: Path,
    mpfloop_reference: pd.DataFrame,
    sub_path: str | Path = "",
    encoding="cp1252",
    logger: logging.Logger | None = None,
):
    """
    Saves the reference data from the mpflow loop to the dataset. If no
    data has been saved, a new .csv file is created. Else, the data is
    appended to the available .csv file.

    Args:
        base_path: Path object of DataStorage path.
        sub_path (str | Path): Path suffix for saving files.
        mpfloop_reference: DataFrame object with mpfloop data.
        encoding: String with encoding type for 'to_csv' method of DataFrame
        logger (logging.Logger): Logger for logging information.
    """

    file_path = Path(
        *[
            base_path,
            sub_path,
            "mpfloop_reference.csv",
        ]
    )

    file_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not os.path.exists(file_path)
    mpfloop_reference.to_csv(
        file_path, index=False, mode="a", header=write_header, encoding=encoding
    )

    logger.info(f"Reference data saved to {file_path}.")


def save_camera_reference(
    base_path: Path,
    camera_reference: pd.DataFrame,
    sub_path: str | Path = "",
    logger: logging.Logger | None = None,
):
    """
    Saves the camera data from the mpflow loop to the dataset. If no
    data has been saved, a new .csv file is created. Else, the data is
    appended to the available .csv file. Note that only the paths of
    each camera image is stored and not the image itself.

    Args:
        base_path: Path object of DataStorage path.
        sub_path (str | Path): Path suffix for saving files.
        camera_reference: DataFrame object with mpfloop data.
        logger (logging.Logger): Logger for logging information.
    """

    file_path = Path(
        *[
            base_path,
            sub_path,
            Filenames.camera_references,
        ]
    )

    file_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not os.path.exists(file_path)
    camera_reference.to_csv(file_path, index=False, mode="a", header=write_header)

    logger.info(f"Camera data saved to {file_path}.")
