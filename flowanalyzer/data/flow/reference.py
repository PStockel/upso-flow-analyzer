"""This module contains functions to load reference data (raw and cleaned) from files."""

import logging
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy import interpolate

from flowanalyzer.constants import MPFLOOP_REFERENCE_ENCODING
from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.utils import STORAGE_ENV_VAR_BY_KEY
from flowanalyzer.reference.core.constants import STANDARD_FLOWRATE_UNIT
from flowanalyzer.reference.core.schema import (
    FLOWRATE_COLUMN,
    PHASE_LIST,
    SOURCE_FILE_COLUMN,
    TIME_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
)
from flowanalyzer.utils.filenames import Dirnames, Filenames


# TODO: Load data for single well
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
        # Check for null flowrate values and raise error if found
        null_mask = separator_df[f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}"].is_null()
        null_count = null_mask.sum()
        total_count = len(separator_df)

        if null_count > 0:
            null_percentage = (null_count / total_count) * 100
            raise ValueError(
                f"Reference data for phase '{phase}' contains {null_count} null flowrate values "
                f"({null_percentage:.1f}% of {total_count} total). "
                f"Please check the reference data quality or rerun the preprocessing pipeline."
            )

        # Vectorized approach: extract columns and create FlowData objects
        timestamps = separator_df[UNIX_TIME_COLUMN].to_list()
        flowrates = separator_df[f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}"].to_list()
        source_files = separator_df[SOURCE_FILE_COLUMN].to_list()
        well_ids = (
            separator_df[WELL_NAME_COLUMN].to_list()
            if WELL_NAME_COLUMN in separator_df.columns
            else [None] * len(separator_df)
        )

        for i in range(len(timestamps)):
            flow_data.setdefault(phase, []).append(
                FlowData(
                    phase_name=phase,
                    timestamp=float(timestamps[i]),
                    flowrate=float(flowrates[i]),
                    source_file=DataFile(storage=data_storage, filepath=source_files[i]),
                    well_id=well_ids[i],
                )
            )

    return flow_data


def load_cleaned_reference_dataframe_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    separator_id: str | None = None,
    well_id: str | None = None,
    file_extension: str = ".parquet",
    logger: logging.Logger | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        separator_id (str | None): Separator ID for filtering the data.
        well_id (str | None): Well ID for filtering the data.
        logger (logging.Logger | None): Logger for logging information.
    Returns:
        dict[str, pl.DataFrame]: Dictionary containing DataFrames for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    if separator_id:
        sub_directory = Path(*["separators", separator_id, Dirnames.cleaned_reference])
        reference_files = collect_files(
            data_storage=data_storage,
            sub_directory=sub_directory,
            filter_str=file_pattern,
            file_extension=file_extension,
            logger=logger,
        )
    elif well_id:
        sub_directories = data_storage.ls(path=Path("separators"))  # List all separators
        reference_files = []
        for sub_dir in sub_directories:
            try:
                files_in_subdir = collect_files(
                    data_storage=data_storage,
                    sub_directory=Path(*["separators", sub_dir, Dirnames.cleaned_reference]),
                    filter_str=file_pattern,
                    file_extension=file_extension,
                    logger=logger,
                )
            except Exception as e:
                if logger:
                    logger.info(f"Could not collect files from {sub_dir}: {e}")
                continue
            reference_files.extend(files_in_subdir)
    else:
        raise ValueError("Either separator_id or well_id must be provided to load reference data.")

    separator_dfs = {}
    for phase in PHASE_LIST:
        phase_file_list = [file for file in reference_files if phase in file.filename]
        if phase_file_list:
            separator_dfs[phase] = get_separator_dataframe_in_timerange(
                reference_files=phase_file_list,
                start_time=time_of_first_measurement,
                stop_time=time_of_last_measurement,
                well_id=well_id,
            )

    return separator_dfs


def get_separator_dataframe_in_timerange(  # noqa C901
    reference_files: list[DataFile],
    start_time: float,
    stop_time: float,
    well_id: str | None = None,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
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
        well_id (str | None): Well ID for filtering the data.

    Returns:
        list[FlowData]: List FlowData objects for given phase.
    """
    filtered_df = pl.DataFrame()
    for reference_file in reference_files:
        with reference_file.get() as file:
            if reference_file.filepath.suffix in {".csv", "csv"}:
                separator_data_df = pl.read_csv(file)
            elif reference_file.filepath.suffix in {".parquet", "parquet"}:
                separator_data_df = pl.read_parquet(file)
            else:
                raise ValueError(
                    f"{reference_file.filepath.suffix=} not supported. "
                    "Use 'parquet' or 'csv' instead."
                )
            if f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}" not in separator_data_df.columns:
                continue
            df_section = separator_data_df.filter(
                (pl.col(UNIX_TIME_COLUMN) >= start_time) & (pl.col(UNIX_TIME_COLUMN) < stop_time)
            )
            df_section = df_section.with_columns(
                pl.lit(str(reference_file.filepath)).alias(SOURCE_FILE_COLUMN)
            )
            if well_id and WELL_NAME_COLUMN not in df_section.columns:
                if logger:
                    logger.warning(
                        f"Well ID column '{WELL_NAME_COLUMN}' not found in file"
                        f" {reference_file.filepath}. Cannot filter by well ID '{well_id}'."
                    )
                continue
            df_section = (
                df_section.filter(pl.col(WELL_NAME_COLUMN) == well_id) if well_id else df_section
            )
            df_section = df_section.drop_nulls(
                subset=[f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}"]
            )
            if df_section.is_empty():
                continue

            try:
                if len(df_section.columns) > len(filtered_df.columns):
                    filtered_df = filtered_df.cast(df_section.select(filtered_df.columns).schema)
                else:
                    df_section = df_section.cast(filtered_df.select(df_section.columns).schema)
                filtered_df = pl.concat(
                    [
                        filtered_df,
                        df_section,
                    ],
                    rechunk=True,
                    how="diagonal",
                )
            except Exception as e:
                if logger:
                    logger.warning(
                        f"Failed to concatenate dataframes. "
                        f"Skipping file {reference_file.filepath}. Error: {e}"
                    )

    return filtered_df


def save_reference_data(
    data_storage: DataStorage,
    reference_data_dict: dict[str, pl.DataFrame],
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    sub_directory: str | Path = "",
    job_name: str | Path = "",
):
    """
    Store DataFrames as files in local or Azure Blob Storage, grouped by day.
    One file per day containing all data for that day.
    Output naming convention: "{data_name}_{YYYY-MM-DD}{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        reference_data_dict (dict[str, pl.DataFrame]): Dictionary of DataFrames to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger | None): Logger for logging information.
        sub_directory (str | Path): Subdirectory for saving files.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    for data_name, data in reference_data_dict.items():
        if data.is_empty():
            if logger:
                logger.warning(f"Skipping empty DataFrame for key: {data_name}")
            continue

        # Extract date from timestamp column - TIME_COLUMN is already datetime
        data_with_date = data.with_columns(pl.col(TIME_COLUMN).dt.date().alias("date"))

        # Group by date and save each day's data to a separate file
        for (date_value,), day_data_ in data_with_date.group_by("date", maintain_order=True):
            # Remove the temporary 'date' column

            day_data = day_data_.drop("date")
            subset = [col for col in day_data.columns if col not in [TIME_COLUMN, UNIX_TIME_COLUMN]]
            day_data = day_data.filter(pl.any_horizontal(pl.col(subset).is_not_null()))
            # Also drop rows where TIME_COLUMN itself is null
            day_data = day_data.drop_nulls(subset=[TIME_COLUMN])

            if (
                not day_data.is_empty()
                and f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}" in day_data.columns
            ):
                # Format date as YYYY-MM-DD
                date_str = date_value.isoformat()

                file_path = Path(
                    job_name,
                    sub_directory,
                    f"{data_name}_{date_str}.{file_extension}",
                )

                with data_storage.open_write_stream(file_path) as file:
                    # Save DataFrame to the specified format
                    ext = file_extension.lower().lstrip(".")
                    if ext == "csv":
                        day_data.write_csv(file)
                    elif ext == "parquet":
                        day_data.write_parquet(file)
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
    phase: str,
    time_threshold: float = 3600.0,
) -> list[str | None]:
    """
    Interpolate well IDs to target timestamps using nearest-neighbor matching.

    This function finds the closest reference timestamp for each target timestamp
    and assigns the corresponding well ID. If the time difference exceeds the threshold,
    the well ID is set to None.

    Args:
        reference_times: Original timestamps from the reference data.
        reference_segments: Original segment values corresponding to the reference times.
        target_timestamps: Target timestamps to assign segments to.
        phase: Phase name for error messages.
        time_threshold: Maximum time difference (in seconds) for segment assignment.
            If the closest reference time is farther than this, segment is set to None.
            Default is 3600.0 seconds (1 hour).

    Returns:
        List of segments corresponding to the target timestamps. Values are None
        if no reference time is within the threshold.

    Raises:
        ValueError: If no reference times are provided.
    """
    if not reference_times:
        raise ValueError(f"No reference times provided for phase '{phase}'.")

    # Create a mapping of reference times to segments
    time_to_segment = dict(zip(reference_times, reference_segments))

    # Convert to numpy array for vectorized operations
    reference_times_array = np.array(sorted(reference_times))

    interpolated_segments = []
    for timestamp in target_timestamps:
        # Find the closest reference time
        time_diffs = np.abs(reference_times_array - timestamp)
        closest_idx = np.argmin(time_diffs)
        closest_time = reference_times_array[closest_idx]
        min_diff = time_diffs[closest_idx]

        # Assign segment if within threshold, otherwise None
        if min_diff <= time_threshold:
            interpolated_segments.append(time_to_segment[closest_time])
        else:
            interpolated_segments.append(None)

    return interpolated_segments


def _interpolate_well_ids(
    reference_times: list[float],
    reference_well_ids: list[str | None],
    target_timestamps: np.ndarray,
    phase: str,
    time_threshold: float = 3600.0,
) -> list[str | None]:
    """
    Interpolate well IDs to target timestamps using nearest-neighbor matching.

    This function finds the closest reference timestamp for each target timestamp
    and assigns the corresponding well ID. If the time difference exceeds the threshold,
    the well ID is set to None.

    Args:
        reference_times: Original timestamps from the reference data.
        reference_well_ids: Original well ID values corresponding to the reference times.
        target_timestamps: Target timestamps to assign well IDs to.
        phase: Phase name for error messages.
        time_threshold: Maximum time difference (in seconds) for well ID assignment.
            If the closest reference time is farther than this, well ID is set to None.
            Default is 3600.0 seconds (1 hour).

    Returns:
        List of well IDs corresponding to the target timestamps. Values are None
        if no reference time is within the threshold.

    Raises:
        ValueError: If no reference times are provided.
    """
    if not reference_times:
        raise ValueError(f"No reference times provided for phase '{phase}'.")

    # Create a mapping of reference times to well IDs
    time_to_well_id = dict(zip(reference_times, reference_well_ids))

    # Convert to numpy array for vectorized operations
    reference_times_array = np.array(sorted(reference_times))

    interpolated_well_ids = []
    for timestamp in target_timestamps:
        # Find the closest reference time
        time_diffs = np.abs(reference_times_array - timestamp)
        closest_idx = np.argmin(time_diffs)
        closest_time = reference_times_array[closest_idx]
        min_diff = time_diffs[closest_idx]

        # Assign well ID if within threshold, otherwise None
        if min_diff <= time_threshold:
            interpolated_well_ids.append(time_to_well_id[closest_time])
        else:
            interpolated_well_ids.append(None)

    return interpolated_well_ids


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
    4. Interpolates flowrates to the common time base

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
        reference_well_ids = [flowdata.well_id for flowdata in flowdata_list]
        reference_segment_ids = [flowdata.segment for flowdata in flowdata_list]

        interpolated_flowrates = _interpolate_flowrates(
            reference_times=reference_times,
            reference_flowrates=reference_flowrates,
            target_timestamps=common_reference_time,
            phase=phase,
        )

        interpolated_segment_ids = _interpolate_segments(
            reference_times=reference_times,
            reference_segments=reference_segment_ids,
            target_timestamps=common_reference_time,
            phase=phase,
        )

        interpolated_well_ids = _interpolate_well_ids(
            reference_times=reference_times,
            reference_well_ids=reference_well_ids,
            target_timestamps=common_reference_time,
            phase=phase,
        )

        # Create new FlowData objects with interpolated values
        # Note: FlowData validator will raise ValueError if any flowrate is NaN/infinite
        reference_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=common_reference_time[idx],
                flowrate=interpolated_flowrates[idx],
                well_id=interpolated_well_ids[idx],
                segment=interpolated_segment_ids[idx],
            )
            for idx in range(len(common_reference_time))
        ]

    return reference_flowdata


def load_mpfloop_reference(
    mpfloop_files: list[DataFile], start_time: str, stop_time: str
) -> pl.DataFrame:
    """
    Load all available reference data from the mpflow loop Blob storage into polars
    dataframe. Then, the data frame is filtered for values from 'start_time' to 'end_time'.

    Args:
        mpfloop_files: List of DataFile objects where the mpfloop data is stored
        start_time: Start time of measurement
        stop_time: Stop time of measurement

    Returns:
        Dataframe object with mpfloop reference data
    """

    if not len(mpfloop_files):
        return pl.DataFrame({"Time": []})

    data_list = []

    for mpfloop_file in mpfloop_files:
        with mpfloop_file.get() as f:
            data_list.append(pl.read_csv(f, encoding=MPFLOOP_REFERENCE_ENCODING))

    full_data = pl.concat(data_list)

    full_data = full_data.with_columns(
        pl.col("Time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S%.f", strict=False)
    )

    full_data = full_data.sort("Time", descending=False, nulls_last=True)

    return full_data.filter((pl.col("Time") >= start_time) & (pl.col("Time") <= stop_time))


def load_camera_reference(
    camera_files: list[DataFile], start_time: str, stop_time: str
) -> pl.DataFrame:
    """
    Load the camera reference data that is stored in the 'camera_data_location'
    and return polars dataframe. The data frame is filtered for values from 'start_time'
    to 'end_time'.

    Args:
        camera_files: List of DataFile objects where the camera data is stored
        start_time: Start time of measurement
        stop_time: Stop time of measurement

    Returns:
        Dataframe object with camera reference data
    """
    if not len(camera_files):
        return pl.DataFrame({"Time": []})

    times = []
    blobs = []
    experiments = []
    filenames = []
    for camera_file in camera_files:
        blobs.append(os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"]))
        times.append(Path(camera_file.filename).stem.split("raw_file_")[1])
        experiments.append(Path(camera_file.storage.base_path).parts[-1])
        filenames.append(camera_file.filename)

    full_data = pl.DataFrame(
        {"Time": times, "Blobs": blobs, "Experiment": experiments, "Filename": filenames}
    )

    full_data = full_data.with_columns(
        pl.col("Time").str.strptime(pl.Datetime, format="%Y_%m_%d_%H_%M_%S%.f", strict=False)
    )

    full_data = full_data.sort("Time", descending=False, nulls_last=True)

    return full_data.filter((pl.col("Time") >= start_time) & (pl.col("Time") <= stop_time))


def save_mpfloop_reference(
    base_path: Path,
    mpfloop_reference: pl.DataFrame,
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
    with open(file_path, mode="a" if not write_header else "w", encoding=encoding) as f:
        mpfloop_reference.write_csv(f, include_header=write_header)

    logger.info(f"Reference data saved to {file_path}.")


def save_camera_reference(
    base_path: Path,
    camera_reference: pl.DataFrame,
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
    with open(file_path, mode="a" if not write_header else "w") as f:
        camera_reference.write_csv(f, include_header=write_header)

    logger.info(f"Camera data saved to {file_path}.")
