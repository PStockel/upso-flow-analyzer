"""Module for loading and processing well test data from files, aligning it with field mapping
configurations, and preparing it for analysis."""

import logging
from pathlib import Path

import polars as pl

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.configs import LoadRawWellTestConfig
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.schema import (
    AVERAGE_CASING_PRESS_COLUMNS,
    AVERAGE_TUBING_PRESS_COLUMNS,
    PRODUCTION_COLUMNS,
    SEPARATOR_NAME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_START_TIME_COLUMN,
    WELLTEST_STOP_TIME_COLUMN,
)
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.polarsutils import load_columns_from_tabular_file, load_tabular_file


def load_raw_welltest_files(
    reference_storage: DataStorage,
    field_mapping: FieldMapping,
    config: LoadRawWellTestConfig,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Load raw volume data from a file path or blob storage
    and parse the files to a pandas DataFrame.
    The function collects files based on the provided configuration, loads the data from these
    files, and aligns the well and separator names with the field mapping configuration.

    Args:
        reference_storage: Data storage object to read from.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.
        config: Configuration for loading raw well test data, including parameters for file
            collection and column mapping.
        logger: Logger for logging information during the loading process.

    Returns:
        A DataFrame containing the loaded and processed well test data.
    """

    reference_files = collect_files(
        data_storage=reference_storage,
        sub_directory="",
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=logger,
    )

    df = load_raw_welltest_data_from_files(
        data_storage=reference_storage,
        reference_files=reference_files,
        field_mapping=field_mapping,
        config=config,
        logger=logger,
    )
    return df


def load_welltest_files(
    reference_storage: DataStorage,
    field_mapping: FieldMapping,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """
    Load welltest data from tabular files (PARQUET)

    Args:
        reference_storage: Data storage object to read from.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.
        logger: Logger for logging information.

    Returns:
        A Polars DataFrame with the well test data.
    """
    try:
        welltest_files = collect_files(
            data_storage=reference_storage,
            sub_directory=Dirnames.cleaned_welltest,
            filter_str="welltest",
            file_extension=".parquet",
            logger=logger,
        )
    except FileNotFoundError:
        if logger:
            logger.warning(
                "No existing welltest report found. Returning empty DataFrame and units."
            )
        return pl.DataFrame(), {}

    if logger:
        logger.info(f"Found welltest report with filename {welltest_files[0]} ")

    if len(welltest_files) > 1:
        logger.warning(
            f"Multiple welltest files found ({len(welltest_files)}). "
            "Only the first file will be loaded."
        )

    df = load_welltest_data_from_files(
        data_storage=reference_storage,
        welltest_files=welltest_files,
        logger=logger,
    )

    if logger:
        logger.info(f"Loaded {len(df)} records from welltest data files")

    return df


def get_units_from_welltest_df(welltest_df: pl.DataFrame) -> dict[str, str]:
    """
    Extract units for oil, water, and gas production from the welltest DataFrame.
    This function assumes that the units are specified in the column names or metadata.

    Args:
        welltest_df: DataFrame containing the well test data, with production columns that
            include units in their names.
    Returns:
        A dictionary mapping phase names ("oil", "water", "gas") to their respective units.
    """

    # Placeholder implementation - replace with actual logic to extract units
    production_columns = [col for col in welltest_df.columns if "production" in col.lower()]
    units = {}
    for col in production_columns:
        if "oil" in col.lower():
            units["oil"] = col.strip().split("_")[-1]
        elif "water" in col.lower():
            units["water"] = col.strip().split("_")[-1]
        elif "gas" in col.lower():
            units["gas"] = col.strip().split("_")[-1]
    return units


def _align_well_names_with_field_mapping(
    welltest_dataframe: pl.DataFrame,
    field_mapping: FieldMapping,
    logger: logging.Logger,
) -> pl.DataFrame:
    """Align the columns of the well test DataFrame with the field mapping configuration.

    This function renames the well names in the DataFrame according to the field mapping
    configuration, using partial name matching. It logs warnings for any well names that
    cannot be matched to the field mapping.

    Args:
        welltest_dataframe: DataFrame containing the raw well test data.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.
        logger: Logger for logging information during the alignment process.

    Returns:
        A DataFrame with well names aligned according to the field mapping configuration.
    """
    aligned_df = welltest_dataframe.clone()

    # Build mapping dictionary from partial_name to standardized name
    partial_to_standard = {}
    for well_mapping in field_mapping.wells.values():
        if well_mapping.partial_name:
            partial_to_standard[well_mapping.partial_name] = well_mapping.name

    # Get unique well names from the dataframe
    unique_well_names = aligned_df[WELL_NAME_COLUMN].drop_nulls().unique().to_list()

    # Track unmatched wells forlogging
    unmatched_wells = set()

    # Create a mapping for renaming
    rename_mapping = {}
    for well_name in unique_well_names:
        matched = False
        # Try to find a match using partial name
        for partial_name, standard_name in partial_to_standard.items():
            if partial_name.lower() in str(well_name).lower():
                rename_mapping[well_name] = standard_name
                matched = True
                logger.info(f"Matched well '{well_name}' to standard name '{standard_name}'")
                break

        if not matched:
            unmatched_wells.add(well_name)

    # Log warnings for unmatched wells
    if unmatched_wells:
        for well_name in sorted(unmatched_wells):
            logger.warning(
                f"Could not find matching field mapping for well: '{well_name}'. "
                f"Available partial names: {list(partial_to_standard.keys())}"
            )

    # Apply the renaming
    if rename_mapping:
        aligned_df = aligned_df.with_columns(pl.col(WELL_NAME_COLUMN).replace(rename_mapping))
        logger.info(f"Aligned {len(rename_mapping)} well names with field mapping")

    return aligned_df


def _align_separator_names_with_field_mapping(
    welltest_dataframe: pl.DataFrame,
    field_mapping: FieldMapping,
    logger: logging.Logger,
) -> pl.DataFrame:
    """Align separator names in the well test DataFrame with the field mapping configuration.

    This function renames the separator names in the DataFrame according to the field mapping
    configuration, using partial name matching. It logs warnings for any separator names that
    cannot be matched to the field mapping.

    Args:
        welltest_dataframe: DataFrame containing the raw well test data.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.
        logger: Logger for logging information during the alignment process.

    Returns:
        A DataFrame with separator names aligned according to the field mapping configuration.
    """
    aligned_df = welltest_dataframe.clone()

    # Build mapping dictionary from partial_name to standardized name
    partial_to_standard = {}
    for separator_mapping in field_mapping.separators.values():
        if separator_mapping.partial_name:
            partial_to_standard[separator_mapping.partial_name] = separator_mapping.name

    # Get unique separator names from the dataframe
    unique_separator_names = aligned_df[SEPARATOR_NAME_COLUMN].drop_nulls().unique().to_list()

    # Track unmatched separators for logging
    unmatched_separators = set()

    # Create a mapping for renaming
    rename_mapping = {}
    for separator_name in unique_separator_names:
        matched = False
        # Try to find a match using partial name
        for partial_name, standard_name in partial_to_standard.items():
            if partial_name.lower() in str(separator_name).lower():
                rename_mapping[separator_name] = standard_name
                matched = True
                logger.info(
                    f"Matched separator '{separator_name}' to standard name '{standard_name}'"
                )
                break

        if not matched:
            unmatched_separators.add(separator_name)

    # Log warnings for unmatched separators
    if unmatched_separators:
        rows_before = len(aligned_df)
        for separator_name in sorted(unmatched_separators):
            logger.warning(
                f"Could not find matching field mapping for separator: '{separator_name}'. "
                f"Available partial names: {list(partial_to_standard.keys())}. "
                f"Removing rows with this separator."
            )
        # Filter out rows with unmatched separator names
        aligned_df = aligned_df.filter(~pl.col(SEPARATOR_NAME_COLUMN).is_in(unmatched_separators))
        rows_removed = rows_before - len(aligned_df)
        logger.info(f"Removed {rows_removed} rows with unmatched separator names")

    # Apply the renaming
    if rename_mapping:
        aligned_df = aligned_df.with_columns(pl.col(SEPARATOR_NAME_COLUMN).replace(rename_mapping))
        logger.info(f"Aligned {len(rename_mapping)} separator names with field mapping")

    return aligned_df


def _load_existing_welltest_data(
    data_storage: DataStorage,
    file_path: Path,
    file_extension: str,
    logger: logging.Logger,
) -> pl.DataFrame:
    """Load existing welltest data from file if it exists.

    Args:
        data_storage: Data storage object to read from.
        file_path: Path to the welltest file.
        file_extension: File extension (e.g., ".csv", ".parquet").
        logger: Logger for logging information.

    Returns:
        DataFrame containing existing data, or empty DataFrame if file doesn't exist.
    """
    if not data_storage.exists(file_path):
        return pl.DataFrame()

    try:
        with data_storage.get(file_path) as file:
            ext = file_extension.lower().lstrip(".")
            if ext == "csv":
                df = pl.read_csv(file)
            elif ext == "parquet":
                df = pl.read_parquet(file)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")
        logger.info(f"Loaded {len(df)} existing records from {file_path}")
        return df
    except Exception as error:
        logger.warning(f"Could not load existing data from {file_path}: {error}")
        return pl.DataFrame()


def _merge_welltest_data(
    existing_df: pl.DataFrame,
    reference_data: pl.DataFrame,
    logger: logging.Logger,
) -> pl.DataFrame:
    """Merge existing and new welltest data, updating matching records.

    Records are matched by well_name, start_time, and stop_time. Matching records
    in existing data are replaced with new data.

    Args:
        existing_df: Existing welltest data.
        reference_data: New welltest data to merge.
        logger: Logger for logging information.

    Returns:
        Combined DataFrame with updated and new records.
    """
    if existing_df.is_empty():
        logger.info(f"Creating new file with {len(reference_data)} records")
        return reference_data.clone()

    # Define key columns for matching records
    key_columns = [
        WELL_NAME_COLUMN,
        WELLTEST_START_TIME_COLUMN,
        WELLTEST_STOP_TIME_COLUMN,
        SEPARATOR_NAME_COLUMN,
    ]

    # Ensure key columns exist in reference data
    missing_keys_ref = [col for col in key_columns if col not in reference_data.columns]
    if missing_keys_ref:
        raise ValueError(f"Reference data missing key columns: {missing_keys_ref}")

    # Check if key columns exist in existing data
    missing_keys_existing = [col for col in key_columns if col not in existing_df.columns]
    if missing_keys_existing:
        logger.warning(
            f"Existing data missing key columns: {missing_keys_existing}. "
            "Cannot merge by keys, will append all records."
        )
        # Use diagonal concat to combine dataframes with different schemas
        combined_df = pl.concat([existing_df, reference_data], how="diagonal", rechunk=True)
        logger.info(f"Appended {len(reference_data)} new records (total: {len(combined_df)})")
        return combined_df

    # Convert time columns to datetime for consistent comparison
    if WELLTEST_START_TIME_COLUMN in existing_df.columns:
        if existing_df[WELLTEST_START_TIME_COLUMN].dtype != pl.Datetime:
            existing_df = existing_df.with_columns(
                pl.col(WELLTEST_START_TIME_COLUMN).str.strptime(
                    pl.Datetime, format="%Y-%m-%d %H:%M:%S%Z", strict=False
                )
            )
    if WELLTEST_STOP_TIME_COLUMN in existing_df.columns:
        if existing_df[WELLTEST_STOP_TIME_COLUMN].dtype != pl.Datetime:
            existing_df = existing_df.with_columns(
                pl.col(WELLTEST_STOP_TIME_COLUMN).str.strptime(
                    pl.Datetime, format="%Y-%m-%d %H:%M:%S%Z", strict=False
                )
            )

    # Create composite key for matching
    existing_df = existing_df.with_columns(
        (
            pl.col(WELL_NAME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(WELLTEST_START_TIME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(WELLTEST_STOP_TIME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(SEPARATOR_NAME_COLUMN).cast(pl.Utf8)
        ).alias("_merge_key")
    )
    reference_data = reference_data.with_columns(
        (
            pl.col(WELL_NAME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(WELLTEST_START_TIME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(WELLTEST_STOP_TIME_COLUMN).cast(pl.Utf8)
            + "_"
            + pl.col(SEPARATOR_NAME_COLUMN).cast(pl.Utf8)
        ).alias("_merge_key")
    )

    # Remove existing records that will be updated
    updated_keys = reference_data["_merge_key"].unique().to_list()
    records_to_update = existing_df.filter(pl.col("_merge_key").is_in(updated_keys)).height
    existing_df = existing_df.filter(~pl.col("_merge_key").is_in(updated_keys))

    # Combine existing (minus updated) with new data
    # Use diagonal concat to handle dataframes with different columns
    combined_df = pl.concat([existing_df, reference_data], how="diagonal", rechunk=True)

    # Remove the temporary merge key
    combined_df = combined_df.drop("_merge_key")

    new_records = len(reference_data) - records_to_update
    logger.info(f"Updated {records_to_update} records, added {new_records} new records")

    return combined_df


def load_raw_welltest_data_from_files(
    data_storage: DataStorage,
    reference_files: list[DataFile],
    field_mapping: FieldMapping,
    config: LoadRawWellTestConfig,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Load raw reference data from tabular files (CSV or XLSX), optionally
    splitting them into logical groups.
    If an Excel file has only one sheet, the group prefix is the file stem;
    otherwise, the sheet name is appended.

    Args:
        data_storage: DataStorage instance to read the files.
        reference_files: List of DataFile instances representing the reference files.
        field_mapping: FieldMapping instance for aligning well and separator names.
        config: LoadRawWellTestConfig instance containing configuration for loading.
        logger: Logger instance for logging messages.

    Returns:
        A Polars DataFrame containing the loaded welltest data.
    """

    welltest_df = pl.DataFrame()

    for reference_file in reference_files:
        columns = {
            WELLTEST_START_TIME_COLUMN: config.start_time_column,
            WELLTEST_STOP_TIME_COLUMN: config.end_time_column,
            WELL_NAME_COLUMN: config.well_name_column,
            SEPARATOR_NAME_COLUMN: config.separator_name_column,
            f"{PRODUCTION_COLUMNS['oil']}_{config.oil_unit}": config.oil_production_column,
            f"{PRODUCTION_COLUMNS['water']}_{config.water_unit}": config.water_production_column,
            f"{PRODUCTION_COLUMNS['gas']}_{config.gas_unit}": config.gas_production_column,
            f"{AVERAGE_CASING_PRESS_COLUMNS}_{
                config.casing_pressure_unit
            }": config.casing_pressure_column,
            f"{AVERAGE_TUBING_PRESS_COLUMNS}_{
                config.tubing_pressure_unit
            }": config.tubing_pressure_column,
        }

        welltest_df = pl.concat(
            [
                welltest_df,
                load_columns_from_tabular_file(
                    data_storage=data_storage,
                    file_path=reference_file.filepath,
                    header=config.header,
                    column_dict=columns,
                ),
            ],
            rechunk=True,
        )

    welltest_df = _align_well_names_with_field_mapping(
        welltest_dataframe=welltest_df, field_mapping=field_mapping, logger=logger
    )
    welltest_df = _align_separator_names_with_field_mapping(
        welltest_dataframe=welltest_df, field_mapping=field_mapping, logger=logger
    )
    return welltest_df


def load_welltest_data_from_files(
    data_storage: DataStorage,
    welltest_files: list[DataFile],
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Load (cleaned) welltest data from tabular files (PARQUET)

    Args:
        data_storage: DataStorage instance to read the files.
        welltest_files: List of DataFile instances representing the welltest files.
        logger: Logger instance for logging messages.

    Returns:
        A Polars DataFrame containing the loaded welltest data.
    """

    welltest_df = pl.DataFrame()

    for welltest_file in welltest_files:
        welltest_df = pl.concat(
            [
                welltest_df,
                load_tabular_file(
                    data_storage=data_storage,
                    file_path=welltest_file.filepath,
                    header=[0],
                ),
            ],
            rechunk=True,
        )

    return welltest_df


def combine_and_save_welltest_data(
    data_storage: DataStorage,
    reference_data: pl.DataFrame,
    field_mapping: FieldMapping,
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    sub_directory: str | Path = "",
) -> pl.DataFrame:
    """
    Store welltest DataFrame, merging  with existing data if file exists.

    This function loads existing welltest data from the file if it exists, then merges it with
    the new data. If records with matching well_name, start_time, and stop_time exist, they are
    updated with the new data. Otherwise, new records are appended.

    Output naming convention: "welltest_{field_id}.{file_extension}"

    Args:
        data_storage: Data storage object to save the files.
        reference_data: DataFrame to save.
        field_mapping: Field mapping configuration containing field_id.
        file_extension: File extension for the output files (e.g., ".csv", ".parquet").
        logger: Logger for logging information.
        sub_directory: Subdirectory path for saving files.
        job_name: Job name or path prefix for saving files.

    Returns:
        The combined DataFrame that was saved to the file.
    """

    file_path = Path(
        *[
            sub_directory,
            f"welltest_{field_mapping.field_name}.{file_extension}",
        ],
    )

    # Load existing data if file exists
    existing_df = _load_existing_welltest_data(
        data_storage=data_storage,
        file_path=file_path,
        file_extension=file_extension,
        logger=logger,
    )

    if reference_data.is_empty():
        return existing_df

    # Merge existing and new data
    combined_df = _merge_welltest_data(
        existing_df=existing_df,
        reference_data=reference_data,
        logger=logger,
    )

    # Save the combined data
    with data_storage.open_write_stream(file_path) as file:
        ext = file_extension.lower().lstrip(".")
        if ext == "csv":
            combined_df.write_csv(file)
        elif ext == "parquet":
            combined_df.write_parquet(file)
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")

    logger.info(f"Welltest data saved to {file_path} (total: {len(combined_df)} records)")

    return combined_df
