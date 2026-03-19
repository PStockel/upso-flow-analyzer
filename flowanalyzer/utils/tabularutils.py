"""
This module contains utility functions for processing tabular reference data (CSV, XLSX).
"""

import io
from pathlib import Path

import pandas as pd

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.core.dataclasses import (
    ReferenceDataGroup,
    ReferenceIndicesGroup,
)


def load_and_split_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
    column_groups: dict[str, ReferenceIndicesGroup],
) -> dict[str, ReferenceDataGroup]:
    """
    Load and split a tabular file into multiple reference data groups.
    Args:
        data_storage: The data storage handler.
        file_path: The path to the file to load.
        header: The header row(s) for the DataFrame.
        column_groups: The column groups to use for splitting.

    Returns:
        A dictionary mapping group names to their corresponding DataFrames.
    """
    dataframes = _load_tabular_file_to_dataframes(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )

    split_dict = {}
    for name, df in dataframes.items():
        split_dict.update(
            _split_dataframe_by_column_group(
                df=df,
                group_prefix=name,
                column_groups=column_groups,
            ),
        )
    return split_dict


def load_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
) -> dict[str, ReferenceDataGroup]:
    """
    Load and split a tabular file into multiple reference data groups.
    Args:
        data_storage: The data storage handler.
        file_path: The path to the file to load.
        header: The header row(s) for the DataFrame.
        columns: The columns to use for splitting.

    Returns:
        A dictionary mapping group names to their corresponding DataFrames.
    """
    df = _load_tabular_file_to_dataframe(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )
    df_clean = df.dropna(axis=0, how="all")

    return df_clean


def load_columns_from_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
    column_dict: dict[str, int | str],
) -> dict[str, ReferenceDataGroup]:
    """
    Load and split a tabular file into multiple reference data groups.
    Args:
        data_storage: The data storage handler.
        file_path: The path to the file to load.
        header: The header row(s) for the DataFrame.
        columns: The columns to use for splitting.

    Returns:
        A dictionary mapping group names to their corresponding DataFrames.
    """
    dataframes = _load_tabular_file_to_dataframes(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )

    for df in dataframes.values():
        valid_indices = [i for i in column_dict.values() if i < len(df.columns)]

        if not valid_indices:
            continue

        df_selected = df.iloc[:, valid_indices].copy()

        # Create a mapping from index position to column name
        index_to_name = {idx: key for key, idx in column_dict.items() if idx in valid_indices}
        new_column_names = [index_to_name[idx] for idx in valid_indices]

        # Rename the columns
        df_selected.columns = new_column_names

        df_clean = df_selected.dropna()

    return df_clean


def _load_tabular_file_to_dataframes(
    data_storage: DataStorage,
    filepath: Path,
    header: list[int] | None,
) -> dict[str, pd.DataFrame]:
    """
    Read a CSV or XLSX file from data_storage and return a dict of DataFrames.

    Args:
        data_storage: Storage handler providing a `.get(path)` context manager.
        filepath: Full path to the file containing suffix. e.g. "path_to_file/reference.csv"
        header: Header row(s) for pandas read operations.

    Returns:
        Dict mapping names to pandas DataFrames.
    """
    suffix = filepath.suffix.lower()
    group_prefix = filepath.stem.lower()
    dataframes: dict[str, pd.DataFrame] = {}

    with data_storage.get(filepath) as file:
        if suffix == ".xlsx":
            excel = pd.ExcelFile(file, engine="openpyxl")
            sheet_names = excel.sheet_names

            if not sheet_names:
                raise ValueError(f"No sheets found in {filepath}")

            # If only one sheet → use file stem as key
            if len(sheet_names) == 1:
                sheet_name = sheet_names[0]
                df = _parse_single_sheet(file, sheet_name, header)
                dataframes[group_prefix] = df
            else:
                for sheet_name in sheet_names:
                    df = _parse_single_sheet(file, sheet_name, header)
                    dataframes[f"{group_prefix}_{sheet_name.lower()}"] = df

        elif suffix == ".csv":
            df = pd.read_csv(file, header=header)
            dataframes[group_prefix] = df

        else:
            raise ValueError(f"Unsupported file type: {filepath}")

    return dataframes


def _load_tabular_file_to_dataframe(
    data_storage: DataStorage,
    filepath: Path,
    header: list[int] | None,
) -> pd.DataFrame:
    """
    Read a CSV or XLSX file from data_storage and return a DataFrame.

    Args:
        data_storage: Storage handler providing a `.get(path)` context manager.
        filepath: Full path to the file containing suffix. e.g. "path_to_file/reference.csv"
        header: Header row(s) for pandas read operations.

    Returns:
        Dict mapping names to pandas DataFrames.
    """
    suffix = filepath.suffix.lower()

    with data_storage.get(filepath) as file:
        if suffix == ".xlsx":
            excel = pd.ExcelFile(file, engine="openpyxl")
            sheet_names = excel.sheet_names

            if not sheet_names:
                raise ValueError(f"No sheets found in {filepath}")

            sheet_name = sheet_names[0]
            df = _parse_single_sheet(file, sheet_name, header)

        elif suffix == ".csv":
            df = pd.read_csv(file, header=header)
        elif suffix == ".parquet":
            df = pd.read_parquet(file)
        else:
            raise ValueError(f"Unsupported file type: {filepath}")

    return df


def _parse_single_sheet(
    bio: io.BytesIO,
    sheet_name: str,
    header: list[int],
) -> pd.DataFrame:
    """
    Reads a specific sheet from an Excel file with header detection if header is not provided.
    """
    # Reset the buffer to the beginning for each read
    bio.seek(0)

    if header is not None:
        df = pd.read_excel(bio, sheet_name=sheet_name, header=header, engine="openpyxl")
    else:
        raw_df = pd.read_excel(bio, sheet_name=sheet_name, header=None, engine="openpyxl")
        detected = _auto_detect_header_rows(raw_df)

        if detected:
            bio.seek(0)
            df = pd.read_excel(bio, sheet_name=sheet_name, header=detected, engine="openpyxl")
        else:
            df = raw_df

    # Flatten MultiIndex if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [": ".join([str(c) for c in col if pd.notna(c)]) for col in df.columns.values]

    return df


def _auto_detect_header_rows(
    df: pd.DataFrame,
    max_rows_to_check=5,
    str_like_threshold: float = 0.7,
    num_like_threshold: float = 0.3,
) -> list[int]:
    """
    Detect likely header rows in a raw DataFrame by inspecting first N rows.
    Returns the row indices (0-based) that likely make up the header.

    NOTE: This is a preliminary approach and needs to be improved for better accuracy.
    Suggest to use header parameter if known.
    """
    header_rows = []

    for i in range(min(max_rows_to_check, len(df))):
        row = df.iloc[i]

        # Check 1: % of string-like cells
        str_like_ratio = row.apply(lambda x: isinstance(x, str) or pd.isna(x)).mean()

        # Check 2: % of numeric-like cells
        num_like_ratio = row.apply(lambda x: isinstance(x, int | float) and not pd.isna(x)).mean()

        if str_like_ratio > str_like_threshold and num_like_ratio < num_like_threshold:
            header_rows.append(i)
        else:
            break  # stop at first data-like row

    return header_rows


def _split_dataframe_by_column_group(
    df: pd.DataFrame,
    group_prefix: str,
    column_groups: dict[str, ReferenceIndicesGroup],
) -> dict[str, ReferenceDataGroup]:
    """
    Split a DataFrame into multiple DataFrames based on specified column groups.
    Args:
        df (pd.DataFrame): The input DataFrame to split.
        group_prefix (str): The prefix to use for naming the output groups.
        column_groups (dict[str, ReferenceIndicesGroup]): The column groups to use for splitting.
    Returns:
        dict[str, ReferenceDataGroup]: A mapping of group names to their corresponding DataFrames.
    """
    data_per_group = {}

    if column_groups:
        for group_name, group_vals in column_groups.items():
            valid_indices = [i for i in group_vals.column_indices if i < len(df.columns)]

            if not valid_indices:
                continue

            df_group = df.iloc[:, valid_indices].copy()

            if group_name == "gaslift":
                df_clean = df_group.dropna(how="all", subset=df_group.columns[1:])
            else:
                df_clean = df_group.dropna()

            data_per_group[f"{group_prefix}_{group_name}"] = ReferenceDataGroup(
                data=df_clean,
                unit=group_vals.unit,
            )
    else:
        data_per_group[group_prefix] = ReferenceDataGroup(
            data=df,
        )

    return data_per_group


def get_time_range_tag(time_col: pd.Series) -> str:
    """
    Get the time range of a DataFrame from its time column.
    Args:
        time_col (pd.Series): The time column of the DataFrame.
    Returns:
        str: A string representing the time range in the format "YYYY-MM-DDTHHMM-YYYY-MM-DDTHHMM".
    """
    time_col = pd.to_datetime(time_col, errors="coerce").dropna()

    if not time_col.empty:
        first_ts = time_col.iloc[0]
        last_ts = time_col.iloc[-1]

        first_str = first_ts.strftime("%Y-%m-%dT%H%M")
        last_str = last_ts.strftime("%Y-%m-%dT%H%M")

        time_range_tag = f"{first_str}-{last_str}"
    else:
        time_range_tag = "no_valid_timestamps"
    return time_range_tag
