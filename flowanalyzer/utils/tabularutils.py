"""
This module contains utility functions for processing tabular reference data
(CSV, XLSX, Parquet) using Polars.
"""

import io
from pathlib import Path

import pandas as pd
import polars as pl

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.core.constants import NULL_VALUES


def load_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
) -> pl.DataFrame:
    """
    Load and split a tabular file into multiple reference data groups.

    Args:
        data_storage: The data storage handler.
        file_path: The path to the file to load.
        header: The header row(s) for the DataFrame.

    Returns:
        A polars DataFrame with all-null rows removed.
    """
    dataframes = _load_tabular_file_to_dataframes(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )
    if not dataframes:
        raise ValueError(f"No valid dataframes loaded from {file_path}")
    elif len(dataframes) > 1:
        raise ValueError(
            f"Multiple sheets found in {file_path}, expected only one. "
            f"Sheets: {list(dataframes.keys())}"
        )
    df = next(iter(dataframes.values()))
    # Drop rows where all values are null
    df_clean = df.filter(~pl.all_horizontal(pl.all().is_null()))

    return df_clean


def load_columns_from_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
    column_dict: dict[str, int | str],
) -> pl.DataFrame:
    """
    Load specific columns from a tabular file using column indices or names.

    Args:
        data_storage: The data storage handler.
        file_path: The path to the file to load.
        header: The header row(s) for the DataFrame.
        column_dict: Dictionary mapping new column names to column indices or names.

    Returns:
        A polars DataFrame with selected and renamed columns, null rows removed.
    """
    dataframes = _load_tabular_file_to_dataframes(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )

    for df in dataframes.values():
        # Get valid column indices
        valid_indices = [
            i for i in column_dict.values() if i >= 0 and isinstance(i, int) and i < len(df.columns)
        ]

        if not valid_indices:
            continue

        # Select columns by index
        selected_columns = [df.columns[idx] for idx in valid_indices]
        df_selected = df.select(selected_columns)

        # Create mapping from old column names to new column names
        index_to_name = {idx: key for key, idx in column_dict.items() if idx in valid_indices}
        rename_map = {df.columns[idx]: index_to_name[idx] for idx in valid_indices}

        # Rename columns
        df_selected = df_selected.rename(rename_map)

        # Drop rows with any null values
        df_clean = df_selected.drop_nulls()

    return df_clean


def _load_tabular_file_to_dataframes(
    data_storage: DataStorage,
    filepath: Path,
    header: list[int] | None,
) -> dict[str, pl.DataFrame]:
    """
    Read a CSV, XLSX, or Parquet file from data_storage and return a dict of polars DataFrames.

    For Excel files with multiple sheets, returns one DataFrame per sheet.
    For single-sheet Excel, CSV, and Parquet files, returns a single-item dict.

    Args:
        data_storage: Storage handler providing a `.get(path)` context manager.
        filepath: Full path to the file containing suffix. e.g. "path_to_file/reference.csv".
        header: Header row(s) for reading operations (0-indexed).

    Returns:
        Dict mapping names to polars DataFrames.
    """
    suffix = filepath.suffix.lower()
    group_prefix = filepath.stem.lower()
    dataframes: dict[str, pl.DataFrame] = {}
    skip_rows = header[0] if header else 0

    with data_storage.get(filepath) as file:
        if suffix == ".xlsx":
            # Try using polars native Excel reader first (faster)
            try:
                # Note: pl.read_excel requires calamine engine and reads one sheet at a time
                df = pl.read_excel(
                    file,
                    sheet_id=0,
                    engine="calamine",
                    read_options={"skip_rows": skip_rows},
                )

                # Apply null value replacements for string columns
                for col in df.columns:
                    if df[col].dtype == pl.Utf8:
                        df = df.with_columns(pl.col(col).replace(NULL_VALUES, None))

                dataframes[group_prefix] = df

            except Exception:
                # Fallback to pandas for complex Excel files (multi-sheet, multi-index headers)
                file.seek(0)
                excel = pd.ExcelFile(file, engine="openpyxl")
                sheet_names = excel.sheet_names

                if not sheet_names:
                    raise ValueError(f"No sheets found in {filepath}")

                # If only one sheet → use file stem as key
                if len(sheet_names) == 1:
                    sheet_name = sheet_names[0]
                    df_pandas = _parse_single_sheet_pandas(
                        file, sheet_name, header, na_values=NULL_VALUES
                    )
                    dataframes[group_prefix] = pl.from_pandas(df_pandas)
                else:
                    for sheet_name in sheet_names:
                        df_pandas = _parse_single_sheet_pandas(
                            file, sheet_name, header, na_values=NULL_VALUES
                        )
                        dataframes[f"{group_prefix}_{sheet_name.lower()}"] = pl.from_pandas(
                            df_pandas
                        )

        elif suffix == ".csv":
            df = pl.read_csv(
                file,
                has_header=True,
                skip_rows=skip_rows,
                null_values=NULL_VALUES,
            )
            dataframes[group_prefix] = df

        elif suffix == ".parquet":
            df = pl.read_parquet(file)
            dataframes[group_prefix] = df

        else:
            raise ValueError(f"Unsupported file type: {filepath}")

    return dataframes


def _parse_single_sheet_pandas(
    bio: io.BytesIO,
    sheet_name: str,
    header: list[int] | None,
    na_values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Reads a specific sheet from an Excel file with header detection if header is not provided.

    Note: Uses pandas for complex Excel files. Returns pandas DataFrame for conversion to polars.

    Args:
        bio: BytesIO buffer containing Excel file.
        sheet_name: Name of the sheet to read.
        header: Header row indices, or None for auto-detection.
        na_values: List of strings to recognize as null values.

    Returns:
        A pandas DataFrame.
    """
    # Reset the buffer to the beginning for each read
    bio.seek(0)

    if header is not None:
        df = pd.read_excel(
            bio,
            sheet_name=sheet_name,
            header=header,
            engine="openpyxl",
            na_values=na_values,
            keep_default_na=True,
        )
    else:
        raw_df = pd.read_excel(bio, sheet_name=sheet_name, header=None, engine="openpyxl")
        detected = _auto_detect_header_rows_pandas(raw_df)

        if detected:
            bio.seek(0)
            df = pd.read_excel(
                bio,
                sheet_name=sheet_name,
                header=detected,
                engine="openpyxl",
                na_values=na_values,
                keep_default_na=True,
            )
        else:
            df = raw_df

    # Flatten MultiIndex if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [": ".join([str(c) for c in col if pd.notna(c)]) for col in df.columns.values]

    return df


def _auto_detect_header_rows_pandas(
    df: pd.DataFrame,
    max_rows_to_check: int = 5,
    str_like_threshold: float = 0.7,
    num_like_threshold: float = 0.3,
) -> list[int]:
    """
    Detect likely header rows in a raw DataFrame by inspecting first N rows.
    Returns the row indices (0-based) that likely make up the header.

    Note: Uses pandas for Excel header detection (fallback for complex files).

    Args:
        df: Raw pandas DataFrame.
        max_rows_to_check: Maximum number of rows to inspect.
        str_like_threshold: Minimum ratio of string-like cells for header row.
        num_like_threshold: Maximum ratio of numeric-like cells for header row.

    Returns:
        List of row indices (0-based) that are likely header rows.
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


def get_time_range_tag(time_col: pl.Series) -> str:
    """
    Get the time range from a time column.

    Args:
        time_col: A polars Series containing timestamps.

    Returns:
        A string representing the time range in the format "YYYY-MM-DDTHHMM-YYYY-MM-DDTHHMM".
    """
    # Convert to datetime if not already, handling parsing errors
    try:
        if time_col.dtype != pl.Datetime:
            time_col = time_col.str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    except Exception:
        # If conversion fails, try coercion
        time_col = time_col.cast(pl.Datetime, strict=False)

    # Drop null values
    time_col = time_col.drop_nulls()

    if len(time_col) > 0:
        first_ts = time_col[0]
        last_ts = time_col[-1]

        # Format timestamps
        first_str = first_ts.strftime("%Y-%m-%dT%H%M")
        last_str = last_ts.strftime("%Y-%m-%dT%H%M")

        time_range_tag = f"{first_str}-{last_str}"
    else:
        time_range_tag = "no_valid_timestamps"

    return time_range_tag


def pandas_to_polars(df: pd.DataFrame) -> pl.DataFrame:
    """
    Convert a pandas DataFrame to a polars DataFrame.

    Args:
        df: A pandas DataFrame.

    Returns:
        A polars DataFrame.
    """
    return pl.from_pandas(df)


def polars_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """
    Convert a polars DataFrame to a pandas DataFrame.

    Args:
        df: A polars DataFrame.

    Returns:
        A pandas DataFrame.
    """
    return df.to_pandas()
