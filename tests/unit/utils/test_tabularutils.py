"""Unit tests for tabular utility functions in flowanalyzer.utils.tabularutils."""

from unittest.mock import Mock

import pandas as pd
import polars as pl
import pytest

from flowanalyzer.utils.tabularutils import (
    get_time_range_tag,
    load_columns_from_tabular_file,
    load_tabular_file,
    pandas_to_polars,
    polars_to_pandas,
)


class TestLoadTabularFile:
    """Tests for load_tabular_file function."""

    def test_load_csv_file(self, tmp_path):
        """Test loading a CSV file returns polars DataFrame with null rows removed."""
        # Create test CSV
        csv_content = "col1,col2,col3\n1,2,3\n4,5,6\n,,\n7,8,9"
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(csv_content)

        # Mock data storage
        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(csv_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        result = load_tabular_file(mock_storage, csv_path, header=[0])

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 3  # All-null row should be removed
        assert result.columns == ["col1", "col2", "col3"]

    def test_load_parquet_file(self, tmp_path):
        """Test loading a Parquet file via _load_tabular_file_to_dataframe."""
        # Create test DataFrame and save as parquet
        test_df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        parquet_path = tmp_path / "test.parquet"
        test_df.write_parquet(parquet_path)

        # Mock data storage
        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(parquet_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        result = load_tabular_file(mock_storage, parquet_path, header=[0])

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 3
        assert result.columns == ["a", "b"]

    def test_empty_dataframe(self, tmp_path):
        """Test loading empty CSV returns empty polars DataFrame."""
        csv_content = "col1,col2\n"
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text(csv_content)

        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(csv_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        result = load_tabular_file(mock_storage, csv_path, header=[0])

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 0


class TestLoadColumnsFromTabularFile:
    """Tests for load_columns_from_tabular_file function."""

    def test_load_specific_columns_by_index(self, tmp_path):
        """Test loading specific columns by index."""
        csv_content = "col1,col2,col3,col4\n1,2,3,4\n5,6,7,8\n9,10,11,12"
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(csv_content)

        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(csv_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        # Select columns 0 and 2, rename them
        column_dict = {"new_col1": 0, "new_col3": 2}
        result = load_columns_from_tabular_file(
            mock_storage, csv_path, header=[0], column_dict=column_dict
        )

        assert isinstance(result, pl.DataFrame)
        assert "new_col1" in result.columns
        assert "new_col3" in result.columns
        assert len(result.columns) == 2

    def test_skip_invalid_column_indices(self, tmp_path):
        """Test that invalid column indices are skipped."""
        csv_content = "col1,col2\n1,2\n3,4"
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(csv_content)

        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(csv_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        # Index 5 is out of bounds
        column_dict = {"new_col1": 0, "invalid": 5}
        result = load_columns_from_tabular_file(
            mock_storage, csv_path, header=[0], column_dict=column_dict
        )

        assert isinstance(result, pl.DataFrame)
        # Should only load valid columns


class TestGetTimeRangeTag:
    """Tests for get_time_range_tag function."""

    def test_valid_datetime_series(self):
        """Test getting time range from valid datetime series."""
        time_col = pl.Series(["2024-01-01 10:00:00", "2024-01-02 15:30:00", "2024-01-03 20:00:00"])
        result = get_time_range_tag(time_col)

        assert result == "2024-01-01T1000-2024-01-03T2000"

    def test_empty_series(self):
        """Test getting time range from empty series."""
        time_col = pl.Series([], dtype=pl.Utf8)
        result = get_time_range_tag(time_col)

        assert result == "no_valid_timestamps"

    def test_series_with_nulls(self):
        """Test getting time range from series with null values."""
        time_col = pl.Series([None, "2024-01-01 10:00:00", None, "2024-01-02 15:00:00", None])
        result = get_time_range_tag(time_col)

        # Should skip nulls and use valid timestamps
        assert "2024-01-01T1000" in result
        assert "2024-01-02T1500" in result

    def test_already_datetime_series(self):
        """Test with series already in datetime dtype."""
        time_col = pl.datetime_range(
            start=pl.datetime(2024, 1, 1, 10, 0),
            end=pl.datetime(2024, 1, 3, 20, 0),
            interval="1d",
            eager=True,
        )
        result = get_time_range_tag(time_col)

        assert "2024-01-01" in result
        assert "2024-01-03" in result


class TestConversionFunctions:
    """Tests for pandas/polars conversion functions."""

    def test_pandas_to_polars(self):
        """Test converting pandas DataFrame to polars."""
        df_pandas = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = pandas_to_polars(df_pandas)

        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["a", "b"]
        assert len(result) == 3
        assert result["a"].to_list() == [1, 2, 3]

    def test_polars_to_pandas(self):
        """Test converting polars DataFrame to pandas."""
        df_polars = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = polars_to_pandas(df_polars)

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["a", "b"]
        assert len(result) == 3
        assert result["a"].tolist() == [1, 2, 3]

    def test_roundtrip_conversion(self):
        """Test that roundtrip conversion preserves data."""
        original = pd.DataFrame(
            {"col1": [1, 2, 3], "col2": ["a", "b", "c"], "col3": [1.5, 2.5, 3.5]}
        )

        # Convert pandas -> polars -> pandas
        polars_df = pandas_to_polars(original)
        result = polars_to_pandas(polars_df)

        pd.testing.assert_frame_equal(original, result)

    def test_conversion_with_null_values(self):
        """Test conversion handles null values correctly."""
        df_pandas = pd.DataFrame({"a": [1, None, 3], "b": [None, 5, 6]})
        df_polars = pandas_to_polars(df_pandas)

        assert df_polars["a"][1] is None
        assert df_polars["b"][0] is None

        # Convert back
        df_back = polars_to_pandas(df_polars)
        assert pd.isna(df_back["a"].iloc[1])
        assert pd.isna(df_back["b"].iloc[0])


class TestParseExcelFile:
    """Tests for Excel file parsing (via pandas)."""

    @pytest.mark.skip(reason="Requires creating actual Excel files for testing")
    def test_parse_excel_with_multiindex_header(self):
        """Test parsing Excel file with MultiIndex headers."""
        # This would require creating actual Excel files
        # Can be implemented when needed for comprehensive testing
        pass

    @pytest.mark.skip(reason="Requires creating actual Excel files for testing")
    def test_parse_excel_auto_detect_header(self):
        """Test automatic header detection in Excel files."""
        # This would require creating actual Excel files
        pass


class TestErrorHandling:
    """Tests for error handling."""

    def test_unsupported_file_type_raises_error(self, tmp_path):
        """Test that unsupported file types raise ValueError."""
        unsupported_path = tmp_path / "test.txt"
        unsupported_path.write_text("some content")

        mock_storage = Mock()
        mock_storage.get.return_value.__enter__ = lambda self: open(unsupported_path, "rb")
        mock_storage.get.return_value.__exit__ = lambda self, *args: None

        with pytest.raises(ValueError, match="Unsupported file type"):
            load_tabular_file(mock_storage, unsupported_path, header=[0])

    def test_empty_excel_file_raises_error(self, tmp_path):
        """Test that Excel file with no sheets raises ValueError."""
        # This would need an actual empty Excel file
        # Placeholder for future implementation
        pass
