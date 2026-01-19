"""Unit tests for BaseSchema."""

import pandera.polars as pa
import polars as pl
import pytest

from flowanalyzer.data.schemas.base_schema import BaseSchema


class ConcreteSchema(BaseSchema):
    """Concrete implementation of BaseSchema for testing."""

    column_a: pl.Int32 = pa.Field(nullable=True)
    column_b: str


def test_base_schema_coerces_types():
    """Test that BaseSchema coerces types automatically."""
    df = pl.DataFrame(
        {
            "column_a": ["1", "2", None],  # strings that should be coerced to int
            "column_b": ["a", "b", "c"],
        }
    )

    validated_df = ConcreteSchema.validate(df)

    assert validated_df["column_a"].dtype == pl.Int32
    assert validated_df["column_b"].dtype == pl.Utf8


def test_base_schema_filters_unknown_columns():
    """Test that BaseSchema filters out unknown columns (strict='filter')."""
    df = pl.DataFrame(
        {
            "column_a": [1, 2, 3],
            "column_b": ["a", "b", "c"],
            "column_c": [10.5, 20.5, 30.5],  # unknown column
            "column_d": [True, False, True],  # unknown column
        }
    )

    validated_df = ConcreteSchema.validate(df)

    # Only known columns should remain
    assert validated_df.columns == ["column_a", "column_b"]
    assert validated_df.shape == (3, 2)


def test_base_schema_preserves_data():
    """Test that BaseSchema preserves data correctly."""
    df = pl.DataFrame(
        {
            "column_a": [1, 2, 3],
            "column_b": ["x", "y", "z"],
        }
    )

    validated_df = ConcreteSchema.validate(df)

    assert validated_df["column_a"].to_list() == [1, 2, 3]
    assert validated_df["column_b"].to_list() == ["x", "y", "z"]


def test_base_schema_coerces_numeric_types():
    """Test that BaseSchema coerces numeric types correctly."""
    df = pl.DataFrame(
        {
            "column_a": [1.0, 2.9, 3.1],  # floats that should be coerced to int
            "column_b": ["a", "b", "c"],
        }
    )

    validated_df = ConcreteSchema.validate(df)

    assert validated_df["column_a"].dtype == pl.Int32
    assert validated_df["column_a"].to_list() == [1, 2, 3]


def test_base_schema_with_empty_dataframe():
    """Test BaseSchema with an empty DataFrame."""
    df = pl.DataFrame(
        {
            "column_a": [],
            "column_b": [],
        },
        schema={"column_a": pl.Int32, "column_b": pl.Utf8},
    )

    validated_df = ConcreteSchema.validate(df)

    assert validated_df.shape == (0, 2)
    assert validated_df.columns == ["column_a", "column_b"]


def test_base_schema_missing_required_column():
    """Test that missing required columns raise an error."""
    df = pl.DataFrame(
        {
            "column_a": [1, 2, 3],
            # missing column_b
        }
    )

    with pytest.raises(Exception):  # pandera raises SchemaError
        ConcreteSchema.validate(df)


def test_base_schema_with_only_unknown_columns():
    """Test BaseSchema behavior when DataFrame has only unknown columns."""
    df = pl.DataFrame(
        {
            "column_x": [1, 2, 3],
            "column_y": ["a", "b", "c"],
        }
    )

    with pytest.raises(Exception):  # pandera raises SchemaError due to missing required columns
        ConcreteSchema.validate(df)


def test_base_schema_filters_and_coerces():
    """Test that BaseSchema can filter and coerce simultaneously."""
    df = pl.DataFrame(
        {
            "column_a": ["10", "20", "30"],  # needs coercion
            "column_b": ["x", "y", "z"],
            "extra_column": [1, 2, 3],  # should be filtered
        }
    )

    validated_df = ConcreteSchema.validate(df)

    assert validated_df.columns == ["column_a", "column_b"]
    assert validated_df["column_a"].dtype == pl.Int32
    assert validated_df["column_a"].to_list() == [10, 20, 30]
