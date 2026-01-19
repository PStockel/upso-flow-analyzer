"""Base schema for dataframes."""

import pandera.polars as pa


class BaseSchema(pa.DataFrameModel):
    """Base schema which coerces dtypes and filters unknown columns."""

    class Config:  # noqa: D106
        strict = "filter"
        coerce = True
