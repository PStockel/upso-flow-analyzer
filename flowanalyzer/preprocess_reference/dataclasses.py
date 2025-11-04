"""Data classes for reference data group."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class ReferenceIndicesGroup:
    """
    Data class for holding reference data column indices and its unit.
    """

    column_indices: set[int] | None = None
    unit: str | None = None


@dataclass
class ReferenceDataGroup:
    """
    Data class for holding reference data and its unit.
    """

    data: pd.DataFrame
    unit: str | None = None
