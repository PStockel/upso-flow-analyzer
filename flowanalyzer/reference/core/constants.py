"""Constants for preprocessing reference data."""

from collections.abc import Callable

import pandas as pd

PHASE_LIST: list[str] = ["water", "oil", "gas"]

STANDARD_TIMEZONE: str = "utc"
CUSTOM_TIMESTAMP_COLUMN: list[str] = ["t_stamp", "date", "time", "datetime"]

STANDARD_VOLUME_UNIT: str = "m3"
VOLUME_UNITS: list[str] = ["m3", "bbl", "mscf"]

STANDARD_VOLUME_COLUMN: str = "volume"
STANDARD_RATE_COLUMN: str = "flowrate"


STANDARD_WELLTEST_COLUMN_NAMES: dict[str, str] = {
    "start_time": "start_time",
    "end_time": "end_time",
    "well_name": "well_name",
    "oil_production": "oil_production",
    "water_production": "water_production",
    "gas_production1": "gas_production1",
    "gas_production2": "gas_production2",
}


OUTPUT_COLUMN_ORDER: list[str] = [
    "unix_timestamp",
    "start_unix_timestamp",
    "time",
    "volume",
    "flowrate",
]

### Unit conversion factors and converters ###
# Primitive conversion factors (scalars); extend as needed
SCALAR_FACTORS: dict[tuple[str, str], float] = {
    ("psi", "kpa"): 6.89476,
    ("bbl", "m3"): 0.158987,
}


# Non-linear or custom converters
CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    ("f", "c"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    # Gas volume conversion at standard conditions:
    # (mscf at 60°F, 14.696 psia to cubic meters at 100°F and 114.696 psia)
    # TODO: conversion should depend on actual pressure and temperature
    ("mscf", "m3"): lambda s: (
        s.astype(float) * 1000 * (14.696 / 114.696) * ((100 + 459.67) / (60 + 459.67)) * 0.0283168
    ),
    ("m3", "mscf"): lambda s: (
        s.astype(float) / (1000 * (14.696 / 114.696) * ((100 + 459.67) / (60 + 459.67)) * 0.0283168)
    ),
}

VALID_INTERVAL_SECONDS: tuple[int, int] = (600, 1200)
