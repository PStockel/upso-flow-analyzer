"""Constants for preprocessing reference data."""

from collections.abc import Callable

import polars as pl

NULL_VALUES = ["null", "NULL", "Null", "nan", "NaN", "NAN", "NA", "N/A", "n/a", ""]

STANDARD_TIMEZONE: str = "utc"

STANDARD_VOLUME_UNITS: dict[str, str] = {"gas": "mcf", "oil": "bbl", "water": "bbl"}

STANDARD_FLOWRATE_UNIT: str = "m3/h"
STANDARD_PRESSURE_UNIT: str = "psia"
STANDARD_TEMPERATURE_UNIT: str = "degC"

TEMPERATURE_UNITS: list[str] = ["c", "f", "k", "degC", "degF", "degK"]
PRESSURE_UNITS: list[str] = ["psi", "psia", "psig", "kpa", "bar", "mpa"]
VOLUME_UNITS: list[str] = ["m3", "bbl", "mscf", "mcf"]

TIME_UNITS: list[str] = ["s", "min", "h", "d"]


STANDARD_GAS_TEMP: float = 60.0  # °F
STANDARD_GAS_PRESSURE: float = 14.696  # psia


# Non-linear or custom converters
VOLUME_CONVERTERS: dict[tuple[str, str], Callable[[pl.Series], pl.Series]] = {
    # bbl conversions
    ("bbl", "m3"): lambda s: s.cast(pl.Float64) * 0.158987,
    ("bbl", "mscf"): lambda s: s.cast(pl.Float64) * 0.00561458,
    ("bbl", "mcf"): lambda s: s.cast(pl.Float64) * 0.00561458,
    # m3 conversions
    ("m3", "bbl"): lambda s: s.cast(pl.Float64) * 6.28981,
    ("m3", "mscf"): lambda s: s.cast(pl.Float64) * 0.0353147,
    ("m3", "mcf"): lambda s: s.cast(pl.Float64) * 0.0353147,
    # mscf conversions
    ("mscf", "m3"): lambda s: s.cast(pl.Float64) * 28.316846592,
    ("mscf", "bbl"): lambda s: s.cast(pl.Float64) * 178.107,
    ("mscf", "mcf"): lambda s: s.cast(pl.Float64),
    # mcf conversions
    ("mcf", "m3"): lambda s: s.cast(pl.Float64) * 28.316846592,
    ("mcf", "bbl"): lambda s: s.cast(pl.Float64) * 178.107,
    ("mcf", "mscf"): lambda s: s.cast(pl.Float64),
}


MSCF_STANDARDIZATION_TEMP_UNIT: str = "degF"
MSCF_STANDARDIZATION_PRESS_UNIT: str = "psia"

PRESSURE_CONVERTERS: dict[tuple[str, str], Callable[[pl.Series], pl.Series]] = {
    # psi conversions
    ("psi", "psia"): lambda s: s.cast(pl.Float64) + STANDARD_GAS_PRESSURE,
    ("psi", "psig"): lambda s: s.cast(pl.Float64),
    ("psi", "kpa"): lambda s: s.cast(pl.Float64) * 6.89476,
    ("psi", "bar"): lambda s: s.cast(pl.Float64) * 0.0689476,
    ("psi", "mpa"): lambda s: s.cast(pl.Float64) * 0.00689476,
    # psia conversions
    ("psia", "psi"): lambda s: s.cast(pl.Float64) - STANDARD_GAS_PRESSURE,
    ("psia", "psig"): lambda s: s.cast(pl.Float64) - STANDARD_GAS_PRESSURE,
    ("psia", "kpa"): lambda s: s.cast(pl.Float64) * 6.89476,
    ("psia", "bar"): lambda s: s.cast(pl.Float64) * 0.0689476,
    ("psia", "mpa"): lambda s: s.cast(pl.Float64) * 0.00689476,
    # kpa conversions
    ("kpa", "psi"): lambda s: s.cast(pl.Float64) * 0.145038 - STANDARD_GAS_PRESSURE,
    ("kpa", "psig"): lambda s: s.cast(pl.Float64) * 0.145038 - STANDARD_GAS_PRESSURE,
    ("kpa", "psia"): lambda s: s.cast(pl.Float64) * 0.145038,
    ("kpa", "bar"): lambda s: s.cast(pl.Float64) * 0.01,
    ("kpa", "mpa"): lambda s: s.cast(pl.Float64) * 0.001,
    # bar conversions
    ("bar", "psi"): lambda s: s.cast(pl.Float64) * 14.5038 - STANDARD_GAS_PRESSURE,
    ("bar", "psia"): lambda s: s.cast(pl.Float64) * 14.5038,
    ("bar", "psig"): lambda s: s.cast(pl.Float64) * 14.5038 - STANDARD_GAS_PRESSURE,
    ("bar", "kpa"): lambda s: s.cast(pl.Float64) * 100.0,
    ("bar", "mpa"): lambda s: s.cast(pl.Float64) * 0.1,
    # mpa conversions
    ("mpa", "psi"): lambda s: s.cast(pl.Float64) * 145.038 - STANDARD_GAS_PRESSURE,
    ("mpa", "psia"): lambda s: s.cast(pl.Float64) * 145.038,
    ("mpa", "psig"): lambda s: s.cast(pl.Float64) * 145.038 - STANDARD_GAS_PRESSURE,
    ("mpa", "kpa"): lambda s: s.cast(pl.Float64) * 1000.0,
    ("mpa", "bar"): lambda s: s.cast(pl.Float64) * 10.0,
    # psig conversions
    ("psig", "psi"): lambda s: s.cast(pl.Float64),
    ("psig", "psia"): lambda s: s.cast(pl.Float64) + STANDARD_GAS_PRESSURE,
    ("psig", "kpa"): lambda s: s.cast(pl.Float64) * 6.89476,
    ("psig", "bar"): lambda s: s.cast(pl.Float64) * 0.0689476,
    ("psig", "mpa"): lambda s: s.cast(pl.Float64) * 0.00689476,
}

TEMPERATURE_CONVERTERS: dict[tuple[str, str], Callable[[pl.Series], pl.Series]] = {
    # Celsius (c/degC) conversions
    ("c", "f"): lambda s: s.cast(pl.Float64) * 9.0 / 5.0 + 32,
    ("c", "degF"): lambda s: s.cast(pl.Float64) * 9.0 / 5.0 + 32,
    ("c", "k"): lambda s: s.cast(pl.Float64) + 273.15,
    ("c", "degK"): lambda s: s.cast(pl.Float64) + 273.15,
    ("degC", "f"): lambda s: s.cast(pl.Float64) * 9.0 / 5.0 + 32,
    ("degC", "degF"): lambda s: s.cast(pl.Float64) * 9.0 / 5.0 + 32,
    ("degC", "k"): lambda s: s.cast(pl.Float64) + 273.15,
    ("degC", "degK"): lambda s: s.cast(pl.Float64) + 273.15,
    # Fahrenheit (f/degF) conversions
    ("f", "c"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0,
    ("f", "degC"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0,
    ("f", "k"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0 + 273.15,
    ("f", "degK"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0 + 273.15,
    ("degF", "c"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0,
    ("degF", "degC"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0,
    ("degF", "k"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0 + 273.15,
    ("degF", "degK"): lambda s: (s.cast(pl.Float64) - 32) * 5.0 / 9.0 + 273.15,
    # Kelvin (k/degK) conversions
    ("k", "c"): lambda s: s.cast(pl.Float64) - 273.15,
    ("k", "degC"): lambda s: s.cast(pl.Float64) - 273.15,
    ("k", "f"): lambda s: (s.cast(pl.Float64) - 273.15) * 9.0 / 5.0 + 32,
    ("k", "degF"): lambda s: (s.cast(pl.Float64) - 273.15) * 9.0 / 5.0 + 32,
    ("degK", "c"): lambda s: s.cast(pl.Float64) - 273.15,
    ("degK", "degC"): lambda s: s.cast(pl.Float64) - 273.15,
    ("degK", "f"): lambda s: (s.cast(pl.Float64) - 273.15) * 9.0 / 5.0 + 32,
    ("degK", "degF"): lambda s: (s.cast(pl.Float64) - 273.15) * 9.0 / 5.0 + 32,
}

TIME_CONVERTERS: dict[tuple[str, str], Callable[[pl.Series], pl.Series]] = {
    ("s", "min"): lambda s: s.cast(pl.Float64) / 60.0,
    ("s", "h"): lambda s: s.cast(pl.Float64) / 3600.0,
    ("s", "d"): lambda s: s.cast(pl.Float64) / 86400.0,
    ("min", "s"): lambda s: s.cast(pl.Float64) * 60.0,
    ("min", "h"): lambda s: s.cast(pl.Float64) / 60.0,
    ("min", "d"): lambda s: s.cast(pl.Float64) / 1440.0,
    ("h", "s"): lambda s: s.cast(pl.Float64) * 3600.0,
    ("h", "min"): lambda s: s.cast(pl.Float64) * 60.0,
    ("h", "d"): lambda s: s.cast(pl.Float64) / 24.0,
    ("d", "s"): lambda s: s.cast(pl.Float64) * 86400.0,
    ("d", "min"): lambda s: s.cast(pl.Float64) * 1440.0,
    ("d", "h"): lambda s: s.cast(pl.Float64) * 24.0,
}


# Common datetime patterns you expect from customers
TIME_PATTERNS: list[str] = [
    # ISO-ish
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    # Slash-separated
    "%m/%d/%Y",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
    # Dot-separated
    "%d.%m.%Y",
    "%d.%m.%Y %H:%M",
    "%d.%m.%Y %H:%M:%S",
    # With textual month
    "%b %d %Y",
    "%b %d %Y %H:%M",
    "%B %d %Y",
    "%B %d %Y %H:%M",
    "%d %b %Y",
    "%d %b %Y %H:%M",
    "%d %B %Y",
    "%d %B %Y %H:%M",
    # With underscores
    "%Y_%m_%d",
    "%Y_%m_%d_%H_%M",
    "%Y_%m_%d_%H_%M_%S",
    # Include timezone suffixes
    "%Y-%m-%d %H:%M:%S %Z",
    "%d.%m.%Y %H:%M:%S %Z",
    "%m/%d/%Y %H:%M:%S %Z",
    "%Y-%m-%dT%H:%M:%S.%fZ",
    "%Y-%m-%dT%H:%M:%S.%f%z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S.%f %Z",
    "%Y-%m-%d %H:%M:%S%f %Z",
    "%Y-%m-%d %H:%M:%S%f%z",
]
