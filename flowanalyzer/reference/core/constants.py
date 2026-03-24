"""Constants for preprocessing reference data."""

from collections.abc import Callable

import pandas as pd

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
VOLUME_CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    # bbl conversions
    ("bbl", "m3"): lambda s: s.astype(float) * 0.158987,
    ("bbl", "mscf"): lambda s: s.astype(float) * 0.00561458,
    ("bbl", "mcf"): lambda s: s.astype(float) * 0.00561458,
    # m3 conversions
    ("m3", "bbl"): lambda s: s.astype(float) * 6.28981,
    ("m3", "mscf"): lambda s: s.astype(float) * 0.0353147,
    ("m3", "mcf"): lambda s: s.astype(float) * 0.0353147,
    # mscf conversions
    ("mscf", "m3"): lambda s: s.astype(float) * 28.316846592,
    ("mscf", "bbl"): lambda s: s.astype(float) * 178.107,
    ("mscf", "mcf"): lambda s: s.astype(float),
    # mcf conversions
    ("mcf", "m3"): lambda s: s.astype(float) * 28.316846592,
    ("mcf", "bbl"): lambda s: s.astype(float) * 178.107,
    ("mcf", "mscf"): lambda s: s.astype(float),
}


MSCF_STANDARDIZATION_TEMP_UNIT: str = "degF"
MSCF_STANDARDIZATION_PRESS_UNIT: str = "psia"

PRESSURE_CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    # psi conversions
    ("psi", "psia"): lambda s: s.astype(float) + STANDARD_GAS_PRESSURE,
    ("psi", "psig"): lambda s: s.astype(float),
    ("psi", "kpa"): lambda s: s.astype(float) * 6.89476,
    ("psi", "bar"): lambda s: s.astype(float) * 0.0689476,
    ("psi", "mpa"): lambda s: s.astype(float) * 0.00689476,
    # psia conversions
    ("psia", "psi"): lambda s: s.astype(float) - STANDARD_GAS_PRESSURE,
    ("psia", "psig"): lambda s: s.astype(float) - STANDARD_GAS_PRESSURE,
    ("psia", "kpa"): lambda s: s.astype(float) * 6.89476,
    ("psia", "bar"): lambda s: s.astype(float) * 0.0689476,
    ("psia", "mpa"): lambda s: s.astype(float) * 0.00689476,
    # kpa conversions
    ("kpa", "psi"): lambda s: s.astype(float) * 0.145038 - STANDARD_GAS_PRESSURE,
    ("kpa", "psig"): lambda s: s.astype(float) * 0.145038 - STANDARD_GAS_PRESSURE,
    ("kpa", "psia"): lambda s: s.astype(float) * 0.145038,
    ("kpa", "bar"): lambda s: s.astype(float) * 0.01,
    ("kpa", "mpa"): lambda s: s.astype(float) * 0.001,
    # bar conversions
    ("bar", "psi"): lambda s: s.astype(float) * 14.5038 - STANDARD_GAS_PRESSURE,
    ("bar", "psia"): lambda s: s.astype(float) * 14.5038,
    ("bar", "psig"): lambda s: s.astype(float) * 14.5038 - STANDARD_GAS_PRESSURE,
    ("bar", "kpa"): lambda s: s.astype(float) * 100.0,
    ("bar", "mpa"): lambda s: s.astype(float) * 0.1,
    # mpa conversions
    ("mpa", "psi"): lambda s: s.astype(float) * 145.038 - STANDARD_GAS_PRESSURE,
    ("mpa", "psia"): lambda s: s.astype(float) * 145.038,
    ("mpa", "psig"): lambda s: s.astype(float) * 145.038 - STANDARD_GAS_PRESSURE,
    ("mpa", "kpa"): lambda s: s.astype(float) * 1000.0,
    ("mpa", "bar"): lambda s: s.astype(float) * 10.0,
    # psig conversions
    ("psig", "psi"): lambda s: s.astype(float),
    ("psig", "psia"): lambda s: s.astype(float) + STANDARD_GAS_PRESSURE,
    ("psig", "kpa"): lambda s: s.astype(float) * 6.89476,
    ("psig", "bar"): lambda s: s.astype(float) * 0.0689476,
    ("psig", "mpa"): lambda s: s.astype(float) * 0.00689476,
}

TEMPERATURE_CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    # Celsius (c/degC) conversions
    ("c", "f"): lambda s: s.astype(float) * 9.0 / 5.0 + 32,
    ("c", "degF"): lambda s: s.astype(float) * 9.0 / 5.0 + 32,
    ("c", "k"): lambda s: s.astype(float) + 273.15,
    ("c", "degK"): lambda s: s.astype(float) + 273.15,
    ("degC", "f"): lambda s: s.astype(float) * 9.0 / 5.0 + 32,
    ("degC", "degF"): lambda s: s.astype(float) * 9.0 / 5.0 + 32,
    ("degC", "k"): lambda s: s.astype(float) + 273.15,
    ("degC", "degK"): lambda s: s.astype(float) + 273.15,
    # Fahrenheit (f/degF) conversions
    ("f", "c"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    ("f", "degC"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    ("f", "k"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0 + 273.15,
    ("f", "degK"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0 + 273.15,
    ("degF", "c"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    ("degF", "degC"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    ("degF", "k"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0 + 273.15,
    ("degF", "degK"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0 + 273.15,
    # Kelvin (k/degK) conversions
    ("k", "c"): lambda s: s.astype(float) - 273.15,
    ("k", "degC"): lambda s: s.astype(float) - 273.15,
    ("k", "f"): lambda s: (s.astype(float) - 273.15) * 9.0 / 5.0 + 32,
    ("k", "degF"): lambda s: (s.astype(float) - 273.15) * 9.0 / 5.0 + 32,
    ("degK", "c"): lambda s: s.astype(float) - 273.15,
    ("degK", "degC"): lambda s: s.astype(float) - 273.15,
    ("degK", "f"): lambda s: (s.astype(float) - 273.15) * 9.0 / 5.0 + 32,
    ("degK", "degF"): lambda s: (s.astype(float) - 273.15) * 9.0 / 5.0 + 32,
}

TIME_CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    ("s", "min"): lambda s: s.astype(float) / 60.0,
    ("s", "h"): lambda s: s.astype(float) / 3600.0,
    ("s", "d"): lambda s: s.astype(float) / 86400.0,
    ("min", "s"): lambda s: s.astype(float) * 60.0,
    ("min", "h"): lambda s: s.astype(float) / 60.0,
    ("min", "d"): lambda s: s.astype(float) / 1440.0,
    ("h", "s"): lambda s: s.astype(float) * 3600.0,
    ("h", "min"): lambda s: s.astype(float) * 60.0,
    ("h", "d"): lambda s: s.astype(float) / 24.0,
    ("d", "s"): lambda s: s.astype(float) * 86400.0,
    ("d", "min"): lambda s: s.astype(float) * 1440.0,
    ("d", "h"): lambda s: s.astype(float) * 24.0,
}
