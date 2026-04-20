"""Unit conversion functions for pressure, temperature, and volume units,
using defined conversion mappings."""

import logging

import polars as pl

from flowanalyzer.reference.core.constants import (
    PRESSURE_CONVERTERS,
    TEMPERATURE_CONVERTERS,
    TIME_CONVERTERS,
    TIME_UNITS,
    VOLUME_CONVERTERS,
    VOLUME_UNITS,
)


def convert_pressure_unit(
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Convert pressure units using the PRESSURE_CONVERTERS mapping."""
    ou, nu = old_unit.lower(), new_unit.lower()
    if ou == nu:
        return series
    key = (ou, nu)
    if key in PRESSURE_CONVERTERS:
        return PRESSURE_CONVERTERS[key](series)
    else:
        if logger:
            logger.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
        return series


def convert_temperature_unit(
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Convert temperature units using the TEMPERATURE_CONVERTERS mapping."""
    ou, nu = old_unit.lower(), new_unit.lower()
    if ou == nu:
        return series
    key = (ou, nu)
    if key in TEMPERATURE_CONVERTERS:
        return TEMPERATURE_CONVERTERS[key](series)
    else:
        if logger:
            logger.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
        return series


def convert_volume_unit(
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Apply a conversion to a numeric series for volume units (e.g., 'bbl', 'm3'), using the
    VOLUME_CONVERTERS mapping. For gas volume conversions that require pressure and temperature,

    Args:
        series: The polars Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted polars Series.
    Raises:
        ValueError: If the old or new unit is unsupported.
        NotImplementedError: If the conversion involves rate units, if the conversion is not
            implemented, or if required units for gas conversions are missing.

    """

    ou, nu = old_unit.lower(), new_unit.lower()

    if ou == nu:
        return series
    if "/" in ou or "/" in nu:
        raise NotImplementedError(
            "This function does not support conversion from or to rate units."
        )
    if ou == "" or nu == "":
        raise NotImplementedError(
            f"Unit conversion requires both old and new units to be "
            f"specified. "
            f"Received old_unit='{old_unit}', new_unit='{new_unit}'."
        )
    if ou not in VOLUME_UNITS:
        raise ValueError(f"Unsupported old unit: {old_unit}")
    if nu not in VOLUME_UNITS:
        raise ValueError(f"Unsupported new unit: {new_unit}")

    key = (ou, nu)
    if key in VOLUME_CONVERTERS:
        return VOLUME_CONVERTERS[key](series)
    else:
        raise NotImplementedError(
            f"Unit conversion from {old_unit} to {new_unit} is not implemented."
        )


def convert_rate_unit(
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Apply a conversion to a numeric series for rate units (e.g., 'bbl/day'),
    using the '_convert_volume_unit' and 'TIME_CONVERTERS'.

    Args:
        series: The polars Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted polars Series.
    Raises:
        ValueError: If the old or new unit is unsupported.
        NotImplementedError: If the conversion involves rate units, if the conversion is not
            implemented, or if required units for gas conversions are missing.

    """

    ou, nu = old_unit.lower(), new_unit.lower()
    if "/" in ou and "/" in nu:
        if ou == nu:
            return series
        ou_vol, ou_time = ou.split("/")
        nu_vol, nu_time = nu.split("/")

        series_converted = convert_volume_unit(series, ou_vol, nu_vol, logger)

        if ou_time == nu_time:
            return series_converted
        else:
            if ou_time not in TIME_UNITS:
                raise ValueError(f"Unsupported old time unit: {ou_time}")
            if nu_time not in TIME_UNITS:
                raise ValueError(f"Unsupported new time unit: {nu_time}")

            key = (ou_time, nu_time)
            if key not in TIME_CONVERTERS:
                raise NotImplementedError(
                    f"Time unit conversion from {ou_time} to {nu_time} is not implemented."
                )
            # Apply time conversion with inverted key since we want to convert the rate in the
            # opposite direction of time conversion
            series_converted = TIME_CONVERTERS[(nu_time, ou_time)](series_converted)
            return series_converted
    else:
        raise ValueError(
            f"Unit conversion requires both old and new units to be rate units "
            f"(e.g., 'bbl/d'). "
            f"Received old_unit='{old_unit}', new_unit='{new_unit}'."
        )
