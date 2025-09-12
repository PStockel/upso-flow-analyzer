"""Constants for preprocessing reference data."""

STANDARD_VOLUME_UNIT: str = "m3"
VOLUME_UNITS: list[str] = ["m3", "bbl", "mscf"]

STANDARD_VOLUME_COLUMN: str = "volume"
STANDARD_RATE_COLUMN: str = "flowrate"

OUTPUT_COLUMN_ORDER: list[str] = [
    "unix_timestamp",
    "volume",
    "time",
    "flowrate",
]
