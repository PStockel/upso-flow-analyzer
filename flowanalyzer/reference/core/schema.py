"""
This module defines fixed output column names used in the process data processing.
"""

PHASE_LIST: list[str] = ["water", "oil", "gas"]

WELL_PRESSURES: list[str] = ["casing_press", "tubing_press", "downhole_press", "flowline_press"]


PRODUCTION_COLUMNS: dict[str, str] = {
    "oil": "oil_production",
    "water": "water_production",
    "gas": "gas_production",
}

FIELD_ID_COLUMN: str = "field_id"
FIELD_NAME_COLUMN: str = "field_name"
TENANT_ID_COLUMN: str = "tenant_id"

WELL_NAME_COLUMN: str = "well_name"
SEPARATOR_NAME_COLUMN: str = "separator_name"

TIME_COLUMN: str = "time"
UNIX_TIME_COLUMN: str = "unix_timestamp"
TIME_COLUMNS: list[str] = [TIME_COLUMN, UNIX_TIME_COLUMN]

WELLTEST_START_TIME_COLUMN: str = "start_time"
WELLTEST_STOP_TIME_COLUMN: str = "stop_time"
WELLTEST_UNIX_START_TIME_COLUMN: str = "unix_start_time"
WELLTEST_UNIX_STOP_TIME_COLUMN: str = "unix_stop_time"

FIXED_SCHEDULE_COLUMN = "fixed_schedule"
WELL_SCHEDULING_COLUMN = "scheduling_column"
