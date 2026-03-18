"""Fixtures for automation sensor ops tests."""

from dagster import job
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)
from flowanalyzer.resources import (
    configuration_storage,
    empty_processed,
    output_storage,
    set_configuration,
)

# Resource definitions for execute_in_process
sensor_op_test_resources = {
    "output_storage": output_storage,
    "configuration_storage": configuration_storage,
    "empty_processed": empty_processed,
    "set_configuration": set_configuration,
}


@job(resource_defs=sensor_op_test_resources)
def job_empty_processed_for_test():
    """Minimal test job for empty_processed_files_op."""
    empty_processed_files_op()


@job(resource_defs=sensor_op_test_resources)
def job_save_configuration_for_test():
    """Minimal test job for save_sensor_configuration_op."""
    save_sensor_configuration_op()
