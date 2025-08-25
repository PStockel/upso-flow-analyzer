"""
Dagster sensor for preprocessing_train job. Checks input_storage hourly for new files and triggers
the pipeline for new 1h windows.
Implements run queueing: only one run at a time, new windows are queued.
"""

from dagster import (
    SensorEvaluationContext,
    SensorResult,
    sensor,
)

from flowanalyzer.automation.fingerprint import fingerprint_job_sensor
from flowanalyzer.utils.filenames import Jobnames


@sensor(
    name="preprocessing_train_sensor",
    job_name=Jobnames.preprocessing_train,
    minimum_interval_seconds=120,
    required_resource_keys={"input_storage", "output_storage", "configuration_storage"},
)
def preprocessing_train_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between a start and stop time defined in the configuration
    file of the correpsoding job
    (OUTPUT_STORAGE/sensor_configuration/00_job_preprocessing_train.yaml).
    If new 1h windows are found, triggers preprocessing job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    config_store = context.resources.configuration_storage
    job_name = Jobnames.preprocessing_train

    run_requests = fingerprint_job_sensor(
        context,
        job_name=job_name,
        config_store=config_store,
        input_store=input_store,
        output_store=output_store,
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)
