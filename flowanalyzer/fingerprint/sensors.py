"""
Dagster sensor for fingerprint jobs. Checks input_storage hourly for new files and triggers
the pipelines for new 1h windows.
Implements run queueing: only one run at a time, new windows are queued.
"""

from dagster import (
    SensorEvaluationContext,
    SensorResult,
    sensor,
)

from flowanalyzer.automation.fingerprint import (
    fingerprint_job_sensor,
    fingerprint_job_update_sensor,
)
from flowanalyzer.utils.filenames import Jobnames


@sensor(
    name="inference_sensor",
    job_name=Jobnames.inference,
    minimum_interval_seconds=150,
    required_resource_keys={"input_storage", "output_storage"},
)
def inference_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between a start and stop time defined in the configuration
    file of the correpsoding job (OUTPUT_STORAGE/sensor_configuration/03_job_inference.yaml).
    If new 1h windows are found, triggers inference job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    job_name = Jobnames.inference

    run_requests = fingerprint_job_sensor(
        context, job_name=job_name, input_store=input_store, output_store=output_store
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@sensor(
    name="inference_update_sensor",
    job_name=Jobnames.inference,
    minimum_interval_seconds=3600,
    required_resource_keys={"input_storage", "output_storage"},
)
def inference_update_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for new files every hour. If new 1h windows are found, triggers
    inference job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    job_name = Jobnames.inference

    run_requests = fingerprint_job_update_sensor(
        context, job_name=job_name, input_store=input_store, output_store=output_store
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@sensor(
    name="postprocessing_train_sensor",
    job_name=Jobnames.postprocessing_train,
    minimum_interval_seconds=150,
    required_resource_keys={"input_storage", "output_storage"},
)
def postprocessing_train_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between a start and stop time defined in the configuration
    file of the correpsoding job
    (OUTPUT_STORAGE/sensor_configuration/02_job_postprocessing_train.yaml).
    If new 1h windows are found, triggers postprocessing job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    job_name = Jobnames.postprocessing_train

    run_requests = fingerprint_job_sensor(
        context, job_name=job_name, input_store=input_store, output_store=output_store
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)
