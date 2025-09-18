"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

from flowanalyzer.autocalibration.assets import (
    autocalibration_model,
    embeddings_normalized,
    embeddings_per_phase,
    embeddings_preprocessed,
    embeddings_preprocessed_train,
    evaluation_results,
    flow_estimations,
    normalization_train,
)
from flowanalyzer.data.assets import (
    data_aggregated_with_reference,
    data_aggregated_without_reference,
    embeddings_loaded,
    load_emat_sensor_files,
    reference_raw,
    references_loaded,
)
from flowanalyzer.fingerprint.assets import (
    emat_sensor_embeddings,
    emat_sensor_embeddings_postprocessed,
    encoder_training,
    postprocessing_parameters,
)
from flowanalyzer.monitoring.sensors.jobhistory import (
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.preprocess_emat.assets import (
    emat_sensor_data_cleaned,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    normalization_parameters,
)
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_flow_calculated,
    reference_grouped,
    reference_output,
    reference_standardized,
)
from flowanalyzer.resources import (
    empty_processed,
    input_storage,
    model_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
    set_configuration,
)
from flowanalyzer.utils.filenames import Jobnames
from sandbox.benchmarking_fingerprint.assets import model_benchmark

job_model_benchmarking = define_asset_job(
    name=Jobnames.model_benchmark,
    selection=AssetSelection.groups(
        "load_embeddings",
        "load_references",
        "aggregation_with_reference",
        "model_benchmark",
    ),
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_model_benchmarking,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        "input_storage": input_storage,
        "output_storage": output_storage,
        "reference_storage": reference_storage,
        "reference_output_storage": reference_output_storage,
        "model_storage": model_storage,
        "set_configuration": set_configuration,
        "empty_processed": empty_processed,
        # "mlflow_resource": MyMlflowResource(),
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        load_emat_sensor_files,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        normalization_parameters,
        encoder_training,
        emat_sensor_embeddings,
        emat_sensor_embeddings_postprocessed,
        postprocessing_parameters,
        embeddings_loaded,
        references_loaded,
        data_aggregated_with_reference,
        data_aggregated_without_reference,
        embeddings_per_phase,
        embeddings_preprocessed,
        embeddings_preprocessed_train,
        embeddings_normalized,
        normalization_train,
        autocalibration_model,
        flow_estimations,
        evaluation_results,
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_flow_calculated,
        reference_grouped,
        reference_output,
        model_benchmark,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
