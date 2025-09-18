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
    emat_sensor_data_cleaned,
    emat_sensor_data_normalization_train,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    emat_sensor_embeddings,
    emat_sensor_embeddings_postprocessed,
    embedding_model_train,
    logged_fingerprint_model,
    postprocessing_parameters,
)
from flowanalyzer.fingerprint.sensors import (
    fingerprint_sensor,
    fingerprint_update_sensor,
)
from flowanalyzer.monitoring.assets import saved_sensor_configuration
from flowanalyzer.monitoring.sensors.jobhistory import (
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_flow_calculated,
    reference_grouped,
    reference_in_timewindow,
    reference_output,
    reference_standardized,
)
from flowanalyzer.preprocess_reference.resources import ReferencePipelineResource
from flowanalyzer.resources import (
    configuration_storage,
    empty_processed,
    input_storage,
    mlflow_resource,
    model_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
    set_configuration,
)
from flowanalyzer.utils.filenames import Jobnames

job_fingerprint_fitting = define_asset_job(
    name=Jobnames.fingerprint_fitting,
    selection=AssetSelection.groups(
        "scheduling",
        "load_emat_data",
        "fingerprint_preprocessing",
        "fingerprint_fitting",
    ),
    description="Job to fit the parameters of the fingerprint pipeline to the sensor.",
)


job_fingerprint_inference = define_asset_job(
    name=Jobnames.fingerprint_inference,
    selection=AssetSelection.groups(
        "scheduling",
        "job_history",
        "load_emat_data",
        "fingerprint_preprocessing",
        "fingerprint_inference",
    ),
    description="Job to calculate fingerprints from EMAT sensor input data.",
)


job_autocalibration_train = define_asset_job(
    name=Jobnames.autocalibration_train,
    selection=AssetSelection.groups(
        "load_embeddings", "load_references", "aggregation_with_reference", "autocalibration_train"
    ),
    description="Job to train autocalibration.",
)


job_autocalibration_test = define_asset_job(
    name=Jobnames.autocalibration_test,
    selection=AssetSelection.groups(
        "job_history",
        "load_embeddings",
        "load_references",
        "autocalibration",
        "autocalibration_eval",
    ),
    description="Job to test autocalibration.",
)


job_autocalibration_inference = define_asset_job(
    name=Jobnames.autocalibration_inference,
    selection=AssetSelection.groups("load_embeddings", "autocalibration"),
    description="Job to estimate flows from fingerprints.",
)


job_preprocess_reference = define_asset_job(
    name=Jobnames.preprocess_reference,
    selection=AssetSelection.groups("Preprocessing_Reference"),
    description="Job to preprocess reference data.",
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_fingerprint_fitting,
        job_fingerprint_inference,
        job_preprocess_reference,
        job_autocalibration_train,
        job_autocalibration_inference,
        job_autocalibration_test,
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
        "configuration_storage": configuration_storage,
        "reference_pipeline": ReferencePipelineResource(),
        "mlflow_resource": mlflow_resource,
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        saved_sensor_configuration,
        load_emat_sensor_files,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        emat_sensor_data_normalization_train,
        emat_sensor_embeddings,
        embedding_model_train,
        emat_sensor_embeddings_postprocessed,
        postprocessing_parameters,
        logged_fingerprint_model,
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
        reference_in_timewindow,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
        fingerprint_sensor,
        fingerprint_update_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
