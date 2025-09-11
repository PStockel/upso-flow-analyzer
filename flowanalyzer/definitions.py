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
from flowanalyzer.fingerprint.sensors import (
    inference_sensor,
    inference_update_sensor,
    postprocessing_train_sensor,
)
from flowanalyzer.monitoring.assets import processed_files_list, saved_sensor_configuration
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
from flowanalyzer.preprocess_emat.sensors import preprocessing_train_sensor
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_grouped,
    reference_output,
    reference_standardized,
    reference_transformed,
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

job_preprocessing_train = define_asset_job(
    name=Jobnames.preprocessing_train,
    selection=AssetSelection.groups(
        "scheduling", "load_emat_data", "preprocessing", "normalization_train"
    ),
    description="Job to train the EMAT sensor data normalization.",
)


job_encoder_train = define_asset_job(
    name=Jobnames.encoder_train,
    selection=AssetSelection.groups(
        "load_emat_data", "preprocessing", "normalization_inference", "encoder_train"
    ),
    description="Job to train EMAT sensor data autoencoder.",
)


job_postprocessing_train = define_asset_job(
    name=Jobnames.postprocessing_train,
    selection=AssetSelection.groups(
        "scheduling",
        "load_emat_data",
        "preprocessing",
        "normalization_inference",
        "encoder_inference",
        "postprocessing_train",
    ),
    description="Job to postprocess EMAT sensor data and reference data.",
)


job_inference = define_asset_job(
    name=Jobnames.inference,
    selection=AssetSelection.groups(
        "scheduling",
        "job_history",
        "load_emat_data",
        "preprocessing",
        "normalization_inference",
        "encoder_inference",
        "postprocessing_inference",
    ),
    description="Job to preprocess EMAT sensor data and reference data.",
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
        job_preprocessing_train,
        job_encoder_train,
        job_postprocessing_train,
        job_inference,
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
        processed_files_list,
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
        reference_transformed,
        reference_grouped,
        reference_output,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
        inference_sensor,
        inference_update_sensor,
        preprocessing_train_sensor,
        postprocessing_train_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
