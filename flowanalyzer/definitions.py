"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

from flowanalyzer.autocalibration.assets import (
    autocalibration_model,
    embedding_files,
    embeddings_aggregated,
    embeddings_normalized,
    embeddings_preprocessed,
    embeddings_preprocessed_train,
    eval_data_aggregated,
    evaluation_results,
    flow_estimations,
    normalization_train,
    references_loaded,
    training_data_aggregated,
)
from flowanalyzer.benchmarking.assets import (
    benchmarking_plots,
    benchmarking_results,
    descriptive_statistics_gt,
    descriptive_statistics_pred,
    ground_truths,
    input_data_metadata,
    predictions,
    unit_grid_assets,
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
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_grouped,
    reference_interpolated,
    reference_output,
    reference_raw,
    reference_standardized,
)
from flowanalyzer.preprocessing.assets import (
    emat_sensor_data_cleaned,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    load_emat_sensor_files,
    normalization_parameters,
)
from flowanalyzer.resources import (
    input_storage,
    model_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
)
from flowanalyzer.utils.filenames import Jobnames

job_preprocessing_train = define_asset_job(
    name=Jobnames.preprocessing_train,
    selection=AssetSelection.groups("preprocessing", "normalization_train"),
    description="Job to train the EMAT sensor data normalization.",
)


job_encoder_train = define_asset_job(
    name=Jobnames.encoder_train,
    selection=AssetSelection.groups("preprocessing", "normalization_inference", "encoder_train"),
    description="Job to train EMAT sensor data autoencoder.",
)


job_postprocessing_train = define_asset_job(
    name=Jobnames.postprocessing_train,
    selection=AssetSelection.groups(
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
        "job_history",
        "preprocessing",
        "normalization_inference",
        "encoder_inference",
        "postprocessing_inference",
    ),
    description="Job to preprocess EMAT sensor data and reference data.",
)

job_autocalibration_train = define_asset_job(
    name=Jobnames.autocalibration_train,
    selection=AssetSelection.groups("load_embeddings", "load_references", "autocalibration_train"),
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

job_benchmark_model = define_asset_job(
    name=Jobnames.benchmark,
    selection=AssetSelection.groups("Benchmarking"),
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
        job_benchmark_model,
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
        predictions,
        ground_truths,
        benchmarking_results,
        input_data_metadata,
        unit_grid_assets,
        descriptive_statistics_pred,
        descriptive_statistics_gt,
        benchmarking_plots,
        embedding_files,
        references_loaded,
        training_data_aggregated,
        embeddings_aggregated,
        embeddings_preprocessed,
        embeddings_preprocessed_train,
        embeddings_normalized,
        normalization_train,
        autocalibration_model,
        flow_estimations,
        evaluation_results,
        eval_data_aggregated,
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_interpolated,
        reference_grouped,
        reference_output,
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
