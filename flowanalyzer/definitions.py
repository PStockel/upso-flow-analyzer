"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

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
    encoder,
    postprocessing_parameters,
)
from flowanalyzer.preprocessing.assets import (
    emat_sensor_data_cleaned,
    emat_sensor_data_loaded,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    emat_sensor_files,
    normalization_parameters,
)

job_preprocessing_train = define_asset_job(
    name="job_preprocessing_train",
    selection=AssetSelection.groups("preprocessing", "normalization_train"),
    description="Job to train the EMAT sensor data normalization.",
)


job_postprocessing_train = define_asset_job(
    name="job_postprocessing_train",
    selection=AssetSelection.groups(
        "preprocessing", "normalization_inference", "fingerprint", "postprocessing_train"
    ),
    description="Job to preprocess EMAT sensor data and reference data.",
)


job_fingerprint = define_asset_job(
    name="job_fingerprint",
    selection=AssetSelection.groups(
        "preprocessing", "normalization_inference", "fingerprint", "postprocessing_inference"
    ),
    description="Job to preprocess EMAT sensor data and reference data.",
)


job_benchmark_model = define_asset_job(
    name="job_benchmark_model", selection=AssetSelection.groups("Benchmarking")
)


def get_job_list():
    """returns a list of all jobs"""

    return [job_preprocessing_train, job_postprocessing_train, job_fingerprint, job_benchmark_model]


def get_resources():
    """returns a list of all resources"""
    return {
        # "mlflow_resource": MyMlflowResource(),
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        emat_sensor_files,
        emat_sensor_data_loaded,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        normalization_parameters,
        encoder,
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
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
)
