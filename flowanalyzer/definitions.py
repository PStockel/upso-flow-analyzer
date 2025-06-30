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
from flowanalyzer.preprocessing.assets import (
    emat_sensor_data,
    emat_sensor_data_cleaned,
    emat_sensor_data_normalized,
    emat_sensor_data_preprocessed,
    emat_sensor_data_sampled,
    emat_sensor_embeddings,
    emat_sensor_embeddings_postprocessed,
    encoder,
    sensor_files,
)

job_benchmark_model = define_asset_job(
    name="job_benchmark_model", selection=AssetSelection.groups("Benchmarking")
)


job_preprocess_data = define_asset_job(
    name="job_preprocess_data",
    selection=AssetSelection.groups("preprocessing", "Fingerprint"),
    description="Job to preprocess EMAT sensor data and reference data.",
)


def get_job_list():
    """returns a list of all jobs"""
    return [
        job_benchmark_model,
        job_preprocess_data,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        # "mlflow_resource": MyMlflowResource(),
    }


def get_assets_list():
    """returns a list of all assets"""
    return [
        sensor_files,
        emat_sensor_data,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        encoder,
        emat_sensor_data_preprocessed,
        emat_sensor_embeddings,
        emat_sensor_embeddings_postprocessed,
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
