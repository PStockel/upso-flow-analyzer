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

job_benchmark_model = define_asset_job(
    name="job_benchmark_model", selection=AssetSelection.groups("Benchmarking")
)


def get_job_list():
    """returns a list of all jobs"""
    return [
        job_benchmark_model,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        # "mlflow_resource": MyMlflowResource(),
    }


def get_assets_list():
    """returns a list of all assets"""
    return [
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
