"""Assets of benchmark model pipeline"""

import json
import os
from collections.abc import Generator
from os.path import join

import pandas as pd
from dagster import AssetOut, Output, asset, multi_asset

from flowanalyzer.benchmarking.configs import (
    ConvertToUnitGridConfig,
    FrequencyAnalysisConfig,
    InputDataMetadataConfig,
    LoadGroundTruthConfig,
    LoadPredictionConfig,
)
from flowanalyzer.benchmarking.ops.bandpassfilter import analyze_frequency
from flowanalyzer.benchmarking.ops.convertunitgrid import (
    convert_to_unit_grid_integration,
    convert_to_unit_grid_interpolation,
)
from flowanalyzer.benchmarking.ops.stats import compute_descriptive_statistics
from flowanalyzer.benchmarking.ops.viszualize import plot_results
from flowanalyzer.utils.dagsterutils import get_output_experiment_dir
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


@asset(description="Predicted separator data", group_name="Benchmarking")
def predictions(context, config: LoadPredictionConfig) -> pd.DataFrame:
    """
    Loads the prediction data from a CSV file.

    Args:
        context: The execution context for logging.
        config: Configuration for loading predictions.

    Returns:
        Dataframe of predictions, where one column is timestamps
    """
    filepath = join(
        get_data_path(),
        Dirnames.autocalibration,
        config.prediction_file.format(model_id=config.model_id),
    )
    col_names = config.prediction_col_names
    df = pd.read_csv(filepath)
    if not col_names == df.columns.tolist():
        raise ValueError(
            f"Column names in the CSV file {filepath} do not match the expected names: {col_names}"
        )
    context.log.info(f"Loaded predictions from: {filepath}")
    return df


@asset(description="Ground truth separator data", group_name="Benchmarking")
def ground_truths(context, config: LoadGroundTruthConfig) -> pd.DataFrame:
    """
    Loads the ground truth data from a CSV file.

    Args:
        context: The execution context for logging.
        config: Configuration for loading ground truth data.

    Returns:
        Dataframe of ground truths, where one column is timestamps
    """
    filepath = join(get_data_path(), Dirnames.autocalibration, config.ground_truth_file)
    col_names = config.ground_truth_col_names
    df = pd.read_csv(filepath)
    if not col_names == df.columns.tolist():
        raise ValueError(
            f"Column names in the CSV file {filepath} do not match the expected names: {col_names}"
        )
    context.log.info(f"Loaded ground truths from: {filepath}")
    return df


@asset(description="Input data metadata for the run", group_name="Benchmarking")
def input_data_metadata(
    context,
    config: InputDataMetadataConfig,
    predictions: pd.DataFrame,
    ground_truths: pd.DataFrame,
):
    """
    Saves metadata about the input prediction and ground truth data for the current run.
    This includes model ID, paths to the prediction and ground truth data, and the shapes of the
    prediction and ground truth dataframes.
    This metadata is saved in a JSON file in the run's output directory.

    Args:
        context: AssetExecutionContext for logging and accessing run details.
        config: InputDataMetadataConfig containing the metadata information.
        predictions: prediction data.
        ground_truths: ground truth data.
    """
    metadata = {
        "model_id": config.prediction_config.model_id,
        "prediction_file": config.prediction_config.prediction_file.format(
            model_id=config.prediction_config.model_id
        ),
        "ground_truth_file": config.ground_truth_config.ground_truth_file,
        "predictions_shape": predictions.shape,
        "ground_truth_shape": ground_truths.shape,
    }

    run_output_dir = get_output_experiment_dir(
        context=context, model_name=config.prediction_config.model_id
    )
    output_path = os.path.join(run_output_dir, "input_data_metadata.json")

    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=4)
    context.log.info(f"Saved input data metadata to: {output_path}")


@multi_asset(
    outs={
        "ground_truths_in_unit_time": AssetOut(
            description="Ground truth separator data in unit time grid", group_name="Benchmarking"
        ),
        "predictions_in_unit_time": AssetOut(
            description="Predicted separator data in unit time grid", group_name="Benchmarking"
        ),
    }
)
def unit_grid_assets(
    context,
    config: ConvertToUnitGridConfig,
    predictions: pd.DataFrame,
    ground_truths: pd.DataFrame,
) -> Generator[Output[pd.DataFrame], Output[pd.DataFrame], None]:
    """
    Converts ground truth and prediction data to a common unit grid through interpolation or
    integration, depending on the configuration. This operation producing two distinct assets.

    Args:
        context: The execution context for logging.
        config: Configuration for the unit grid conversion.
        predictions: The raw prediction data.
        ground_truths: The raw ground truth data.

    Returns:
        Generator[Output[pd.DataFrame], Output[pd.DataFrame], None]: Yields two outputs:
            - ground_truths_in_unit_time: Ground truth data in unit time grid.
            - predictions_in_unit_time: Prediction data in unit time grid.
    """
    if config.conversion_type == "interpolation":
        ground_truth_unit_data, prediction_unit_data = convert_to_unit_grid_interpolation(
            config_obj=config,
            ground_truths=ground_truths,
            predictions=predictions,
        )
    elif config.conversion_type == "integration":
        ground_truth_unit_data, prediction_unit_data = convert_to_unit_grid_integration(
            ground_truths=ground_truths,
            predictions=predictions,
            allowed_time_diff=config.allowed_time_diff,
            skip_first_elements=config.skip_first_elements,
        )
    else:
        raise ValueError(
            f"Unsupported conversion type: {config.conversion_type}. "
            "Supported types are 'interpolation' and 'integration'."
        )

    context.log.info("Converted data to unit grid.")

    yield Output(ground_truth_unit_data, output_name="ground_truths_in_unit_time")
    yield Output(prediction_unit_data, output_name="predictions_in_unit_time")


@asset(
    description="Frequency analysis results of the model benchmarking", group_name="Benchmarking"
)
def benchmarking_results(
    context,
    config: FrequencyAnalysisConfig,
    ground_truths_in_unit_time: pd.DataFrame,
    predictions_in_unit_time: pd.DataFrame,
) -> dict:
    """
    Performs frequency analysis on the unit-converted data.

    Args:
        context: The execution context for logging.
        config: Configuration for the frequency analysis.
        ground_truths_in_unit_time: The unit-converted ground truth data.
        predictions_in_unit_time: The unit-converted prediction data.

    Returns:
        dict: A dictionary containing statistics from the frequency analysis.
    """
    frequency_stats = analyze_frequency(
        config_obj=config,
        ground_truths=ground_truths_in_unit_time,
        predictions=predictions_in_unit_time,
    )
    context.log.info("Frequency analysis completed.")

    # Save benchmarking results
    run_output_dir = get_output_experiment_dir(context)
    output_path = os.path.join(run_output_dir, "benchmarking_results.json")
    with open(output_path, "w") as f:
        json.dump(frequency_stats, f, indent=4)
    context.log.info(f"Saved benchmarking results to: {output_path}")

    return frequency_stats


@asset(description="Descriptive statistics for predicted separator data", group_name="Benchmarking")
def descriptive_statistics_pred(context, predictions_in_unit_time: pd.DataFrame) -> dict:
    """
    Computes descriptive statistics for the prediction unit data.

    Args:
        context: The execution context for logging.
        predictions_in_unit_time: The unit-converted prediction data.

    Returns:
        dict: Descriptive statistics for prediction data.
    """
    stats = compute_descriptive_statistics(phase_data=predictions_in_unit_time)

    run_output_dir = get_output_experiment_dir(context)
    output_path = os.path.join(run_output_dir, "descriptive_statistics_pred.json")
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=4)
    context.log.info(f"Saved descriptive statistics for predictions to: {output_path}")

    return stats


@asset(
    description="Descriptive statistics for ground truth separator data", group_name="Benchmarking"
)
def descriptive_statistics_gt(context, ground_truths_in_unit_time: pd.DataFrame) -> dict:
    """
    Computes descriptive statistics for the ground truth unit data.

    Args:
        context: The execution context for logging.
        ground_truths_in_unit_time: The unit-converted ground truth data.

    Returns:
        dict: Descriptive statistics for ground truth data.
    """
    stats = compute_descriptive_statistics(phase_data=ground_truths_in_unit_time)

    run_output_dir = get_output_experiment_dir(context)
    output_path = os.path.join(run_output_dir, "descriptive_statistics_gt.json")
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=4)
    context.log.info(f"Saved descriptive statistics for ground truth to: {output_path}")

    return stats


@asset(description="Analysis plots of the model benchmarking results", group_name="Benchmarking")
def benchmarking_plots(context, benchmarking_results: dict):
    """
    Generates and saves plots based on the benchmarking analysis results.

    Args:
        context: The execution context for logging.
        benchmarking_results: A dictionary containing various benchmarking statistics
    """
    run_output_dir = get_output_experiment_dir(context)
    plot_results(phase_stats=benchmarking_results, output_dir=run_output_dir)
    context.log.info(f"Generated plots in: {run_output_dir}")
