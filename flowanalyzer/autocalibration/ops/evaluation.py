"""This module contains the AutoCalibrationModel class and related functions"""

from datetime import datetime, timezone
from logging import Logger
from pathlib import Path
from typing import Optional

import h5py
import matplotlib.dates as mdates
import mlflow
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import pearsonr

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Filenames, Jobnames


def calculate_evaluation_metrics(
    estimated_flowrates: dict[str, np.ndarray], references_flowrates: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data. Calculate RMS and correlation.
    Args:
        estimations (FlowData): The flow estimations to evaluate.
        references (FlowData): The reference flow data to compare against.
    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    estimation_results = {}
    for phase, flowdata_estimations_per_phase in estimated_flowrates.items():
        if len(flowdata_estimations_per_phase) > 1:
            rms = np.sqrt(
                np.mean(
                    (np.squeeze(flowdata_estimations_per_phase) - references_flowrates[phase]) ** 2
                ),
            )
            estimation_results[phase] = {"rms": rms}
            corr = pearsonr(
                np.squeeze(flowdata_estimations_per_phase), np.squeeze(references_flowrates[phase])
            )
            estimation_results[phase]["correlation"] = corr[0]
            estimation_results[phase]["p_value"] = corr[1]
        else:
            estimation_results[phase] = {"rms": np.nan, "correlation": np.nan, "p_value": np.nan}

    return estimation_results


def get_datetime_array(timestamps: np.ndarray):
    """
    Convert timestamps to datetime objects.

    Args:
        timestamps (np.ndarray): Array of timestamps in seconds since epoch.

    Returns:
        list: List of datetime objects.
    """
    return np.array(
        [
            datetime.fromtimestamp(int(ts), tz=timezone.utc).replace(second=0, microsecond=0)
            for ts in timestamps
        ]
    )


def split_train_test(
    flowdata_estimations: dict[str : list[FlowData]],
    flowdata_references: dict[str : list[FlowData]],
    train_test_separation_date: datetime,
):
    """
    Split the flow data into training and testing sets based on a separation date.
    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        train_test_separation_date (datetime): Date to separate training and testing data.
    Returns:
        train_estimations (dict): Dictionary containing training flow data estimations.
        test_estimations (dict): Dictionary containing testing flow data estimations.
        train_references (dict): Dictionary containing training flow data references.
        test_references (dict): Dictionary containing testing flow data references.
    """
    train_estimations = {}
    test_estimations = {}
    train_references = {}
    test_references = {}

    for phase in flowdata_estimations.keys():  # noqa PLC0206
        timestamps = np.array([flowdata.timestamp for flowdata in flowdata_estimations[phase]])
        estimated_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_estimations[phase]]
        )
        references_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_references[phase]]
        )

        datetime_timestamps = get_datetime_array(timestamps)
        test_mask = datetime_timestamps >= train_test_separation_date
        train_mask = ~test_mask

        test_estimations[phase] = estimated_flowrates[test_mask]
        train_estimations[phase] = estimated_flowrates[train_mask]

        test_references[phase] = references_flowrates[test_mask]
        train_references[phase] = references_flowrates[train_mask]
    return train_estimations, test_estimations, train_references, test_references


def log_evaluation_metrics(
    train_evaluation_metrics: dict, test_evaluation_metrics: dict, logger: Logger | None = None
):
    """
    Log the evaluation metrics to MLflow and optionally to a logger.
    Args:
        train_evaluation_metrics (dict): Dictionary containing training evaluation metrics.
        test_evaluation_metrics (dict): Dictionary containing testing evaluation metrics.
        logger (logging.Logger, optional): Logger for logging messages. Defaults to None.
    """

    # Process the loaded results as needed
    for phase, results in train_evaluation_metrics.items():
        if logger is not None:
            logger.info(f"[Train] Phase: {phase}")
        for metric, value in results.items():
            if logger is not None:
                logger.info(f" - {metric}: {value}")
            mlflow.log_metric(f"{phase}_train_{metric}", value)

    # Process the loaded results as needed
    for phase, results in test_evaluation_metrics.items():
        if logger is not None:
            logger.info(f"[Test] Phase: {phase}")
        for metric, value in results.items():
            if logger is not None:
                logger.info(f" - {metric}: {value}")
            mlflow.log_metric(f"{phase}_test_{metric}", value)


def log_evaluation_figures(
    flowdata_estimations: dict[str : list[FlowData]],
    flowdata_references: dict[str : list[FlowData]],
    train_test_separation_date: datetime,
):
    """
    Log evaluation figures to MLflow.
    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        train_test_separation_date (datetime): Date to separate training and testing data.
    """
    for phase in flowdata_estimations.keys():  # noqa PLC0206
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.set_figwidth(15)
        timestamps = np.array([flowdata.timestamp for flowdata in flowdata_estimations[phase]])
        estimated_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_estimations[phase]]
        )
        references_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_references[phase]]
        )
        outlier_scores = np.array(
            [flowdata.outlier_score for flowdata in flowdata_estimations[phase]]
        )
        outlier_mask = outlier_scores < 0
        inlier_mask = ~outlier_mask

        ax.plot(
            get_datetime_array(timestamps),
            references_flowrates,
            color="tab:orange",
            label="Reference",
        )
        ax.plot(
            get_datetime_array(timestamps[inlier_mask]),
            estimated_flowrates[inlier_mask],
            color="b",
            label="Estimation",
        )
        ax.plot(
            get_datetime_array(timestamps[outlier_mask]),
            estimated_flowrates[outlier_mask],
            color="c",
            label="Estimation (out of trained area)",
        )

        if (
            train_test_separation_date >= get_datetime_array(timestamps)[0]
            and train_test_separation_date <= get_datetime_array(timestamps)[-1]
        ):
            ax.vlines(
                train_test_separation_date,
                ymin=0,
                ymax=np.max(references_flowrates) * 1.1,
                color="red",
                linestyle="--",
                label="Train/Test Separation",
            )

        ax.set_title(f"Phase: {phase}")
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.legend()
        mlflow.log_figure(fig, artifact_file=f"flow_estimation_{phase}.png")


def evaluate_estimations(  # noqa PLR0913
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    train_test_separation_date: str,
    model_run_id: str,
    dagster_run_id: str,
    logger: Optional[Logger] = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data and log the evaluation metrics to
    MLflow and optionally to a logger.

    Args:
        flowdata_estimations (FlowData): The flow estimations to evaluate.
        flowdata_references (FlowData): The reference flow data to compare against.
        train_test_separation_date (str): Date string to separate training and testing data.
        model_run_id (str): The MLflow run ID of the evaluated model.
        dagster_run_id (str): The Dagster run ID of the current run.
        logger (Optional[Logger]): Logger for logging messages.
    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    train_test_separation_date = datetime.strptime(train_test_separation_date, "%Y-%m-%d %H:%M:%S")
    train_test_separation_date = train_test_separation_date.replace(tzinfo=timezone.utc)

    train_estimations, test_estimations, train_references, test_references = split_train_test(
        flowdata_estimations=flowdata_estimations,
        flowdata_references=flowdata_references,
        train_test_separation_date=train_test_separation_date,
    )

    test_evaluation_metrics = calculate_evaluation_metrics(
        estimated_flowrates=test_estimations, references_flowrates=test_references
    )
    train_evaluation_metrics = calculate_evaluation_metrics(
        estimated_flowrates=train_estimations, references_flowrates=train_references
    )

    log_evaluation_metrics(
        train_evaluation_metrics=train_evaluation_metrics,
        test_evaluation_metrics=test_evaluation_metrics,
        logger=logger,
    )
    estimation_results = {**test_evaluation_metrics, **train_evaluation_metrics}

    log_evaluation_figures(
        flowdata_estimations=flowdata_estimations,
        flowdata_references=flowdata_references,
        train_test_separation_date=train_test_separation_date,
    )

    mlflow.log_param("evaluated_model_run_id", model_run_id)
    mlflow.log_param("dagster_run_id", dagster_run_id)

    return estimation_results


def save_evaluation_results(  # noqa PLR0913
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    evaluation_results: dict[str, dict[str, float]],
    data_storage: DataStorage,
    jobname: Optional[str | Path] = "",
    logger: Optional[Logger] = None,
):
    """
    Save the flow evaluation results to a file.

    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        evaluation_results (dict): Dictionary containing the evaluation results to save.
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        jobname (Optional[str | Path]): Job_name of dagster run. Optional defaults to empty string.
            Used to create subdirectory for saving results.
        logger: A logger object to use for logging messages.
    """

    filepath = Path(*[jobname, Filenames.flow_estimations])

    with data_storage.open_write_stream(filepath) as file:
        with h5py.File(file, "w") as h5_file:
            for phase, phase_flowdata in flowdata_estimations.items():
                timestamps = np.array([flowdata.timestamp for flowdata in phase_flowdata])
                flow_estimations = np.array([flowdata.flowrate for flowdata in phase_flowdata])
                outlier_scores = np.array([flowdata.outlier_score for flowdata in phase_flowdata])
                flow_references = np.array(
                    [flowdata.flowrate for flowdata in flowdata_references[phase]]
                )
                grp = h5_file.create_group(phase)
                grp.create_dataset("timestamps", data=timestamps)
                grp.create_dataset("flow_estimations", data=flow_estimations)
                grp.create_dataset("flow_references", data=flow_references)
                grp.create_dataset("outlier_scores", data=outlier_scores)

    filepath = Path(*[jobname, Filenames.evaluation_metrics])
    with data_storage.open_write_stream(filepath) as file:
        with h5py.File(file, "w") as h5_file:
            for phase, results in evaluation_results.items():
                grp = h5_file.create_group(phase)
                for key, value in results.items():
                    logger.info(f"Flow evaluation result for phase {phase}, key {key}: {value}")
                    grp.create_dataset(key, data=value)

    if logger:
        logger.info(f"Flow evaluation results saved to: {filepath}")


def load_evaluation_results(
    data_storage: DataStorage,
    logger: Optional[Logger] = None,
):
    """
    Save the flow evaluation results to a file.

    Args:
        evaluation_results (dict): Dictionary containing the evaluation results to save.
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        subdir (Optional[str | Path]): Subdirectory where the results should be saved.
              E.G. Job_name of dagster run. Optional defaults to empty string.
        logger: A logger object to use for logging messages.
    """

    filepath = Path(*[Jobnames.autocalibration_test, Filenames.flow_estimations])

    timestamps = {}
    flow_estimations = {}
    flow_references = {}
    outlier_scores = {}
    with data_storage.get(filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            for phase, phase_grp in hdf5_file.items():
                timestamps[phase] = phase_grp["timestamps"][:]
                flow_estimations[phase] = np.squeeze(phase_grp["flow_estimations"][:])
                flow_references[phase] = np.squeeze(phase_grp["flow_references"][:])
                outlier_scores[phase] = np.squeeze(phase_grp["outlier_scores"][:])
    filepath = Path(*[Jobnames.autocalibration_test, Filenames.evaluation_metrics])

    evaluation_results = {}
    with data_storage.get(filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            for phase, phase_grp in hdf5_file.items():
                evaluation_results[phase] = {}
                for metric, metric_grp in phase_grp.items():
                    evaluation_results[phase][metric] = metric_grp[()]

    if logger:
        logger.info(f"Flow evaluation results loaded from: {filepath}")

    return timestamps, flow_estimations, flow_references, evaluation_results
