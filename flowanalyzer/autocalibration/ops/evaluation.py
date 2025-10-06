"""This module contains the AutoCalibrationModel class and related functions"""

import logging
from pathlib import Path
from typing import Optional

import h5py
import mlflow
import numpy as np
from scipy.stats import pearsonr

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Filenames, Jobnames


def evaluate_estimations(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    model_run_id: str,
    dagster_run_id: str,
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data.

    Args:
        flowdata_estimations (FlowData): The flow estimations to evaluate.
        flowdata_references (FlowData): The reference flow data to compare against.

    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    estimation_results = {}
    for phase, flowdata_estimations_per_phase in flowdata_estimations.items():
        estimated_flowrates = [flowdata.flowrate for flowdata in flowdata_estimations_per_phase]
        references_flowrates = [flowdata.flowrate for flowdata in flowdata_references[phase]]
        rms = np.sqrt(
            np.mean((np.squeeze(estimated_flowrates) - references_flowrates) ** 2),
        )
        estimation_results[phase] = {"rms": rms}
        corr = pearsonr(np.squeeze(estimated_flowrates), np.squeeze(references_flowrates))
        estimation_results[phase]["correlation"] = corr[0]
        estimation_results[phase]["p_value"] = corr[1]

        mlflow.log_metric(f"{phase}_test_rms", rms)
        mlflow.log_metric(f"{phase}_test_corr", corr[0])
        mlflow.log_metric(f"{phase}_test_p_value", corr[1])

    mlflow.log_param("evaluated_model_run_id", model_run_id)
    mlflow.log_param("dagster_run_id", dagster_run_id)

    return estimation_results


def save_evaluation_results(  # noqa PLR0913
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    evaluation_results: dict[str, dict[str, float]],
    data_storage: DataStorage,
    jobname: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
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
                flow_references = np.array(
                    [flowdata.flowrate for flowdata in flowdata_references[phase]]
                )
                grp = h5_file.create_group(phase)
                grp.create_dataset("timestamps", data=timestamps)
                grp.create_dataset("flow_estimations", data=flow_estimations)
                grp.create_dataset("flow_references", data=flow_references)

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
    logger: Optional[logging.Logger] = None,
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
    with data_storage.get(filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            for phase, phase_grp in hdf5_file.items():
                timestamps[phase] = phase_grp["timestamps"][:]
                flow_estimations[phase] = np.squeeze(phase_grp["flow_estimations"][:])
                flow_references[phase] = np.squeeze(phase_grp["flow_references"][:])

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
