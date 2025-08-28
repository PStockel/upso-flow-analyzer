"""This module contains the AutoCalibrationModel class and related functions"""

import io
import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.file import ModelFile
from flowanalyzer.utils.filenames import Dirnames, Filenames, Jobnames


class AutoCalibrationModel:
    """
    Class to hold the autocalibration model
    """

    id: str
    file: ModelFile
    device: torch.device
    model: dict[str, None | BayesianRidge]

    def __init__(
        self,
        model_storage: DataStorage,
        model_id: str,
        model: Optional[dict[str, None | BayesianRidge]] = {},
    ):
        """
        Initialize the AutoCalibrationModel instance.

        """
        self.id = model_id
        self.file = ModelFile(model_storage=model_storage, filepath=self._get_path())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model

    def _get_path(self) -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as Dirnames.autocalibration_model/Filenames.
        autocalibration_model.

        Returns:
            Path to the file path for the autocalibration model.
        """
        return Path(*[Dirnames.autocalibration_model, self.id, Filenames.autocalibration_model])

    def save(
        self,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the model to a file.
        Output path is defined as Dirnames.autocalibration_model/Filenames.
        autocalibration_model.

        Args:
            logger: A logger object to use for logging messages.
        """
        file_path = self._get_path()
        with io.BytesIO() as buffer:
            np.save(buffer, self.model, allow_pickle=True)
            buffer.seek(0)
            self.file.model_storage.put(file_path, buffer)
        if logger:
            logger.info(f"Autocalibration model saved to: {file_path}")

    def load(self, logger: Optional[logging.Logger] = None) -> None:
        """
        Load the model from a file.

        Args:
            logger: A logger object to use for logging messages.
        """
        try:
            with self.file.model_storage.get(self._get_path()) as file:
                loaded_data = np.load(file, allow_pickle=True).item()
                self.model = loaded_data
            log_msg = f"Autocalibration model loaded from: {self._get_path()}"
            logger.info(log_msg) if logger else print(log_msg)
        except FileNotFoundError:
            error_msg = f"Model file not found at {self._get_path()}. Using default."
            logger.warning(error_msg) if logger else print(error_msg)
        except Exception as error:
            error_msg = f"Failed to load model from {self._get_path()}: {error}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def fit(  # noqa: PLR0913
        self,
        phase,
        embeddings: list[Embedding],
        flowdata_reference: list[FlowData],
        bayes_alpha_1: float,
        bayes_alpha_2: float,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the normalization parameters for the considered phase based on the provided embeddings.

        Args:
            phase: The phase for which to fit the normalization parameters.
            embeddings: List of Embedding objects containing the embedding data used for fitting.
            flowdata_reference: FlowData object containing the reference flow rates used for
                model fitting.
            bayes_alpha_1: Hyperparameter for Bayesian Ridge regression.
            bayes_alpha_2: Hyperparameter for Bayesian Ridge regression.
            logger: A logger object to use for logging messages.
        """

        x = np.squeeze(np.array([embedding.embedding_data for embedding in embeddings]))
        y = np.squeeze(np.array([flowdata.flowrate for flowdata in flowdata_reference]))

        self.model[phase] = BayesianRidge(alpha_1=bayes_alpha_1, alpha_2=bayes_alpha_2)
        self.model[phase].fit(x, y)

        y_pred = self.model[phase].predict(x)
        log_msg = f"[{phase}] r2 score of estimator: {r2_score(y, y_pred)} ."
        logger.info(log_msg) if logger else print(log_msg)
        self.model[phase].fit(x, y)

    def predict_flowrate(self, phase: str, embedding: Embedding) -> float:
        """
        Predict the flow rate for a given phase and embedding using the autocalibration model.

        Args:
            phase (str): The phase for which to predict the flow rate.
            embedding (Embedding): The embedding object containing the data to use for prediction.
            model (AutoCalibrationModel): The autocalibration model to use for prediction.

        Returns:
            float: The predicted flow rate.
        """

        if phase not in self.model:
            raise ValueError(f"No model found for phase '{phase}'")
        flowrate_prediction = self.model[phase].predict(embedding.embedding_data.reshape(1, -1))[0]

        return flowrate_prediction


def evaluate_estimations(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data.
    Args:
        estimations (FlowData): The flow estimations to evaluate.
        references (FlowData): The reference flow data to compare against.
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
        evaluation_results (dict): Dictionary containing the evaluation results to save.
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        subdir (Optional[str | Path]): Subdirectory where the results should be saved.
              E.G. Job_name of dagster run. Optional defaults to empty string.
        logger: A logger object to use for logging messages.
    """

    filepath = Path(*[jobname, Filenames.flow_estimations])

    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as file:
            for phase, phase_flowdata in flowdata_estimations.items():
                timestamps = np.array([flowdata.timestamp for flowdata in phase_flowdata])
                flow_estimations = np.array([flowdata.flowrate for flowdata in phase_flowdata])
                flow_references = np.array(
                    [flowdata.flowrate for flowdata in flowdata_references[phase]]
                )
                grp = file.create_group(phase)
                grp.create_dataset("timestamps", data=timestamps)
                grp.create_dataset("flow_estimations", data=flow_estimations)
                grp.create_dataset("flow_references", data=flow_references)
        buffer.seek(0)
        data_storage.put(filepath, buffer)

    filepath = Path(*[jobname, Filenames.evaluation_metrics])
    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as file:
            for phase, results in evaluation_results.items():
                grp = file.create_group(phase)
                for key, value in results.items():
                    logger.info(f"Flow evaluation result for phase {phase}, key {key}: {value}")
                    grp.create_dataset(key, data=value)
        buffer.seek(0)
        data_storage.put(filepath, buffer)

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
                flow_estimations[phase] = phase_grp["flow_estimations"][:]
                flow_references[phase] = phase_grp["flow_references"][:]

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
