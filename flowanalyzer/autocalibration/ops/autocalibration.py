"""This module contains the AutoCalibrationModel class and related functions"""

import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import r2_score

from flowanalyzer.autocalibration.config import AutoCalibrationConfig
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


class AutoCalibrationModel:
    """
    Class to hold the autocalibration model
    """

    model: dict[str, None | BayesianRidge]

    def __init__(self, model: Optional[dict[str, None | BayesianRidge]] = {}):
        """
        Initialize the AutoCalibrationModel instance.

        """
        self.model = model

    @classmethod
    def _get_file_path(cls) -> Path:
        """Helper class method to get the common save/load file path."""
        data_path = Path(get_data_path())
        return data_path / Dirnames.autocalibration_model / Filenames.autocalibration_model

    def as_dict(self) -> dict[str, dict[str, None | BayesianRidge]]:
        """
        Convert the NormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {"model": self.model}

    def save(self, logger: Optional[logging.Logger] = None):
        """
        Save the normalization parameters to a file.

        Args:
            logger: A logger object to use for logging messages.
        """
        file_path = self._get_file_path()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(file_path, self.as_dict(), allow_pickle=True)
        if logger:
            logger.info(f"Autocalibration model saved to: {file_path}")

    @classmethod
    def load(cls, logger: Optional[logging.Logger] = None) -> "AutoCalibrationModel":
        """
        Load the normalization parameters from a file and return a
        NormalizationParameters instance.

        Args:
            logger: A logger object to use for logging messages.

        Returns:
            NormalizationParameters: An instance of NormalizationParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path()
        try:
            loaded_data = np.load(file_path, allow_pickle=True).item()
            log_msg = f"Autocalibration model loaded from: {file_path}"
            logger.info(log_msg) if logger else print(log_msg)
            return cls(**loaded_data)
        except FileNotFoundError:
            error_msg = (
                f"Normalization parameters file not found at {file_path}. Returning new instance."
            )
            logger.warning(error_msg) if logger else print(error_msg)
            return cls()
        except Exception as e:
            error_msg = f"Failed to load normalization parameters from {file_path}: {e}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def fit(
        self,
        phase,
        embeddings: list[Embedding],
        reference: FlowData,
        config: AutoCalibrationConfig,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the normalization parameters for the considered phase based on the provided embeddings.

        Args:
            phase: The phase for which to fit the normalization parameters.
            embeddings: List of Embedding objects containing the embedding data to use for fitting.
        """

        x = np.squeeze(np.array([embedding.embedding_data for embedding in embeddings]))
        y = np.squeeze(reference.flowrates)

        self.model[phase] = BayesianRidge(
            alpha_1=config.bayes_alpha_1, alpha_2=config.bayes_alpha_2
        )
        self.model[phase].fit(x, y)

        y_pred = self.model[phase].predict(x)
        log_msg = f"[{phase}] r2 score of estimator: {r2_score(y, y_pred)} ."
        logger.info(log_msg) if logger else print(log_msg)
        self.model[phase].fit(x, y)


def predict_flow_rate(phase: str, embedding: Embedding, model: AutoCalibrationModel) -> float:
    """
    Predict the flow rate for a given phase and embedding using the autocalibration model.

    Args:
        phase (str): The phase for which to predict the flow rate.
        embedding (Embedding): The embedding object containing the data to use for prediction.
        model (AutoCalibrationModel): The autocalibration model to use for prediction.

    Returns:
        float: The predicted flow rate.
    """

    if phase not in model.model:
        raise ValueError(f"No model found for phase '{phase}'")

    prediction = model.model[phase].predict(embedding.embedding_data.reshape(1, -1))[0]
    return prediction


def evaluate_estimations(estimations: dict[str, FlowData], references: dict[str, FlowData]):
    """
    Evaluate the flow estimations against the reference data.
    Args:
        estimations (FlowData): The flow estimations to evaluate.
        references (FlowData): The reference flow data to compare against.
    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    estimation_results = {}
    for phase, estimation in estimations.items():
        rms = np.sqrt(
            np.mean((np.squeeze(estimation.flowrates) - references[phase].flowrates) ** 2)
        )
        estimation_results[phase] = {"rms": rms}
        corr = pearsonr(np.squeeze(estimation.flowrates), np.squeeze(references[phase].flowrates))
        estimation_results[phase]["correlation"] = corr[0]
        estimation_results[phase]["p_value"] = corr[1]

    return estimation_results


def save_evaluation_results(evaluation_results, logger: Optional[logging.Logger] = None):
    """
    Save the flow evaluation results to a file.

    Args:
        evaluation_results (dict): Dictionary containing the evaluation results to save.
        logger: A logger object to use for logging messages.
    """

    file_path = Path(get_data_path()) / Dirnames.autocalibration / "evaluation_results.hdf5"

    with h5py.File(file_path, "w") as f:
        for phase, results in evaluation_results.items():
            grp = f.create_group(phase)
            for key, value in results.items():
                grp.create_dataset(key, data=value)
    if logger:
        logger.info(f"Flow evaluation results saved to: {file_path}")
