"""This module contains the TemperatureCorrectionModel class and related functions used for
correcting the influence of temperature on embedding data in the autocalibration process.
"""

import logging
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from flowanalyzer.data.baseauxiliarymodel import BaseAuxiliaryModel
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.schema import Phase


class TemperatureCorrectionModel(BaseAuxiliaryModel):
    """
    Class handling the temperature correction for the embeddings in the autocalibration model.
    """

    models: dict[str, list[Pipeline | None]]
    polynom_degree: int

    def __init__(
        self,
        train_data_len: int = 0,
        models: dict[str, list[Pipeline | None]] | None = None,
        polynom_degree: int = 3,
    ):
        """
        Initialize the TemperatureCorrectionModel instance for the Autocalibration.

        Args:
            train_data_len: Total amount of data used for training the model. Defaults to 0.
            models: Optional dictionary containing the temperature correction models
                    for each phase. If None, an empty dictionary is created.
            polynom_degree: Degree of the polynomial functions used in the temperature correction
                        model. Optional, defaults to 3.
        """
        super().__init__(train_data_len=train_data_len)
        self.models = models if models is not None else {}
        self.polynom_degree = polynom_degree

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.
        temperature_correction_model.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the temperature correction model.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.temperature_correction,
            ]
        )

    def as_dict(self) -> dict[str, dict[str, list[int]]]:
        """
        Convert the TemperatureCorrectionModel instance to a dictionary.

        Returns:
            dict: Dictionary representation of the temperature correction model.
        """
        return {
            **super().as_dict(),
            "models": self.models,
            "polynom_degree": self.polynom_degree,
        }

    def fit(
        self,
        data: dict[str, list[Embedding]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the temperature correction model for the considered phase based on the provided
        embeddings and the temperature data stored in the embedding class. This method defines a
        Bayesian Ridge Regression model for each dimension in the embedding, which mitigates the
        influence of temperature on the embedding features.

        Args:
            data: Dictionary of Embedding lists to use for fitting, keyed by phase.
            logger: A logger object to use for logging messages.
        """

        for phase, embeddings in data.items():
            if embeddings[0].temperature is None:
                raise ValueError(f"Embeddings for phase {phase} do not contain temperature data.")
            embeddings_array = np.squeeze(
                np.array([embedding.get_combined_embedding() for embedding in embeddings])
            )
            temperature_array = np.array([embedding.temperature for embedding in embeddings])

            embedding_dimension = embeddings_array.shape[1]

            self.models[phase] = []

            for dimension_idx in range(embedding_dimension):
                # apply temperature correction only if correlation is strong enough
                corr_factor, p_val = pearsonr(embeddings_array[:, dimension_idx], temperature_array)
                if corr_factor > 0.2 and p_val < 0.05:  # noqa PLR2004
                    model = Pipeline(
                        [
                            ("poly", PolynomialFeatures(degree=self.polynom_degree)),
                            ("ridge", BayesianRidge()),
                        ]
                    )
                    model.fit(temperature_array.reshape(-1, 1), embeddings_array[:, dimension_idx])
                    self.models[phase].append(model)
                else:
                    self.models[phase].append(None)
        self.train_data_len = min(len(embeddings) for embeddings in data.values())
        if logger:
            logger.info(
                f"Temperature correction models fitted on {self.train_data_len} embeddings."
            )

    def apply(
        self, data: dict[str, list[Embedding]], logger: logging.Logger | None = None
    ) -> dict[str, list[Embedding]]:
        """
        Apply temperature correction to a given set of embeddings based on the provided temperature
        correction models for all phases.

        Args:
            data: Dictionary of Embedding lists to use for correction, keyed by phase.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            dict[str, list[Embedding]]: A new dictionary of Embeddings with temperature correction
                applied.
        """

        self.validate()

        corrected_embeddings = {}
        for phase, embeddings in data.items():
            corrected_embeddings[phase] = []
            for embedding in embeddings:
                corrected_embedding = self._apply_temperature_correction(
                    phase=phase,
                    embedding=embedding,
                )
                corrected_embeddings[phase].append(corrected_embedding)

        return corrected_embeddings

    def _apply_temperature_correction(
        self,
        phase: str,
        embedding: Embedding,
    ) -> Embedding:
        """
        Apply temperature correction to a given embedding based on the provided temperature
        correction models.

        Args:
            phase: Phase for which the temperature correction is being done.
            embedding: Embedding object containing the embedding data.

        Returns:
            Embedding: A new Embedding object with preprocessed data.
        """
        embedding_data = embedding.get_combined_embedding()
        if embedding_data.shape[0] != len(self.models[phase]):
            raise ValueError(
                "Embedding dimension does not match the number of temperature correction models."
            )
        for idx_in_embedding, model in enumerate(self.models[phase]):
            if model is not None:
                temp_feature = np.array([[embedding.temperature]])
                correction = model.predict(temp_feature)[0]
                embedding_data[idx_in_embedding] -= correction

        return embedding.set_combined_embedding(data=embedding_data)

    def validate(self) -> bool:
        """
        Validate the TemperatureCorrectionModel instance.

        Raises:
            ValueError: If any of the model parameters are invalid.

        Returns:
            bool: True if the model is valid.
        """
        super().validate()

        if not isinstance(self.polynom_degree, int) or self.polynom_degree <= 0:
            raise ValueError(
                f"TemperatureCorrectionModel 'polynom_degree' must be a positive integer, "
                f"got {self.polynom_degree}."
            )

        # Check for unexpected phase keys
        if any(key not in Phase.list_all() for key in self.models.keys()):
            raise ValueError(
                f"Unexpected phase keys found in {self.__class__.__name__}. "
                f"Expected keys: {Phase.list_all()}, "
                f"Got: {set(self.models.keys())}",
            )

        return True
