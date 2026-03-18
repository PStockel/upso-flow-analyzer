"""This module contains the PreprocessingParameters class and related functions used for
preprocessing the embeddings before applying the autocalibration model.
"""

import logging
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseauxiliarymodel import BaseAuxiliaryModel
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.schema import Phase


class GramSchmidtPreprocessing(BaseAuxiliaryModel):
    """
    Class handling the preprocessing of fingerprint embeddings in the
    autocalibration model. The preprocessing involves selecting features based on
    their correlation with flow data using a Gram-Schmidt orthogonalization to remove redundancy.

    The PreprocessingParams class supports
    different parameters for the different flow phases.
    """

    correlation_factors: dict[str, list[float]]
    feature_indices: dict[str, list[int]]
    feature_scaling: dict[str, list[float]]
    embedding_means: dict[str, np.ndarray]
    min_embedding_norm: float

    def __init__(
        self,
        train_data_len: int = 0,
        feature_indices: dict[str, list[int]] | None = None,
        feature_scaling: dict[str, list[float]] | None = None,
        embedding_means: dict[str, list[float]] | None = None,
        min_embedding_norm: float = 1e-3,
    ):
        """
        Initialize the Autocalibration EmbeddingPreprocessing instance.

        Args:
            train_data_len: Total number of training samples used so far. This is
                forwarded to the BaseAuxiliaryModel and can be used for bookkeeping.
            feature_indices: Mapping from phase name to the list of feature indices
                to extract from the embeddings for that phase.
            feature_scaling: Mapping from phase name to scaling factors for each
                selected feature index in that phase.
            embedding_means: Mapping from phase name to the mean embedding vector
                (as a sequence of floats) for that phase. These will be converted
                to numpy arrays internally.
            min_embedding_norm: Minimum norm for an embedding dimension to be
                considered during feature selection.
        """
        super().__init__(train_data_len=train_data_len)
        self.feature_indices = feature_indices or {}
        self.feature_scaling = feature_scaling or {}
        self.min_embedding_norm = min_embedding_norm
        self.embedding_means = (
            {phase: np.array(mean) for phase, mean in embedding_means.items()}
            if embedding_means is not None
            else {}
        )
        self.correlation_factors = {}

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.
        preprocessing_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the preprocessing parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.preprocessing_parameters,
            ]
        )

    def as_dict(self) -> dict[str, dict[str, list[int]]]:
        """
        Convert the EmbeddingPreprocessingParams instance to a dictionary.

        Returns:
            dict: Dictionary representation of the preprocessing parameters.
        """
        return {
            **super().as_dict(),
            "feature_indices": self.feature_indices,
            "feature_scaling": self.feature_scaling,
            "embedding_means": {
                phase: mean.tolist() for phase, mean in self.embedding_means.items()
            },
            "min_embedding_norm": self.min_embedding_norm,
        }

    def fit(
        self,
        data: dict[str, list[Embedding]],
        logger: logging.Logger | None = None,
        number_of_selected_features: int | None = None,
        flow_references: dict[str, list[FlowData]] | None = None,
        **kwargs,
    ) -> None:
        """
        Fit the preprocessing model for the considered phase based on the provided embeddings.
        This method calculates the correlation between each feature in the embeddings and the
        flow data and selects the top features based on the specified number of selected features.

        Args:
            data: List of Embedding objects containing the embedding data to use for updating.
            logger: Optional logger for logging information during the update process.
            number_of_selected_features: Number of features to select based on correlation.
            flow_references: Dictionary mapping phases to lists of FlowData objects.
            kwargs: Additional keyword arguments (not used here).

        Raises:
            ValueError: If flow_references keys are invalid.
        """
        if not all(key in Phase.list_all() for key in flow_references.keys()):
            invalid_keys = [key for key in flow_references.keys() if key not in Phase.list_all()]
            raise ValueError(
                f"flow_references contains invalid phase keys: {invalid_keys}. "
                f"Valid phase keys are: {Phase.list_all()}"
            )

        self.embedding_means = {}
        for phase, embeddings in data.items():
            embeddings_array = np.squeeze(
                np.array([embedding.embedding_data for embedding in embeddings])
            )

            self.embedding_means[phase] = np.mean(embeddings_array, axis=0)
            embeddings_array = embeddings_array - self.embedding_means[phase]

            reference_array = np.array([flow_data.flowrate for flow_data in flow_references[phase]])
            reference_array = reference_array - np.mean(reference_array)

            self.feature_scaling[phase] = []
            self.feature_indices[phase] = []
            self.correlation_factors[phase] = []
            for _ in range(number_of_selected_features):
                embedding_norms, correlations = self._calculate_norms_and_correlations(
                    embeddings_array=embeddings_array, reference_array=reference_array
                )

                # prevent selecting dimensions with very low norm to avoid numerical issues and the
                # generation of flowestimation outliers in inference
                correlations[embedding_norms < self.min_embedding_norm] = 0.0

                maximum_correlation_idx = np.argmax(correlations)
                most_correlated_embedding_dimension = embeddings_array[:, maximum_correlation_idx]
                projection = (
                    np.dot(embeddings_array.T, most_correlated_embedding_dimension)
                    / embedding_norms[maximum_correlation_idx] ** 2
                )
                projection[maximum_correlation_idx] = 1.0
                # the correlation with itself should always be 1.0.
                # To prevent errors from limited bit size we set it manually
                embeddings_array = (
                    embeddings_array - np.outer(projection, most_correlated_embedding_dimension).T
                )

                self.correlation_factors[phase].append(correlations[maximum_correlation_idx])
                scaling = np.std(most_correlated_embedding_dimension)
                self.feature_scaling[phase].append(scaling if scaling > 0 else 1.0)
                self.feature_indices[phase].append(maximum_correlation_idx)

        self.train_data_len = min([len(v) for v in data.values()])
        self.validate()

        log_msg = f"{self.__class__.__name__} fitted for {len(data)} embeddings. "
        logger.info(log_msg) if logger else print(log_msg)

    @staticmethod
    def _calculate_norms_and_correlations(
        embeddings_array: np.ndarray, reference_array: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate norms and correlations between embedding vectors and reference data vector.
        Args:
            embeddings_array: Array of shape (num_samples, embedding_dimension)
                containing the embedding data.
            reference_array: Array of shape (num_samples,) containing the reference data.
        Returns:
            tuple: A tuple containing:
                - np.ndarray: Array of norms for each embedding dimension.
                - np.ndarray: Array of correlations between each embedding dimension
        """

        reference_norm = np.linalg.norm(reference_array)
        embedding_norms = []
        correlations = []

        # sweep along embedding vectors using the flow reference calculating the flow correlation
        # at each index idx
        for idx_in_embedding in range(embeddings_array.shape[1]):
            embedding_vals_for_idx = embeddings_array[:, idx_in_embedding]

            embedding_norm_for_idx = np.linalg.norm(embedding_vals_for_idx)
            embedding_norms.append(embedding_norm_for_idx)
            # prevent division by zero
            if embedding_norm_for_idx == 0 or reference_norm == 0:
                correlation_for_idx = 0.0
            else:
                correlation_for_idx = np.dot(embedding_vals_for_idx, reference_array) / (
                    embedding_norm_for_idx * reference_norm
                )
            correlations.append(correlation_for_idx)

        return np.array(embedding_norms), np.array(correlations)

    def validate(self) -> bool:
        """
        Validate the preprocessing parameters.

        Returns:
            bool: True if all parameters are valid
        """

        self._validate_phase_keys()
        # reuse basic checks for data qualitiy and state consistency
        super().validate()
        self._validate_feature_indices()

        return True

    def _validate_phase_keys(self) -> None:
        """Validate basic parameter types and structure.

        Raises:
            ValueError: If feature_indices is not a dictionary or contains invalid phase keys.
        """
        if not isinstance(self.feature_indices, dict):
            raise ValueError("feature_indices must be a dictionary")
        if any(key not in Phase.list_all() for key in self.feature_indices.keys()):
            raise ValueError(
                f"feature_indices keys must be among {Phase.list_all()}, "
                f"got {list(self.feature_indices.keys())}"
            )

    def _validate_feature_indices(self) -> None:
        """
        Validate feature_indices parameter.
        Raises:
            ValueError: If feature_indices is invalid.
        """
        for phase, indices in self.feature_indices.items():
            # Validate indices list
            if not isinstance(indices, list):
                raise ValueError(
                    f"Feature indices for phase '{phase}' "
                    f"must be a list, got {type(indices).__name__}"
                )

            # Skip validation for empty lists (valid initial state)
            if not indices:
                continue

            # Validate individual indices
            for i, idx in enumerate(indices):
                if not isinstance(idx, int) and not isinstance(idx, np.integer):
                    raise ValueError(
                        f"Feature index at position {i} for phase '{phase}' must be an integer, "
                        f"got {type(idx).__name__}"
                    )

                if idx < 0:
                    raise ValueError(
                        f"Feature index {idx} for phase '{phase}' must be non-negative"
                    )

            # Check for duplicate indices
            if len(indices) != len(set(indices)):
                duplicates = [idx for idx in set(indices) if indices.count(idx) > 1]
                raise ValueError(
                    f"Duplicate feature indices found for phase '{phase}': {duplicates}"
                )

    def _validate_feature_bounds(self, embedding_dimension: int, phase: str) -> None:
        """
        Validate that feature indices are within bounds for a specific embedding dimension.
        This method can be called externally when embedding dimensions are known.

        Args:
            embedding_dimension: The total number of features in the embedding
            phase: The phase to validate

        Raises:
            ValueError: If any feature indices are out of bounds
        """
        if phase not in self.feature_indices:
            return  # No indices to validate for this phase

        indices = self.feature_indices[phase]
        if not indices:
            return  # Empty list is valid

        max_valid_index = embedding_dimension - 1
        out_of_bounds = [idx for idx in indices if idx >= embedding_dimension]

        if out_of_bounds:
            raise ValueError(
                f"Feature indices out of bounds for phase '{phase}'. "
                f"Embedding dimension: {embedding_dimension}, "
                f"Max valid index: {max_valid_index}, "
                f"Out of bounds indices: {out_of_bounds}"
            )

    def apply(
        self, data: dict[str, list[Embedding]], logger: logging.Logger | None = None
    ) -> dict[str, list[Embedding]]:
        """
        Apply embedding preprocessing to a given set of embeddings  for all phases.

        Args:
            data: Dictionary of Embedding lists to use for correction, keyed by phase.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            dict[str, list[Embedding]]: A new dictionary of Embeddings with preprocessing
                applied.
        """

        self.validate()

        preprocessed_embeddings = {}
        for phase, embeddings in data.items():
            preprocessed_embeddings[phase] = self._apply_preprocessing(
                phase=phase,
                embeddings=embeddings,
            )
        return preprocessed_embeddings

    def _apply_preprocessing(
        self, phase: str, embeddings: list[Embedding], logger: logging.Logger | None = None
    ) -> list[Embedding]:
        """
        Preprocess the embedding data for the given phase

        Args:
            phase: Phase for which the preprocessing is being done.
            embeddings: List of Embedding objects containing the embedding data to preprocess.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[Embedding]: A new list of Embedding objects with preprocessed data.
        """

        embeddings_array = (
            np.array([embedding.embedding_data for embedding in embeddings])
            - self.embedding_means[phase]
        )

        if logger:
            logger.info(
                f"Applying Gram-Schmidt preprocessing for phase '{phase}' on "
                f"{embeddings_array.shape[0]} embeddings."
            )
        preprocessed_array = np.zeros((embeddings_array.shape[0], len(self.feature_indices[phase])))
        for iter_idx, maximum_correlation_idx in enumerate(self.feature_indices[phase]):
            if logger:
                logger.info(f"Selected feature {iter_idx} of {len(self.feature_indices[phase])}.")
            most_correlated_embedding_dimension = embeddings_array[:, maximum_correlation_idx]
            preprocessed_array[:, iter_idx] = (
                most_correlated_embedding_dimension / self.feature_scaling[phase][iter_idx]
            )
            if iter_idx == len(self.feature_indices[phase]) - 1:
                break
            squared_norm_most_correlated = np.dot(
                most_correlated_embedding_dimension, most_correlated_embedding_dimension
            )
            if squared_norm_most_correlated == 0:
                # When the norm-squared of the most_correlated_embedding_dimension is zero,
                # that vector is (numerically) the zero vector. In this degenerate case,
                # np.dot(embeddings_array.T, most_correlated_embedding_dimension) is also zero,
                # so the Gram-Schmidt projection term is identically zero regardless of the
                # nonzero value chosen for the denominator. Using 1.0 here only prevents a
                # division-by-zero exception and does not change the mathematical result.
                squared_norm_most_correlated = 1.0
                logger.warning(
                    f"Norm of most correlated embedding dimension for Gram-Schmidt projection is "
                    f"zero for phase '{phase}' at iteration {iter_idx}. "
                    f"Setting to 1.0 to avoid division by zero."
                ) if logger else print(
                    f"Norm of most correlated embedding dimension for Gram-Schmidt projection is "
                    f"zero for phase '{phase}' at iteration {iter_idx}. "
                    f"Setting to 1.0 to avoid division by zero."
                )
            projection = (
                np.dot(embeddings_array.T, most_correlated_embedding_dimension)
                / squared_norm_most_correlated
            )
            embeddings_array = (
                embeddings_array - np.outer(projection, most_correlated_embedding_dimension).T
            )

        return [
            Embedding(
                timestamp=embedding.timestamp,
                embedding_data=preprocessed_array[idx, :],
                source_file=embedding.source_file,
                temperature=embedding.temperature,
            )
            for idx, embedding in enumerate(embeddings)
        ]
