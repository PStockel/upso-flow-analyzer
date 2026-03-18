"""This module contains the PreprocessingParameters class and related functions used for
preprocessing the embeddings before applying the autocalibration model.
"""

import logging
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.schema import Phase


class CrossCorrPreprocessing(BaseParameters):
    """
    Class handling the preprocessing of fingerprint embeddings in the
    autocalibration model. The preprocessing involves selecting features based on
    their correlation with flow data using cross-correlation analysis.

    The PreprocessingParams class supports
    different parameters for the different flow phases.
    """

    feature_indices: dict[str, list[int]]
    correlation_factors: dict[str, list[float]]
    previous_idx_embedding_norms: dict[str, list[np.floating]]
    previous_reference_norm: dict[str, np.floating]
    previous_correlations: dict[str, list[list[np.floating]]]

    def __init__(
        self,
        total_data_seen: int = 0,
        feature_indices: dict[str, list[int]] | None = None,
        previous_idx_embedding_norms: dict[str, list[np.floating]] | None = None,
        previous_reference_norm: dict[str, np.floating] | None = None,
        previous_correlations: dict[str, list[list[np.floating]]] | None = None,
    ):
        """
        Initialize the Autocalibration EmbeddingPreprocessingParams instance.

        Args:
            total_data_seen: Total number of data samples seen so far.
            feature_indices: indexes of features to extract.
            previous_idx_embedding_norms: Norms of the embedding index vectors
                (vector of all embedding values at one index idx). Contains information
                on norms calculated in the previous update step used for correlation calculation.
            previous_reference_norm: Norm of the reference data vector. Contains information
                on norm calculated in the previous update step used for correlation calculation.
            previous_correlations: Correlations between embedding vectors and reference data
                vector. Contains information on correlations calculated in the previous update step
                used for correlation calculation.
        """
        super().__init__(total_data_seen=total_data_seen)
        self.feature_indices = feature_indices if feature_indices is not None else {}
        self.correlation_factors = {}
        self.previous_idx_embedding_norms = (
            previous_idx_embedding_norms if previous_idx_embedding_norms is not None else {}
        )
        self.previous_reference_norm = (
            previous_reference_norm if previous_reference_norm is not None else {}
        )
        self.previous_correlations = (
            previous_correlations if previous_correlations is not None else {}
        )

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
            "previous_idx_embedding_norms": self.previous_idx_embedding_norms,
            "previous_reference_norm": self.previous_reference_norm,
            "previous_correlations": self.previous_correlations,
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
        Fit the preprocessing parameters for the considered phase based on the provided data.
        This method is an alias to the update method.

        Args:
            data: Dictionary mapping phases to lists of Embedding objects to
                calculate parameters from.
            logger: Optional logger for logging information during the update process.
            number_of_selected_features: Number of features to select based on correlation with
                flow reference.
            flow_references: Dictionary mapping phases to lists of FlowData objects.
        """
        self.update(
            data=data,
            logger=logger,
            number_of_selected_features=number_of_selected_features,
            flow_references=flow_references,
            **kwargs,
        )

    def update(
        self,
        data: dict[str, list[Embedding]],
        logger: logging.Logger | None = None,
        number_of_selected_features: int | None = None,
        flow_references: dict[str, list[FlowData]] | None = None,
        **kwargs,
    ) -> None:
        """
        Fit the preprocessing parameters for the considered phase based on the provided embeddings.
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

        if self.total_data_seen == 0:
            self._initial_correlation_calculation(
                data=data,
                flow_references=flow_references,
                number_of_selected_features=number_of_selected_features,
            )

        elif self.total_data_seen > 0:
            self._update_correlations(
                data=data,
                flow_references=flow_references,
                number_of_selected_features=number_of_selected_features,
            )

        self.total_data_seen += min([len(v) for v in data.values()])
        self.validate()

        log_msg = (
            f"{self.__class__.__name__} updated for {len(data)} embeddings. "
            f"Total data seen: {self.total_data_seen}."
        )
        logger.info(log_msg) if logger else print(log_msg)

    def _initial_correlation_calculation(
        self,
        data: dict[str, list[Embedding]],
        flow_references: dict[str, list[FlowData]],
        number_of_selected_features: int,
    ) -> None:
        """Perform initial correlation calculation and feature selection.
        Args:
            data: Dictionary mapping phases to lists of Embedding objects.
                containing the embedding data.
            flow_references: Dictionary mapping phases to lists of FlowData objects.
            number_of_selected_features: Number of features to select based on correlation.
        """
        for phase, embeddings in data.items():
            embeddings_array = np.squeeze(
                np.array([embedding.embedding_data for embedding in embeddings])
            )

            reference_array = np.array([flow_data.flowrate for flow_data in flow_references[phase]])

            current_reference_norm, current_idx_embedding_norms, current_correlations = (
                self._calculate_norms_and_correlations(
                    embeddings_array=embeddings_array, reference_array=reference_array
                )
            )
            self._update_historical_data(
                phase=phase,
                reference_norm=current_reference_norm,
                idx_embedding_norms=current_idx_embedding_norms,
                correlations=current_correlations,
            )
            combined_correlations = current_correlations

            self.overwrite_feature_indices(
                phase=phase,
                correlations=combined_correlations,
                number_of_selected_features=number_of_selected_features,
            )

    def _update_correlations(
        self,
        data: dict[str, list[Embedding]],
        flow_references: dict[str, list[FlowData]],
        number_of_selected_features: int,
    ) -> None:
        """Update correlations and feature selection based on new embeddings and flow references.
        Assumes that historical data is already present and valid.
        Args:
            data: Dictionary mapping phases to lists of Embedding objects
                containing the embedding data.
            flow_references: Dictionary mapping phases to lists of FlowData objects.
            number_of_selected_features: Number of features to select based on correlation.
        """

        for phase, embeddings in data.items():
            embeddings_array = np.squeeze(
                np.array([embedding.embedding_data for embedding in embeddings])
            )

            reference_array = np.array([flow_data.flowrate for flow_data in flow_references[phase]])

            current_reference_norm, current_idx_embedding_norms, current_correlations = (
                self._calculate_norms_and_correlations(embeddings_array, reference_array)
            )

            combined_reference_norm = self._calculate_combined_norm(
                previous_norm=self.previous_reference_norm[phase],
                current_norm=current_reference_norm,
            )

            combined_correlations = []
            combined_idx_embedding_norms = []

            for idx, (curr_corr, prev_corr) in enumerate(
                zip(current_correlations, self.previous_correlations[phase])
            ):
                previous_dot_product = self._reconstruct_dot_product(
                    correlation=prev_corr[1],
                    embedding_norm=self.previous_idx_embedding_norms[phase][idx],
                    reference_norm=self.previous_reference_norm[phase],
                )
                current_dot_product = self._reconstruct_dot_product(
                    correlation=curr_corr[1],
                    embedding_norm=current_idx_embedding_norms[idx],
                    reference_norm=current_reference_norm,
                )

                combined_idx_embedding_norm = self._calculate_combined_norm(
                    previous_norm=self.previous_idx_embedding_norms[phase][idx],
                    current_norm=current_idx_embedding_norms[idx],
                )

                combined_idx_embedding_norms.append(combined_idx_embedding_norm)

                idx_combined_correlation = self._calculate_combined_correlation(
                    prev_dot=previous_dot_product,
                    curr_dot=current_dot_product,
                    feature_norm=combined_idx_embedding_norm,
                    ref_norm=combined_reference_norm,
                )
                combined_correlations.append([idx, idx_combined_correlation])

            self._update_historical_data(
                phase=phase,
                reference_norm=combined_reference_norm,
                idx_embedding_norms=combined_idx_embedding_norms,
                correlations=combined_correlations,
            )

            self.overwrite_feature_indices(
                phase=phase,
                correlations=combined_correlations,
                number_of_selected_features=number_of_selected_features,
            )

    def overwrite_feature_indices(
        self, phase: str, correlations: list[list[np.floating]], number_of_selected_features: int
    ) -> None:
        """Overwrite feature indices for a specific phase based on provided correlations.
        Args:
            phase [str]: Phase for which to overwrite feature indices.
            correlations [list[list[np.floating]]]: List of correlations between embedding vectors
                and reference data vector.
            number_of_selected_features [int]: Number of features to select based on correlation.
        """
        absolute_correlations = [[idx, abs(corr)] for idx, corr in correlations]
        self.feature_indices[phase] = []
        self.correlation_factors[phase] = []
        top_feature_correlations = sorted(absolute_correlations, key=lambda x: x[1], reverse=True)
        for id, corr in top_feature_correlations[:number_of_selected_features]:
            self.feature_indices[phase].append(id)
            self.correlation_factors[phase].append(corr)

    @staticmethod
    def _calculate_combined_correlation(
        prev_dot: np.floating,
        curr_dot: np.floating,
        feature_norm: np.floating,
        ref_norm: np.floating,
    ) -> np.floating:
        """Calculate correlation from combined dot products and norms.

        Args:
            prev_dot [np.floating]: Previous dot product value.
            curr_dot [np.floating]: Current dot product value.
            feature_norm [np.floating]: Norm of the feature vector.
            ref_norm [np.floating]: Norm of the reference vector.
        Returns:
            np.floating: Combined correlation value.
        """
        if feature_norm == 0 or ref_norm == 0:
            return 0.0

        return (prev_dot + curr_dot) / (feature_norm * ref_norm)

    @staticmethod
    def _calculate_combined_norm(
        previous_norm: np.floating, current_norm: np.floating
    ) -> np.floating:
        """Calculate the combined norm from previous and current norms.

        Args:
            previous_norm [np.floating]: Previous norm value.
            current_norm [np.floating]: Current norm value.
        Returns:
            np.floating: Combined norm value.
        """
        return np.sqrt(previous_norm**2 + current_norm**2)

    @staticmethod
    def _reconstruct_dot_product(
        correlation: np.floating, embedding_norm: np.floating, reference_norm: np.floating
    ) -> np.floating:
        """Reconstruct the dot product of embedding vector and reference from correlation and norms.
        Args:
            correlation [np.floating]: Correlation between embedding vector and reference
                data vector.
            embedding_norm [np.floating]: Norm of the embedding vector.
            reference_norm [np.floating]: Norm of the reference data vector.

        Returns:
            np.floating: Dot product of embedding vector and reference data vector.
        """
        return correlation * embedding_norm * reference_norm

    def _update_historical_data(
        self,
        phase: str,
        reference_norm: np.floating,
        idx_embedding_norms: list[np.floating],
        correlations: list[list[np.floating]],
    ) -> None:
        """Update the stored historical data with combined values.

        Args:
            reference_norm [np.floating]: Norm of the reference data vector
            idx_embedding_norms [list[np.floating]]: Norm of the embedding index vectors
                (vector of all embedding values at one index idx).
            correlations: Correlations between embedding vectors and reference data vector."""
        self.previous_reference_norm[phase] = reference_norm
        self.previous_idx_embedding_norms[phase] = idx_embedding_norms
        self.previous_correlations[phase] = correlations

    @staticmethod
    def _calculate_norms_and_correlations(
        embeddings_array: np.ndarray, reference_array: np.ndarray
    ) -> tuple[np.floating, list[np.floating], list[list[np.floating]]]:
        """Calculate norms and correlations between embedding vectors and reference data vector.
        Args:
            embeddings_array: Array of shape (num_samples, embedding_dimension)
                containing the embedding data.
            reference_array: Array of shape (num_samples,) containing the reference data.
        Returns:
            tuple: A tuple containing:
                - reference_norm: Norm of the reference data vector.
                - idx_embedding_norms: List of norms of the embedding index vectors.
                - correlations: List of correlations between embedding vectors and reference
                    data vector.
        """

        reference_norm = np.linalg.norm(reference_array)
        idx_embedding_norms = []
        correlations = []

        # sweep along embedding vectors using the flow reference calculating the flow correlation
        # at each index idx
        for idx_in_embedding in range(embeddings_array.shape[1]):
            idx_embedding_vals = embeddings_array[:, idx_in_embedding]

            idx_embedding_norm = np.linalg.norm(idx_embedding_vals)
            idx_embedding_norms.append(idx_embedding_norm)
            # prevent division by zero
            if idx_embedding_norm == 0 or reference_norm == 0:
                idx_correlation = 0.0
            else:
                idx_correlation = np.dot(idx_embedding_vals, reference_array) / (
                    idx_embedding_norm * reference_norm
                )
            correlations.append([idx_in_embedding, idx_correlation])

        return reference_norm, idx_embedding_norms, correlations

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
        self._validate_state_consistency()
        self._validate_data_quality()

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
                if not isinstance(idx, int):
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
            if logger:
                logger.info(
                    f"Applying preprocessing for phase '{phase}' on {len(embeddings)} embeddings."
                )
            preprocessed_embeddings[phase] = self._apply_preprocessing(
                phase=phase,
                embeddings=embeddings,
            )
        return preprocessed_embeddings

    def _apply_preprocessing(self, phase: str, embeddings: list[Embedding]) -> list[Embedding]:
        """
        Preprocess the embedding data using the provided preprocessing parameters.

        Args:
            phase: Phase for which the preprocessing is being done.
            embeddings: List of Embedding objects containing the embedding data to preprocess.
        Returns:
            list[Embedding]: A new list of Embedding objects with preprocessed data.
        """
        preprocessed_embeddings = []
        for embedding in embeddings:
            preprocessed_data = embedding.embedding_data[self.feature_indices[phase]]
            preprocessed_embeddings.append(
                Embedding(
                    timestamp=embedding.timestamp,
                    embedding_data=preprocessed_data,
                    source_file=embedding.source_file,
                    temperature=embedding.temperature,
                )
            )
        return preprocessed_embeddings
