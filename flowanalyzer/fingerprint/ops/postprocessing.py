"""Postprocessing functions for EMAT sensor data."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames


class EmbeddingPostprocessingParams(BaseParameters):
    """
    Class to hold postprocessing parameters for embeddings to reduce their dimensionality
    using PCA.
    """

    embedding_list: list[np.ndarray[float]]
    pca: PCA
    dims_to_keep: int

    def __init__(
        self,
        total_data_seen: int = 0,
        dims_to_keep: int = 2,
        embedding_list: Optional[list[np.ndarray[float]]] | Optional[list[Embedding]] = None,
        pca: Optional[PCA] = None,
    ):
        """
        Initialize the EmbeddingPostprocessingParams instance. Uses PCA for dimensionality
        reduction. Can accept either a list of Embedding objects or a list of flattened
        numpy arrays. Flattened numpy arrays are used when retrieving saved parameters
        from storage.

        Args:
            total_data_seen: Total amount of data seen for these parameters.
            dims_to_keep: Number of dimensions to keep after PCA.
            embedding_list: List of flattened embeddings to be used for postprocessing.
            pca: PCA instance for dimensionality reduction.

        Raises:
            ValueError: If any validation check fails
        """
        self.dims_to_keep = dims_to_keep
        self.pca = pca if pca is not None else PCA(n_components=dims_to_keep)
        self.total_data_seen = total_data_seen

        if embedding_list is not None:
            # When created in runtime, we expect Embedding objects
            if isinstance(embedding_list[0], Embedding):
                self.embedding_list = self._get_flattened_embeddings(
                    embedding_list=embedding_list,
                )
            # For loading from saved parameters
            elif isinstance(embedding_list[0], np.ndarray):
                self.embedding_list = embedding_list
            else:
                raise ValueError(
                    "embedding_list must be a list of Embedding objects or numpy ndarrays",
                )
        else:
            self.embedding_list = []

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.postprocessing_routine.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the postprocessing parameters.
        """
        return Path(*[subdir, Dirnames.parameters, Filenames.postprocessing_parameters_embedding])

    def as_dict(self) -> dict:
        """
        Convert the EmbeddingPostprocessingParams instance to a dictionary.

        Returns:
            dict: Dictionary representation of the postprocessing parameters.
        """
        return {
            "total_data_seen": self.total_data_seen,
            "embedding_list": self.embedding_list,
            "pca": self.pca,
            "dims_to_keep": self.dims_to_keep,
        }

    def update(
        self,
        data: list[Embedding],
        logger: Optional[logging.Logger] = None,
        **kwargs,
    ) -> None:
        """
        Updates the EmbeddingPostprocessingParams instance by adding 'embeddings' to
        the 'embedding_list' and refitting the PCA class again to the updated
        'embedding_list'.

        Args:
            data: List of embedding objects containing the embedding data.
            logger: A logger object to use for logging messages. Optional defaults to None.
            kwargs: Additional keyword arguments (not used here).
        """

        self.embedding_list.extend(self._get_flattened_embeddings(data))

        self.pca.fit(self.embedding_list)

        self.total_data_seen += len(data)
        self.validate()

        log_msg = f"{self.__class__.__name__} updated for {len(data)} embeddings."
        logger.info(log_msg) if logger else print(log_msg)

    @staticmethod
    def _get_flattened_embeddings(embedding_list: list[Embedding]) -> list[np.ndarray]:
        """
        Helper method to extract flattened embedding data from a list of Embedding objects.

        Args:
            embedding_list: List of Embedding objects.
        Returns:
            list[np.ndarray]: List of flattened embedding data arrays.
        """
        return [embedding.embedding_data.flatten() for embedding in embedding_list]

    def validate(self) -> bool:
        """
        Validate the postprocessing parameters.

        Returns:
            bool: True if all parameters are valid
        """

        super().validate()
        self._validate_basic_parameters()
        self._validate_embedding_list()
        self._validate_pca_configuration()
        self._validate_dims_to_keep()
        self._validate_state_consistency(skip_keys=["pca"])
        self._validate_data_quality(skip_keys=["pca"])

        return True

    def _validate_basic_parameters(self) -> None:
        """Validate basic parameter types.

        Raises:
            ValueError: If any basic parameter has an invalid type.
        """
        if not isinstance(self.dims_to_keep, int):
            raise ValueError(
                f"dims_to_keep must be an integer, got {type(self.dims_to_keep).__name__}"
            )

        if not isinstance(self.embedding_list, list):
            raise ValueError(
                f"embedding_list must be a list, got {type(self.embedding_list).__name__}"
            )

        if not hasattr(self.pca, "fit") or not hasattr(self.pca, "transform"):
            raise ValueError("pca must be a scikit-learn PCA object or compatible transformer")

    def _validate_dims_to_keep(self) -> None:
        """
        Validate dims_to_keep parameter.
        Raises:
            ValueError: If dims_to_keep is invalid.
        """
        if self.dims_to_keep <= 0:
            raise ValueError("dims_to_keep must be positive")

        # If we have embeddings, validate dims_to_keep against available dimensions
        if self.embedding_list:
            # Get the dimension of the first embedding (they should all be the same)
            first_embedding = self.embedding_list[0]
            if isinstance(first_embedding, np.ndarray):
                embedding_dim = (
                    first_embedding.shape[0] if first_embedding.ndim == 1 else first_embedding.size
                )

                if self.dims_to_keep > embedding_dim:
                    raise ValueError(
                        f"dims_to_keep ({self.dims_to_keep}) cannot exceed "
                        f"embedding dimension ({embedding_dim})"
                    )

    def _validate_embedding_list(self) -> None:
        """
        Validate embedding_list parameter.
        Raises:
            ValueError: If embedding_list is invalid.
        """
        # Empty list is valid (initial state)
        if not self.embedding_list:
            return

        # Validate each embedding in the list
        for i, embedding in enumerate(self.embedding_list):
            if not isinstance(embedding, np.ndarray):
                raise ValueError(
                    f"Embedding at index {i} must be a numpy ndarray, "
                    f"got {type(embedding).__name__}"
                )

            if not np.issubdtype(embedding.dtype, np.floating):
                raise ValueError(
                    f"Embedding at index {i} must have floating point dtype, got {embedding.dtype}"
                )

            if embedding.ndim != 1:
                raise ValueError(
                    f"Embedding at index {i} must be 1D (flattened), got {embedding.ndim}D array"
                )

        # Validate consistent dimensions across all embeddings
        if len(set(emb.shape[0] for emb in self.embedding_list)) > 1:
            shapes = [emb.shape[0] for emb in self.embedding_list]
            raise ValueError(
                f"All embeddings must have the same dimension. Found dimensions: {set(shapes)}"
            )

    def _validate_pca_configuration(self) -> None:
        """
        Validate PCA configuration and state.
        Raises:
            ValueError: If PCA configuration is invalid.
        """
        # Check if PCA has been fitted (if we have embeddings)
        if self.embedding_list and not hasattr(self.pca, "components_"):
            raise ValueError(
                "PCA has not been fitted. Call update() method first or ensure PCA is fitted."
            )

        # If PCA is fitted, validate configuration consistency
        if hasattr(self.pca, "components_"):
            n_components_fitted = self.pca.components_.shape[0]

            # Check if dims_to_keep is reasonable given PCA components
            if self.dims_to_keep > n_components_fitted:
                raise ValueError(
                    f"dims_to_keep ({self.dims_to_keep}) cannot exceed number of PCA components "
                    f"({n_components_fitted})"
                )

            # Validate PCA was fitted with correct input dimension
            if self.embedding_list:
                expected_features = self.embedding_list[0].shape[0]
                actual_features = self.pca.components_.shape[1]

                if expected_features != actual_features:
                    raise ValueError(
                        f"PCA was fitted with {actual_features} features but embeddings have "
                        f"{expected_features} features. Refit PCA or check embedding consistency."
                    )

    def _validate_pca_readiness(self) -> None:
        """
        Validate that PCA is ready for transformation operations.
        This method can be called before using reduce_embeddings().

        Raises:
            ValueError: If PCA is not ready for transformation.
        """
        if not hasattr(self.pca, "components_"):
            raise ValueError(
                "PCA is not fitted. Cannot perform embedding reduction. "
                "Ensure update() has been called with training embeddings."
            )

        if self.dims_to_keep > self.pca.components_.shape[0]:
            raise ValueError(
                f"Cannot reduce to {self.dims_to_keep} dimensions. "
                f"PCA only has {self.pca.components_.shape[0]} components."
            )


def reduce_embeddings(
    embeddings: list[Embedding],
    postprocessing_parameters: EmbeddingPostprocessingParams,
    logger: Optional[logging.Logger] = None,
) -> list[Embedding]:
    """
    Reduces the embedding dimensions to the selected embeddings as found in the PCA
    of the EmbeddingPostprocessionParameters instance. If the 'dims_to_keep' parameter
    is larger than the original size of the embeddings, all PCA components are
    returned.

    Args:
        embeddings: List of embeddings to reduce.
        postprocessing_parameters: EmbeddingPostprocessionParameters instance containing the PCA
            and number of dimensions to keep.
        logger: A logger object to use for logging messages.

    Returns:
        list[Embedding]: List of reduced embeddings.

    Raises:
        Exception: If PCA transform cannot be performed.
    """

    log_msg = (
        f"Reducing {len(embeddings)} embeddings to {postprocessing_parameters.dims_to_keep} "
        f"dimensions using PCA."
    )
    logger.info(log_msg) if logger else print(log_msg)
    embeddings_reduced = []

    for embedding in embeddings:
        current_embedding_data = embedding.embedding_data.reshape(1, -1)
        try:
            current_embedding_data = postprocessing_parameters.pca.transform(current_embedding_data)
        except AttributeError:
            error_msg = (
                "Could not perform PCA transform. Make sure the postprocessing parameters "
                "have been fitted and could be loaded."
            )
            logger.error(error_msg) if logger else print(error_msg)
            raise Exception(error_msg)

        current_embedding_data = current_embedding_data[:, : postprocessing_parameters.dims_to_keep]

        embedding_reduced = Embedding(
            timestamp=embedding.timestamp,
            embedding_data=current_embedding_data,
            source_file=embedding.source_file,
        )

        embeddings_reduced.append(embedding_reduced)

    return embeddings_reduced
