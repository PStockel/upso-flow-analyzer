"""Base module for fingerprint model classes."""

from abc import abstractmethod
from typing import Any, Optional

import mlflow
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run, get_run_artifact_storage, str_to_bool


class AbstractFingerprintModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for fingerprint models. A fingerprint model is used for generating
    a fingerprint from BScan data. an abstratc fingerprint models"""

    cleaning: dict | None
    sampling: dict | None
    normalization: NormalizationParameters | None
    postprocessing: PostprocessingParameters | None

    def __init__(
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model attributes.
        The model for inference is initialized in _initialize_model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly intialised model
            **kwargs: Additional keyword arguments for model initialization:
                Supported kwargs:
                    - normalization (NormalizationParameters): Normalization parameters.
                    - cleaning (dict): Cleaning parameters.
                    - sampling (dict): Sampling parameters.
        """

        super().__init__(name=name, run_id=run_id, version=version, **kwargs)
        self.normalization = kwargs.get("normalization", None)
        self.cleaning = kwargs.get("cleaning", None)
        self.sampling = kwargs.get("sampling", None)
        self.postprocessing = kwargs.get("postprocessing", None)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model consitsing of PytorchModules.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    @abstractmethod
    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method for inference through the complete model.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        raise NotImplementedError("Forward method must be implemented in subclasses.")

    @abstractmethod
    def train(
        self,
        bscans: list[BScan],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        tags: dict[str, str],
    ):
        """
        Train the encoder and decoder weights.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run
        """

    @abstractmethod
    def get_channeled_bscan(self, bscan: BScan) -> BScan:
        """
        Creates a single-channeled BScan.
        Args:
            bscan: BScan object to encode.
        Returns:
            BScan: A single channeled BScan.
        """
        pass

    def channel_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Transform a list of BScans into a list of appropriate input
        tensors for the encoder and decoder model.
        BScans are prepared for encoding by restructuring.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[BScan]: List of channeled bscans.
        """
        bscans_channeled = []

        for bscan in bscans:
            bscan_channeled = self.get_channeled_bscan(bscan=bscan)
            bscans_channeled.append(bscan_channeled)
        return bscans_channeled

    @abstractmethod
    def get_bscan_embedding(self, bscan: BScan) -> Embedding:
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        pass

    @abstractmethod
    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Transforms a list of BScans into a list of embeddings using
        the encoder model. Make sure the used model is in eval mode.
        This has to be implemented in subclasses.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """
        embeddings = []

        for bscan in bscans:
            embedding = self.get_bscan_embedding(bscan=bscan)

            embeddings.append(embedding)

        return embeddings

    def log_normalization(self, normalization: NormalizationParameters):
        """Logs the normalization parameters to MLflow artifact storage.

        Args:
            normalization: Normalization parameters to log.
        """
        data_storage = get_run_artifact_storage(self.run_id)
        normalization.save(data_storage, subdir=self.name)

    def log_postprocessing(self, postprocessing: PostprocessingParameters):
        """Logs the postprocessing parameters to MLflow artifact storage.

        Args:
            postprocessing: Postprocessing parameters to log.
        """
        data_storage = get_run_artifact_storage(self.run_id)
        postprocessing.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_postprocessing(cls, run_id: str, model_name: str):
        """Retrieves the logged postprocessing parameters from MLflow.

        Args:
            run_id: Unique identifier of the MLFlow run the model was trained in.
            model_name: Name of the MLflow model.
        """
        data_storage = get_run_artifact_storage(run_id=run_id)
        return PostprocessingParameters.load(data_storage, subdir=model_name)

    @classmethod
    def get_logged_normalization(cls, run_id: str, model_name: str):
        """Retrieves the logged normalization parameters from MLflow.

        Args:
            run_id: Unique identifier of the MLFlow run the model was trained in.
            model_name: Name of the MLflow model.
        """
        # data_storage points at artifact_path/<run_id>/artifacts
        data_storage = get_run_artifact_storage(run_id)
        return NormalizationParameters.load(data_storage, subdir=model_name)

    def log_model_specifics(self):
        """Logs model-specific parameters to MLflow at the end of the training run."""
        if hasattr(self, "normalization") and self.normalization is not None:
            self.log_normalization(self.normalization)
        if hasattr(self, "postprocessing") and self.postprocessing is not None:
            self.log_postprocessing(self.postprocessing)

    @classmethod
    def get_model_params(
        cls,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        alias: Optional[str] = "",
    ) -> dict[str, Any]:
        """Retrieves the parameters logged during the MLflow run.

        Args:
            model_name (str): Name of the model.
            run_id (str): Unique identifier of the MFlow run the model was trained in.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the registered model version.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        params = {}
        sampling = {}
        cleaning = {}

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)

        for key, value in run.data.params.items():
            if key.startswith("sampling_"):
                sampling[key.replace("sampling_", "")] = (
                    str_to_bool(value) if key == "sampling_save" else int(value)
                )
            elif key.startswith("cleaning_"):
                cleaning[key.replace("cleaning_", "")] = (
                    str_to_bool(value) if key == "cleaning_interpolate" else value
                )
            else:
                params[key] = value

        params["run_id"] = run.info.run_id
        params["sampling"] = sampling
        params["cleaning"] = cleaning
        params["name"] = run.data.params["name"]

        try:
            params["normalization"] = cls.get_logged_normalization(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No normalization parameters were logged for this model")

        try:
            params["postprocessing"] = cls.get_logged_postprocessing(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No postprocessing parameters were logged for this model")

        return params
