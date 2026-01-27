"""Base class for autoencoder models. Currently"""

import logging
from abc import abstractmethod
from logging import Logger

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.decoder import BaseDecoderModel
from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel
from flowanalyzer.model.fingerprint.abstractfingerprintmodel import AbstractFingerprintModel


class BaseAutoEncoder(AbstractFingerprintModel):
    """
    Base class for autoencoder models.
    AutoEncoders use an encoder and a decoder to convert data into a
    format suitable for training models.
    """

    encoder_cls = BaseEncoderModel  # TODO: why are these class attributes?
    decoder_cls = BaseDecoderModel
    encoder: BaseEncoderModel
    decoder: BaseDecoderModel

    def __init__(
        self,
        name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        **kwargs,
    ):
        """
        Initializes the base model attributes.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly initialized model
            **kwargs: Additional parameters for the encoder and decoder model.
        """
        super().__init__(name=name, run_id=run_id, version=version, **kwargs)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder and decoder models.
        This method is called in the initialization.

        Args:
            **kwargs: Additional parameters for the encoder and decoder model.
        """

        self.encoder = BaseEncoderModel(
            run_id=self.run_id,
            version=self.version,
            **kwargs,
        )

        self.decoder = BaseDecoderModel(
            run_id=self.run_id,
            version=self.version,
            **kwargs,
        )

        self.encoder.eval()
        self.decoder.eval()

    @abstractmethod
    def train(
        self,
        bscans: list[BScan],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        logger: logging.Logger,
    ):
        """
        Train the encoder and decoder weights.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            logger: Logger object for logging messages
        """

        raise NotImplementedError("Train method must be implemented in subclasses.")

    def forward(
        self,
        input_tensor: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:  # TODO: specify in base class?
        """
        Forward method of AutoEncoder that accepts additional input as a dict.

        Args:
            input_tensor: Input tensor
            **kwargs: Additional input dictionary, e.g. temperature data

        Returns:
            Model output tensor
        """

        encoded_tensor = self.encoder(input_tensor)
        decoded_tensor = self.decoder(encoded_tensor)
        return decoded_tensor

    def log_metric_to_mlflow(
        self, metric_dict: dict, evaluation_type: str, logger: Logger | None = None, **kwargs
    ):
        """
        Logs the given metrics from metric_dict to mlflow run.

        Args:
            metric_dict: Dictionary that contains the metric components
            evaluation_type: Type of evaluation, e.g., 'Training'
                'Validation', or 'Testing'
            logger: Logger for logging messages.
            **kwargs: Additional arguments, e.g. step of current metric
        """

        for metric_key, metric_value in metric_dict.items():
            if "loss" in metric_key.lower():
                mlflow.log_metric(
                    f"{evaluation_type} - {metric_key} - log. Scale", np.log(metric_value), **kwargs
                )
            else:
                try:
                    mlflow.log_metric(f"{evaluation_type}: {metric_key}", metric_value, **kwargs)
                except Exception:
                    if logger is not None:
                        logger.warning(
                            f"No valid keys found in {metric_dict.keys()=}; no metrics are logged."
                        )

    @abstractmethod
    def _calculate_loss_dict(
        self,
        data_loader: DataLoader,
    ) -> dict[str, float]:
        """
        Calculate the loss_dict over a given data loader.

        Args:
            data_loader: DataLoader for the dataset.

        Returns:
            dict[str, float]: A dictionary containing the losses
                over the dataset.
        """
        raise NotImplementedError(
            "'_calculate_loss_dict' method must be implemented in subclasses."
        )

    @abstractmethod
    def get_input_bscan_tensor(
        self,
        bscan: BScan,
    ) -> torch.Tensor:
        """
        Transforms a BScan into a tensor suitable for being input to the model.

        Args:
            bscan: BScan object to transform.
        Returns:
            torch.Tensor: Input tensor suitable for the model.
        """
        raise NotImplementedError(
            "get_input_bscan_tensor method must be implemented in subclasses."
        )

    @abstractmethod
    def get_bscan_embedding(self, bscan: BScan) -> Embedding:  # TODO: is this model specific?
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        raise NotImplementedError("'get_bscan_embedding' method must be implemented in subclasses.")

    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Transforms a list of BScans into a list of embeddings using
        the encoder model. The modes has to be in eval mode

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """
        self.encoder.eval()
        embeddings = []

        for bscan in bscans:
            embedding = self.get_bscan_embedding(bscan=bscan)

            embeddings.append(embedding)

        return embeddings

    @classmethod
    def get_model(
        cls,
        run_id: str | None = None,
        artifact_path: str | None = None,
        registered_model_name: str | None = None,
        version: int = 0,
        alias: str = "",
    ):
        """
        Retrieves a logged or registered model from MLflow. Requires either the run_id the trained
        model was trained in, the name the model was registered with and an alias or the desired
        version.

        Args:
            run_id (Optional[str]): Unique identifier of the MLFlow run the model was trained in.
            artifact_path (str): Path to the model artifact in the run
            registered_model_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the registered model version.

        """
        params = cls.get_model_params(
            run_id=run_id,
            model_name=registered_model_name,
            version=version,
            alias=alias,
        )

        instance = cls(**params)

        loaded_encoder = cls.encoder_cls.get_model(  # TODO: why class attribute?
            run_id=instance.run_id,
            artifact_path=f"{instance.name}/submodule/{cls.encoder_cls.__name__}",
        )

        loaded_encoder.run_id = instance.run_id
        instance.encoder = loaded_encoder

        # Only load decoder if the class has a decoder_cls attribute and it's not None
        if hasattr(cls, "decoder_cls") and cls.decoder_cls is not None:
            # TODO: separate this from class
            loaded_decoder = cls.decoder_cls.get_model(
                run_id=instance.run_id,
                artifact_path=f"{instance.name}/submodule/{cls.decoder_cls.__name__}",
            )
            loaded_decoder.run_id = instance.run_id
            instance.decoder = loaded_decoder

        return instance

    def log_model(  # TODO: move to separate function?
        self,
        input_tensor: torch.Tensor | None = None,
        artifact_path: str | None = None,
        **kwargs,
    ):
        """Logs the model to MLflow.

        Args:
            input_tensor (Optional[torch.Tensor]): Optional input tensor to log to provide
                model signature in mlflow.
            artifact_path (Optional[str]): Optional path to the model file within
                the MLflow artifact store.
            **kwargs: Additional input parameters for the model.
        """
        if artifact_path is None:
            artifact_path = self.name

        signature = None
        if input_tensor is not None:
            input_tensor = input_tensor.to(self.encoder.device)
            output_tensor = self.forward(
                input_tensor=input_tensor,
                **kwargs,
            )
            signature = mlflow.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=output_tensor.detach().cpu().numpy().astype("float64"),
            )

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=signature)

        # additionally, log the submodule
        self.encoder.log_model(
            input_tensor=input_tensor,
            artifact_path=f"{artifact_path}/submodule/{self.encoder_cls.__name__}",
        )
        if hasattr(self, "decoder") and self.decoder is not None:
            self.decoder.log_model(
                input_tensor=None if input_tensor is None else self.encoder(input_tensor),
                artifact_path=f"{artifact_path}/submodule/{self.decoder_cls.__name__}",
            )

    @staticmethod
    @abstractmethod
    def collate_bscans(
        batch: list[BScan],
    ) -> dict:
        """
        Collate a list of channeled BScan data objects into a batched tensor with two Nx2 channels.
        Default: compose_bscans_to_single_channel_tensor.

        Args:
            batch: List of BScan objects to collate.

        Returns:
            Dictionary with batched tensor holding the BScan data and np.ndarray holding the
            corresponding timestamps.
        """
