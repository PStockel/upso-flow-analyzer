"""Base class for autoencoder models."""

from abc import abstractmethod
from typing import Optional

import mlflow
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.abstractmodelbase import AbstractModelBase
from flowanalyzer.model.baseencoder import BaseDecoderModel, BaseEncoderModel


class BaseAutoEncoder(AbstractModelBase):
    """
    Base class for autoencoder models.
    AutoEncoders use an encoder and a decoder to convert data into a
    format suitable for training models.
    """

    encoder_cls = BaseEncoderModel
    decoder_cls = BaseDecoderModel
    encoder: BaseEncoderModel
    decoder: BaseDecoderModel

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder and decoder models.
        This method is called in the initialization.

        Args:
            **kwargs: Additional parameters for the encoder and decoder model.
        """

        self.encoder = BaseEncoderModel(
            model_id=self.model_id,
            version=self.version,
            **kwargs,
        )

        self.decoder = BaseDecoderModel(
            model_id=self.model_id,
            version=self.version,
            **kwargs,
        )

        self.encoder.eval()
        self.decoder.eval()

    @abstractmethod
    def train(  # noqa
        self,
        bscans: list[BScan],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        mlflow_resource: mlflow,
        tags: dict[str, str],
    ):
        """
        Train the encoder and decoder weights.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            mlflow_resource: MLflow client instance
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

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of AutoEncoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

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

    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Transforms a list of BScans into a list of embeddings using
        the encoder model.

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

    def log_model(
        self,
        mlflow_resource: mlflow,
        input: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
         mlflow_resource: MLflow client instance.
         input: Input tensor to log.
         artifact_path: Optional path to the model file within the MLflow artifact store.

        """
        if artifact_path is None:
            artifact_path = self.name

        if input:
            signature = mlflow_resource.models.infer_signature(
                model_input=input.detach().cpu().numpy().astype("float64"),
                model_output=self.forward(input).detach().cpu().numpy().astype("float64"),
            )
        else:
            signature = None

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=signature)

        # additionally log the submodule
        self.encoder.log_model(
            mlflow_resource, input, f"{artifact_path}/submodule/{self.encoder_cls.__name__}"
        )
        if hasattr(self, "decoder") and self.decoder is not None:
            self.decoder.log_model(
                mlflow_resource,
                self.encoder(input),
                f"{artifact_path}/submodule/{self.decoder_cls.__name__}",
            )

    @classmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id the trained model was trained in (equals its model_id) or the name the model
        was registered with and the version.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            run_id (Optional[str]): ID of the MLflow run.
            registered_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.

        """
        params = cls.get_model_params(
            mlflow_resource=mlflow_resource,
            run_id=run_id,
            model_name=registered_name,
            version=version,
        )

        instance = cls(**params)

        loaded_encoder = cls.encoder_cls.get_model(
            mlflow_resource=mlflow_resource,
            run_id=instance.model_id,
            artifact_path=f"{instance.name}/submodule/{cls.encoder_cls.__name__}",
        )

        loaded_encoder.model_id = instance.model_id
        instance.encoder = loaded_encoder

        # Only load decoder if the class has a decoder_cls attribute and it's not None
        if hasattr(cls, "decoder_cls") and cls.decoder_cls is not None:
            loaded_decoder = cls.decoder_cls.get_model(
                mlflow_resource=mlflow_resource,
                run_id=instance.model_id,
                artifact_path=f"{instance.name}/submodule/{cls.decoder_cls.__name__}",
            )
            loaded_decoder.model_id = instance.model_id
            instance.decoder = loaded_decoder

        return instance
