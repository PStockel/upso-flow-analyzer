"""Base class for autoencoder models. Currently"""

from abc import abstractmethod
from typing import Optional

import mlflow
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.fingerprint.abstractfingerprintmodel import AbstractFingerprintModel
from flowanalyzer.model.pytorchmodule.baseencoder import BaseDecoderModel, BaseEncoderModel


class BaseAutoEncoder(AbstractFingerprintModel):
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

    def log_model(
        self,
        mlflow_resource: mlflow,
        input_tensor: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
         mlflow_resource (mlflow): MLflow client instance.
         input_tensor (Optional[torch.tensor]): Optional Input tensor to log to provide
            model signature in mlflow.
         artifact_path (Optional[str]): Optional path to the model file within
            the MLflow artifact store.

        """
        if artifact_path is None:
            artifact_path = self.name

        signature = None
        if input_tensor is not None:
            signature = mlflow_resource.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=self.forward(input_tensor).detach().cpu().numpy().astype("float64"),
            )

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=signature)

        # additionally, log the submodule
        self.encoder.log_model(
            mlflow_resource, input_tensor, f"{artifact_path}/submodule/{self.encoder_cls.__name__}"
        )
        if hasattr(self, "decoder") and self.decoder is not None:
            self.decoder.log_model(
                mlflow_resource,
                self.encoder(input_tensor),
                f"{artifact_path}/submodule/{self.decoder_cls.__name__}",
            )

    @classmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        artifact_path: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id the trained model was trained in (equals its model_id) or the name the model
        was registered with and the version.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            run_id (Optional[str]): ID of the MLflow run.
            artifact_path (str): Path to the model artifact in the run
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
