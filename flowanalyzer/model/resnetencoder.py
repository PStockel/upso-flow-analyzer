"""Encoder for ResNet models."""

import os
from pickle import UnpicklingError

import numpy as np
import torch
import torchvision as tv

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.baseencoder import BaseEncoder
from flowanalyzer.utils.filenames import Filenames


class ResNetEncoder(BaseEncoder):
    """Encoder for ResNet Encoder models."""

    def __init__(self, id: str, model_type: str = "ResNet"):
        """
        Initializes the ResNetEncoder with a ResNet model.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model, should be "ResNet".

        """
        if model_type.lower() != "resnet":
            raise ValueError(
                f"Model type {model_type} is not supported for ResNetEncoder. Only for 'ResNet'."
            )

        super().__init__(id=id, model_type=model_type)

        self.transform = tv.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def _initialize_encoder(self):
        """
        Initialize the encoder by loading the weights from a file, if weights file is present.
        This method is called in the initialization.
        """
        if os.path.exists(os.path.join(self.dir, Filenames.encoder_weights)):
            resnet = tv.models.resnet18(weights=None)
            self.encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]))
            try:
                self.encoder.load_state_dict(
                    torch.load(os.path.join(self.dir, Filenames.encoder_weights), weights_only=True)
                )
            except UnpicklingError:
                # for cpu only machines
                self.encoder.load_state_dict(
                    torch.load(
                        os.path.join(self.dir, Filenames.encoder_weights),
                        weights_only=True,
                        map_location=torch.device("cpu"),
                    )
                )
        else:
            resnet = tv.models.resnet18(weights="DEFAULT")
            self.encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]))
            self._save()

        self.encoder.eval()
        self.encoder.to(self.device)

    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Embeds a list of BScans into a list of embeddings using the ResNet model.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """

        embeddings = []

        for bscan in bscans:
            bscan_transformed = torch.tensor(bscan.scan_data, dtype=torch.float, device=self.device)

            bscan_transformed = self.transform(bscan_transformed)

            embedding_data = self.encoder(bscan_transformed)
            embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

            embedding = Embedding(
                timestamp=bscan.timestamp, embedding_data=embedding_data, scr_file=bscan.scr_file
            )

            embeddings.append(embedding)

        return embeddings


def channel_bscans(bscans: list[BScan]) -> list[BScan]:
    """
    Transform a list of BScans into a list of appropriate input tensors for the ResNet model.

    Args:
        bscans (list[BScan]): List of BScan objects to encode.

    Returns:
        List[Bscan]: List of channeled bscans.
    """

    bscans_channeled = []

    for bscan in bscans:
        bscan_shape = bscan.scan_data.shape

        current_scan_data = np.empty((bscan_shape[0], 3, bscan_shape[1], bscan_shape[2]))

        current_scan_data[:, 0, :, :] = np.abs(bscan.scan_data)
        current_scan_data[:, 1, :, :] = np.real(bscan.scan_data)
        current_scan_data[:, 2, :, :] = np.imag(bscan.scan_data)

        bscan_channeled = BScan(
            timestamp=bscan.timestamp,
            scan_data=current_scan_data,
            ascan_sampling_time=bscan.ascan_sampling_time,
            scr_file=bscan.scr_file,
            measurement_names=bscan.measurement_names,
        )

        bscans_channeled.append(bscan_channeled)

    return bscans_channeled
