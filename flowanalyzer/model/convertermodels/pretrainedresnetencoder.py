"""ResNet encoder model that was pretrained on ImageNet data."""

import torch
import torchvision as tv

from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel


class PretrainedResNetEncoder(BaseEncoderModel):
    """
    Resnet encoder model that was pretrained on ImageNet.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """
        resnet_type = kwargs.get(
            "resnet_type", "resnet18"
        )  # e.g., "resnet18", "resnet34", "resnet50"
        weights = kwargs.get("weights", "DEFAULT")  # e.g., "DEFAULT" or None

        resnet_class = getattr(tv.models, resnet_type)
        resnet = resnet_class(weights=weights)
        self.model = torch.nn.Sequential(*(list(resnet.children())[:-1]))
