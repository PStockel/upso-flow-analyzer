"""Module for Vision transformer (ViT) encoder model."""

import torchvision as tv
from torch import nn

from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel


class PretrainedViTEncoder(BaseEncoderModel):
    """
    Encoder model for Vision Transformer (ViT) models.
    Uses pretrained ViT models from torchvision.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """
        vit_type = kwargs.get(
            "vit_type", "vit_b_16"
        )  # e.g., "vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32", "vit_h_14"
        weights = kwargs.get("weights", "DEFAULT")  # e.g., "DEFAULT" or None

        vit_class = getattr(tv.models, vit_type)
        self.model = vit_class(weights=weights)
        self.model.heads = nn.Identity()
