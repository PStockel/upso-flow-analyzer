"""ConvNext encoder model that was pretrained on ImageNet data."""

import torch
import torchvision as tv

from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel


class PretrainedConvNextEncoder(BaseEncoderModel):
    """
    ConvNext encoder model that was pretrained on ImageNet.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.

            Args:
                kwargs: Keyword arguments for model initialization.
                Expected keys include:
                    - convnext_type: Type of ConvNext model
                        (e.g., "convnext_tiny", "convnext_small", "convnext_base", "convnext_large")
                    - weights: Weights to load (e.g., "DEFAULT" or None)
        """
        convnext_type = kwargs.get(
            "convnext_type", "convnext_small"
        )  # e.g., "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"
        weights = kwargs.get("weights", "DEFAULT")  # e.g., "DEFAULT" or None

        convnext_class = getattr(tv.models, convnext_type)
        convnext = convnext_class(weights=weights)
        # Remove the last layer (classifier), keep avgpool for pooled features
        self.model = torch.nn.Sequential(*(list(convnext.children())[:-1]))
