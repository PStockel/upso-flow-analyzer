"""Model utility functions."""

from logging import Logger
from typing import Optional

import numpy as np
import psutil
import torch
from mlflow.pyfunc import PythonModel

from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel
from flowanalyzer.model.autocalibration.guassianprocessmodel import GaussianProcessModel
from flowanalyzer.model.autocalibration.randomforestmodel import RandomForestModel
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder

ENCODER_CLASSES = {
    "resnetautoencoder": ResNetAutoEncoder,
    "bayesianridgemodel": BayesianRidgeModel,
    "gaussianprocessmodel": GaussianProcessModel,
    "randomforestmodel": RandomForestModel,
    "ematresnetautoencoder": EmatResNetAutoEncoder,
    # Add more types as needed
}


def get_model_from_class(  # noqa: PLR0913
    model_class: str,
    model_name: Optional[str] = None,
    run_id: Optional[str] = "",
    version: Optional[int] = 0,
    alias: Optional[str] = "",
    logger: Logger | None = None,
    **kwargs,
) -> PythonModel:
    """
    Factory function to get an encoder based on the model type.

    Args:
        model_class: Type of the model (e.g., 'customautoencoder', 'resnetautoencoder').
        model_name: Name of the model (ventually the name the model was registered with).
        run_id: Unique identifier of the MLFlow run the model was trained in.
        version: Version of the model. Defaults to 0 for a newly initialized model.
        alias: Alias for the model.
        **kwargs: Additional parameters specific to the model type.

    Returns:
        Encoder instance corresponding to the model type.
    """
    # TODO: find model class based on name
    cls = ENCODER_CLASSES.get(model_class.lower())
    if cls is None:
        raise ValueError(f"Unknown model class: {model_class}")

    if alias or version > 0:  # TODO: make hierarchy explicit
        return cls.get_model(
            registered_model_name=model_name,
            version=version,
            alias=alias,
        )
    elif run_id:
        return cls.get_model(
            run_id=run_id,
        )
    else:
        if logger:
            logger.info(f"Initializing new model of class {model_class} with name {model_name}.")
        return cls(
            name=model_name,
            **kwargs,
        )


def get_max_batch_size(
    input_size: tuple[int, int], input_channels: int, device_type: str = "cuda"
) -> int:
    """
    Get the maximum batch size for training based on input size, input channel number and
    compute capabilities.

    Args:
        input_size (tuple[int, int]): The size of the input B-scan (height, width).
        input_channels (int): The number of channels in the input data.
    Returns:
        int: The maximum batch size that can be used for training.
    """

    bscan_memory = int(np.prod(input_size)) * input_channels * 4  # 4 bytes for float32
    if device_type == "cpu":
        memory_info = psutil.virtual_memory()
        total_memory = memory_info.total
    elif device_type == "cuda":
        total_memory = torch.cuda.mem_get_info()[1]
    else:
        raise ValueError(f"Unsupported device: {device_type}. Use 'cpu' or 'cuda'.")
    usable_memory = total_memory * 0.25  # Use only 25% of total GPU memory
    max_batch_size = int(usable_memory / bscan_memory)
    return max_batch_size
