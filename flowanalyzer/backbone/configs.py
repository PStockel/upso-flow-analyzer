"""Configuration classes for the backbone training pipeline."""

from typing import Any

from dagster import Config


class TrainModelConfig(Config):
    """Configuration for training the backbone model."""

    epochs: int = 50
    learning_rate: float = 0.001
    batch_size: int = 32
    model_name: str = "EmatResNetAutoEncoder"  # Name for the trained model
    model_class: str = "EmatResNetAutoEncoder"  # Model class to use
    model_params: dict[str, Any] = {  # noqa RUF012
        "input_size": (128, 103),  # shape of input bscans
        "input_channels": 16 * 2,  # num_of_measurements x 2 (real + complex)
        "output_channels": 16 * 2,  # num_of_measurements x 2 (real + complex),
        "base_channels": 64,  # number of base channels after first conv
        "num_stages": 3,  # number of stages
        "blocks_per_stage": 1,  # number of residual blocks per stage
        "embedding_size": 256,  # encoding dimensions
        "beta": 0.0002,  # beta factor of Kullback-Leibler divergence
    }
    train_sampling: float = 1.0
    val_sampling: float = 1.0


class EvaluateModelConfig(Config):
    """Configuration for evaluating the backbone model."""

    test_sampling: float = 1.0
