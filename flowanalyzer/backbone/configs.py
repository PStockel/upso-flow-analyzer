"""Configuration classes for the backbone training pipeline."""

from typing import Any

from dagster import Config


class ModelParamsConfig(Config):
    """Configuration for all parameters of the backbone model."""

    input_size: list[int] = [128, 103]  # Shape of input bscans # noqa RUF012
    input_channels: int = 16 * 2  # num_of_measurements x 2 (real + complex)
    output_channels: int = 16 * 2  # num_of_measurements x 2 (real + complex),
    base_channels: int = 64  # Number of base channels after first conv
    num_stages: int = 3  # Number of stages
    blocks_per_stage: int = 1  # Number of residual blocks per stage
    embedding_size: int = 256  # Encoding dimensions


class TrainingParamsConfig(Config):
    """Configuration for all parameters of the backbone model."""

    epochs: int = 25  # Number of epochs
    learning_rate: float = 0.001  # Learning rate
    batch_size: int = 32  # Size of each batch
    beta: float = 0.0002  # beta factor of Kullback-Leibler divergence
    reconstruction_loss_scaling: float = 1.0  # Scaling of reconstruction loss
    orthogonality_loss_scaling: float = 0.1  # Scaling of orthogonality loss
    momentum: float = 0.9  # Momentum parameter of optimizer
    weight_decay: float = 0.0001  # Weight decay parameter of optimizer
    scheduler_type: str = "identity"  # Type of scheduler. If 'identity', no scheduler is used
    scheduler_step_size: int = 10  # Step size of plateau
    scheduler_gamma: float = 0.1  # Multiplicative factor of learning rate
    scheduler_last_epoch: int = -1  # Last epoch of learning rate decay
    patience: int = 0  #  Maximum epochs without improvement. If zero, early breaks are disabled


class TrainModelConfig(Config):
    """Configuration for training the backbone model."""

    model_name: str = "bb-ematresnet"  # Name for the trained model
    model_params: ModelParamsConfig = ModelParamsConfig()
    training_params: TrainingParamsConfig = TrainingParamsConfig()

    train_sampling: float = 1.0
    val_sampling: float = 1.0


class EvaluateModelConfig(Config):
    """Configuration for evaluating the backbone model."""

    test_sampling: float = 1.0


class BackboneTrainingConfig(Config):
    """Configuration for backbone training op-based job.
    Note theis config is currently not used, but can be used in the future to pass all
    training parameters as a single config object.
    """

    dataset_name: str  # Name of the dataset to use for training
    epochs: int = 50
    learning_rate: float = 0.001
    batch_size: int = 32
    model_name: str = "bb-ematresnet"  # Name for the trained model
    model_params: dict[str, Any] = {  # noqa RUF012
        "input_size": (128, 103),  # Shape of input bscans
        "input_channels": 16 * 2,  # num_of_measurements x 2 (real + complex)
        "output_channels": 16 * 2,  # num_of_measurements x 2 (real + complex),
        "base_channels": 64,  # Number of base channels after first conv
        "num_stages": 3,  # Number of stages
        "blocks_per_stage": 1,  # Number of residual blocks per stage
        "embedding_size": 256,  # Encoding dimensions
        "beta": 0.0002,  # beta factor of Kullback-Leibler divergence
        "reconstruction_loss_scaling": 1.0,  # Scaling of reconstruction loss
        "orthogonality_loss_scaling": 0.1,  # Scaling of orthogonality loss
        "momentum": 0.9,  # Momentum parameter of optimizer
        "weight_decay": 0.0001,  # Weight decay parameter of optimizer
    }
    train_sampling: float = 1.0
    val_sampling: float = 1.0
    test_sampling: float = 1.0
