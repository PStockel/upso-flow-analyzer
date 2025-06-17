"""Configurations for the benchmark model assets and operations."""

from dagster import Config
from pydantic import Field


class LoadPredictionConfig(Config):
    """Configuration for the prediction asset."""

    prediction_file: str = "prediction_{model_id}.csv"
    model_id: str = "model_test"
    prediction_col_names: list[str] = Field(
        default_factory=lambda: [
            "Timestamp unix [s]",
            "Liquid flows [a.u.]",
            "Gas flows [a.u.]",
        ]
    )


class LoadGroundTruthConfig(Config):
    """Configuration for the ground_truths asset."""

    ground_truth_file: str = "ground_truth.csv"
    ground_truth_col_names: list[str] = Field(
        default_factory=lambda: [
            "Timestamp unix [s]",
            "Liquid flows [a.u.]",
            "Gas flows [a.u.]",
        ]
    )


class InputDataMetadataConfig(Config):
    """Configuration for the input_data Metadata asset."""

    prediction_config: LoadPredictionConfig
    ground_truth_config: LoadGroundTruthConfig


class FrequencyAnalysisConfig(Config):
    """Configuration for the analyze_frequency operation."""

    delta_t_unit: float = 1.0  # Sampling period of unit time in seconds


class ConvertToUnitGridConfig(Config):
    """
    Configuration for the convert_to_unit_grid operation.
    """

    conversion_type: str = "interpolation"  # Type of conversion ('interpolation' or 'integration')
    allowed_time_diff: float = 60.0  # Allowed time difference between ground-truth and predictions
    # interpolation specific parameters
    kind: str = "linear"
    extrapolate: bool = (
        False  # Whether to extrapolate the values outside the range of the input data
    )
    delta_t_unit: float = 1.0  # Sampling period of unit time
    # integration specific parameters
    skip_first_elements: bool = True


class ConvertToUnitGridIntegrationConfig(Config):
    """
    Configuration for the convert_to_unit_grid_integration operation.
    """

    skip_first_elements: bool = True  # Skipping first elements on unit grid can improve accuracy
