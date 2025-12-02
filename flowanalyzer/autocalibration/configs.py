"""Configurations for the preprocessing pipeline."""

from dagster import Config


class AggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    separator_sampling_time: float = 15 * 60  # in seconds
    aligned_timestamps_between_phases: bool = False
    combine_to_liquid: bool = False


class PreprocessingConfig(Config):
    """Configuration for preprocessing fingerprints."""

    apply_preprocessing: bool = False
    reset_parameters: bool = True
    number_of_selected_features: int = 100


class NormalizationConfig(Config):
    """Configuration for normalizing fingerprints and reference data."""

    reset_parameters: bool = True


class AutoCalibrationConfig(Config):
    """Configuration for autocalibration."""

    model_id: str = "autocalibration_model"
    model_type: str = "autocalibration"
    bayes_alpha_1: float = 1e-3
    bayes_alpha_2: float = 1e-2


class FlowEstimationConfig(Config):
    """Configuration for flow estimation."""

    autocalibration_model_id: str = "autocalibration_model"
    autocalibration_model_type: str = "autocalibration"
