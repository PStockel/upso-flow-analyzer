"""Configurations for the preprocessing pipeline."""

from typing import Any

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

    model_class: str = "BayesianRidgeModel"
    model_id: str = ""
    model_name: str = "BayesianRidgeModel"
    version: int = 0
    model_params: dict[str, Any] = {"bayes_alpha_1": 1e-3, "bayes_alpha_2": 1e-2}  # noqa: RUF012


class FlowEstimationConfig(AutoCalibrationConfig):
    """Configuration for flow estimation."""

    autocalibration_model_id: str = "autocalibration_model"
    autocalibration_model_type: str = "autocalibration"
