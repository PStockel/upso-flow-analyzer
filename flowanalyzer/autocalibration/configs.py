"""Configurations for the preprocessing pipeline."""

from typing import Any

from dagster import Config


class LoadModelConfig(Config):
    """Configuration for loading a model from MLflow."""

    registered_model_name: str = "ac-bayesianridge-Ptn0006-LCU_Foster_Separator_801"
    run_id: str = ""
    version: int = 0
    alias: str = "champion"


class ReferencePreprocessingConfig(Config):
    """Configuration for preprocessing reference data."""

    apply_preprocessing: bool = True
    max_time_diff: float = 25 * 60  # in seconds
    median_filter_window_size: int = 90


class AggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    separator_sampling_time: int = 15 * 60  # in seconds
    aligned_timestamps_between_phases: bool = False
    combine_to_liquid: bool = False


class AcPreprocessingConfig(Config):
    """Configuration for preprocessing fingerprints."""

    apply_preprocessing: bool = False
    number_of_selected_features: int = 100


class AcModelConfig(Config):
    """Configuration for autocalibration."""

    model_name: str = "ac-bayesianridge"
    model_params: dict[str, Any] = {"bayes_alpha_1": 1e-3, "bayes_alpha_2": 1e-2}  # noqa: RUF012
    # model_name: str = "ac-gaussianprocess"
    # model_params: dict[str, Any] = {"groundtruth_noise": 0.1}


class AggregationTestConfig(Config):
    """Configuration for aggregating fingerprints."""

    separator_sampling_time: int = 15 * 60  # in seconds
    aligned_timestamps_between_phases: bool = False


class OutlierDetectionConfig(Config):
    """Configuration for outlier detection in autocalibration."""

    n_neighbors: int = 20
    apply_outlier_detection: bool = False


class EmbeddingNormalizationConfig(Config):
    """Configuration for normalization of embeddings and flow data."""

    scale_metric: str = "std"
    relative_noise_floor: float = 0.1


class EvaluationConfig(Config):
    """Configuration for evaluation of the autocalibration model."""

    train_test_separation_date: str = "2025-09-16 00:00:00"
