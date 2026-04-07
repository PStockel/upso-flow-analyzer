"""Configurations for the preprocessing pipeline."""

from typing import Any

from dagster import Config


class LoadEmbeddingsConfig(Config):
    """
    Configuration for the embedding loading.
    """

    use_features: bool = False
    feature_selection: list[str] = [  # noqa: RUF012
        "DopplerVelocity",
        "GasVoidFraction_Dir",
    ]
    add_openmeteo_temperature: bool = False
    include_temp_in_embedding: bool = False
    emat_sensor_latitude: float = 48.04951  # Default latitude (e.g., North Dakota)
    emat_sensor_longitude: float = -103.42707  # Default longitude (e.g., North Dakota)


class LoadModelConfig(Config):
    """Configuration for loading a model from MLflow."""

    registered_model_name: str = "ac-bayesianridge-Ptn0006-LCU_Foster_Separator_801"
    run_id: str = ""
    version: int = 0
    alias: str = "champion"


class ReferencePreprocessingConfig(Config):
    """Configuration for preprocessing reference data."""

    apply_outlier_removal: bool = True
    max_time_diff: float = 25 * 60  # in seconds
    mad_outlier_threshold: float = 3.0  # Deviation threshold in MAD units to classify a outlier.
    apply_moving_average: bool = True
    moving_average_duration: int = 4 * 60 * 60  # in seconds


class AggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    separator_sampling_time: int = 15 * 60  # in seconds
    aligned_timestamps_between_phases: bool = True
    combine_to_liquid: bool = False
    n_hist_bins: int = 5
    add_histogram_features: bool = False
    hist_minmax_metric: str = "perc"


class InferenceAggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    apply_aggregation: bool = False
    aggregation_time: int = 15 * 60  # in seconds


class AcPreprocessingConfig(Config):
    """Configuration for preprocessing fingerprints."""

    apply_preprocessing: bool = False
    number_of_selected_features: int = 20
    add_gramschmidt_orthogonalization: bool = True


class AcModelConfig(Config):
    """Configuration for autocalibration."""

    model_name: str = "ac-bayesianridge"
    model_params: dict[str, Any] = {  # noqa: RUF012
        "bayes_alpha_1": 1e-3,
        "bayes_alpha_2": 1e-2,
    }
    # model_name: str = "ac-gaussianprocess"
    # model_params: dict[str, Any] = {"groundtruth_noise": 0.1,
    #                                 "combined_model": True}


class OutlierDetectionConfig(Config):
    """Configuration for outlier detection in autocalibration."""

    n_neighbors: int = 20
    apply_outlier_detection: bool = False


class AcTemperatureCorrectionConfig(Config):
    """Configuration for temperature correction in autocalibration."""

    apply_temperature_correction: bool = False
    polynom_degree: int = 3


class EmbeddingNormalizationConfig(Config):
    """Configuration for normalization of embeddings and flow data."""

    scale_metric: str = "std"
    relative_noise_floor: float = 0.1


class FlowNormalizationConfig(Config):
    """Configuration for normalization of embeddings and flow data."""

    scale_metric: str = "std"


class EvaluationConfig(Config):
    """Configuration for evaluation of the autocalibration model."""

    train_test_separation_date: str = "2025-09-16 00:00:00"
