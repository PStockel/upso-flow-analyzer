"""Configurations for the preprocessing pipeline."""

from dagster import Config

# Assuming Dirnames is a simple Enum or class with string attributes,
# and doesn't require complex path operations here.


class FilesConfig(Config):
    """Configuration for finding input files."""

    use_full_embeddings: bool = True
    filter_string: str = "state_config"
    start_time: str = "2025-06-11 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-06-11 18:30:00"  # Format: "%Y-%m-%d %H:%M:%S"
    config_type: str = "single_state"
    file_extension: str = ".hdf5"


class ReferenceFilesConfig(Config):
    """Configuration for loading reference files."""

    reference_file_pattern: str = "gaslift"
    file_extension: str = ".csv"


class AggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    separator_sampling_time: float = 15 * 60  # in seconds
    interpolate_reference_data: bool = True
    combine_to_liquid: bool = True


class PreprocessingConfig(Config):
    """Configuration for preprocessing fingerprints."""

    apply_preprocessing: bool = True
    reset_parameters: bool = False
    number_of_selected_features: int = 100


class NormalizationConfig(Config):
    """Configuration for normalizing fingerprints and reference data."""

    reset_parameters: bool = False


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
