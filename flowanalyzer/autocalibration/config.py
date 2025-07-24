"""Configurations for the preprocessing pipeline."""

from dagster import Config

# Assuming Dirnames is a simple Enum or class with string attributes,
# and doesn't require complex path operations here.


class FilesConfig(Config):
    """Configuration for finding input files."""

    use_full_embeddings: bool = True

    start_time: str = "2025-06-11 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-06-11 18:30:00"  # Format: "%Y-%m-%d %H:%M:%S"
    config_type: str = "single_state"
    file_pattern: str = "*.hdf5"

    reference_file_pattern: str = "gaslift"


class AggregationConfig(Config):
    """Configuration for aggregating EMAT sensor data."""

    separator_sampling_time: float = 15 * 60  # in seconds
    interpolate_reference_data: bool = True
    combine_to_liquid: bool = True


class PreprocessingConfig(Config):
    """Configuration for preprocessing EMAT sensor data."""

    apply_preprocessing: bool = True
    number_of_selected_features: int = 100


class AutoCalibrationConfig(Config):
    """Configuration for autocalibration."""

    bayes_alpha_1: float = 1e-3
    bayes_alpha_2: float = 1e-2
