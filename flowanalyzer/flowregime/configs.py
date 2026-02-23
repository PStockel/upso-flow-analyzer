"""Configs for the flow regime evaluation pipeline."""

from dagster import Config


class ModelConfig(Config):
    """
    Configuration for the flow stability model.
    """

    run_id: str = ""
    registered_model_name: str = "fr-flowfeature"
    version: int = 0
    alias: str = ""


class FlowFeatureConfig(Config):
    """
    Configuration for the flow feature evaluation.
    """

    period_of_interest_min: float = 1
    period_of_interest_max: float = 60
    min_cycle_count: float = 3

    window: float = 60 * 60

    feature_keys: list[str] = [  # noqa RUF012
        "liquid_coverage",
        "flow_stability",
        "roll_mean_of_ds",
        "roll_min_of_ds",
        "roll_max_of_ds",
        "roll_std_of_ds",
    ]

    data_tag: str = "default"
    log_feature_plots: bool = True
