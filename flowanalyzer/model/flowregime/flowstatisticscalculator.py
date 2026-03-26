"""Feature model that predicts the flow statistics."""

import logging

import polars as pl

from flowanalyzer.data.flow.feature import (
    Feature,
)
from flowanalyzer.model.flowregime.abstractfeaturecalculator import AbstractFeatureCalculator


class FlowStatisticsCalculator(AbstractFeatureCalculator):
    """Model to predict the flow stability"""

    statistics: str

    def __init__(self, statistics: str, **kwargs: dict):
        """
        Initialization method for FlowStatisticsCalculator.

        Args:
            statistics: String that determines the statistics to be applied.
                Can either be 'roll_mean_of_ds', 'roll_min_of_ds', 'roll_max_of_ds',
                or 'roll_std_of_ds'.
        """

        if statistics not in [
            "roll_mean_of_ds",
            "roll_min_of_ds",
            "roll_max_of_ds",
            "roll_std_of_ds",
        ]:
            raise ValueError(
                "Statistics must either be 'roll_mean_of_ds', 'roll_min_of_ds',"
                "'roll_max_of_ds', or 'roll_std_of_ds'"
            )

        self.statistics = statistics

    def fit(self, logger: logging.Logger | None = None, **kwargs: dict):
        """
        Fit method not required for FlowStatisticsCalculator; implemented to be compliant
        with AbstractFeatureCalculator class.
        """

        pass

    def predict(self, data: dict) -> list[Feature]:
        """
        Predict the flow statistic metric that is defined as 'self.statistics'.
        Possible metrics can either be 'roll_mean_of_ds', 'roll_min_of_ds',
        'roll_max_of_ds', or 'roll_std_of_ds'.

        Args:
            data: Dictionary containing the following items:
                - ds_times: Array of timestamps of shape (n,)
                - ds_amplitudes: Array of direct signals of shape (n,8)
                - window: Rolling window length for statistical analysis
                - logger: A logger object to use for logging messages.

        Returns:
            List of predicted flow statistic features
        """

        ds_times = data["ds_times"]
        ds_amplitudes = data["ds_amplitudes"]
        window = data["window"]

        # Create DataFrame with timestamp column
        df = pl.DataFrame(ds_amplitudes)
        df = df.with_columns(pl.Series("timestamp", ds_times))

        # Convert timestamp to datetime for rolling operations
        df = df.with_columns(
            pl.from_epoch(pl.col("timestamp"), time_unit="s").alias("dt_timestamp")
        )

        # Sort by datetime for rolling window operations
        df = df.sort("dt_timestamp")

        # Convert window to string format
        window_str = f"{int(window)}s"

        # Get all amplitude column names (all except timestamp and dt_timestamp)
        amplitude_cols = [col for col in df.columns if col not in ["timestamp", "dt_timestamp"]]

        # Compute rolling window statistics for all amplitude columns
        if self.statistics == "roll_mean_of_ds":
            rolling_statistics = df.select(
                [
                    pl.col(col).rolling_mean_by("dt_timestamp", window_size=window_str)
                    for col in amplitude_cols
                ]
                + ["timestamp"]
            )
        elif self.statistics == "roll_min_of_ds":
            rolling_statistics = df.select(
                [
                    pl.col(col).rolling_min_by("dt_timestamp", window_size=window_str)
                    for col in amplitude_cols
                ]
                + ["timestamp"]
            )
        elif self.statistics == "roll_max_of_ds":
            rolling_statistics = df.select(
                [
                    pl.col(col).rolling_max_by("dt_timestamp", window_size=window_str)
                    for col in amplitude_cols
                ]
                + ["timestamp"]
            )
        elif self.statistics == "roll_std_of_ds":
            rolling_statistics = df.select(
                [
                    pl.col(col).rolling_std_by("dt_timestamp", window_size=window_str)
                    for col in amplitude_cols
                ]
                + ["timestamp"]
            )
        else:
            raise ValueError(f"Invalid statistics. Got {self.statistics=}.")

        # Convert to numpy arrays for feature dict
        stats_array = rolling_statistics.select(amplitude_cols).to_numpy()
        timestamps = rolling_statistics["timestamp"].to_numpy()

        feature_list = [
            Feature(
                timestamp=timestamps[feature_idx],
                feature_dict={
                    self.statistics: stats_array[feature_idx],
                },
            )
            for feature_idx in range(stats_array.shape[0])
        ]

        return feature_list

    def get_class_name(self):
        """Returns the class name of the instance."""

        return f"{self.statistics.capitalize()}StatisticsCalculator"
