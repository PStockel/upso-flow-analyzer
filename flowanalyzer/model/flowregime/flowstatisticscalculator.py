"""Feature model that predicts the flow statistics."""

import logging

import pandas as pd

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

        # Convert timestamps to datetime
        df_times = pd.to_datetime(ds_times, unit="s")

        # Create DataFrame
        df = pd.DataFrame(ds_amplitudes, index=df_times)

        # Compute rolling window statistics
        rolling = df.rolling(f"{window}s")

        if self.statistics == "roll_mean_of_ds":
            rolling_statistics = rolling.mean()
        elif self.statistics == "roll_min_of_ds":
            rolling_statistics = rolling.min()
        elif self.statistics == "roll_max_of_ds":
            rolling_statistics = rolling.max()
        elif self.statistics == "roll_std_of_ds":
            rolling_statistics = rolling.std()
        else:
            raise ValueError(f"Invalid statistics. Got {self.statistics=}.")

        feature_list = [
            Feature(
                timestamp=ds_times[feature_idx],
                feature_dict={
                    self.statistics: rolling_statistics.to_numpy()[feature_idx],
                },
            )
            for feature_idx in range(rolling_statistics.shape[0])
        ]

        return feature_list

    def get_class_name(self):
        """Returns the class name of the instance."""

        return f"{self.statistics.capitalize()}StatisticsCalculator"
