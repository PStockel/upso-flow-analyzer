"""Feature model that predicts the liquid coverage."""

import logging

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
from scipy.signal import correlate
from sklearn.decomposition import FastICA

from flowanalyzer.data.flow.feature import (
    Feature,
)
from flowanalyzer.model.flowregime.abstractfeaturecalculator import AbstractFeatureCalculator
from flowanalyzer.utils.arrayutils import downsample_array


class LiquidCoverageCalculator(AbstractFeatureCalculator):
    """Model to predict the liquid coverage"""

    def __init__(
        self,
        **kwargs: dict,
    ):
        """
        Initialize the LiquidCoverageCalculator. The 'ica' is used to entangle the
        temperature component, i.e. 24h period in signal, from the direct signals. The
        'env_idx' corresponds to the index which was identified by the ICA to hold
        that period. The 'ds_amplitudes_floor" and 'ds_amplitudes_ceils' are the maximum
        and minimum values of the direct signals (see loop for more details).
        """

        self.ica = FastICA(n_components=5)
        self.env_idx = 4
        self.ds_amplitudes_floors = np.array([])
        self.ds_amplitudes_ceils = np.array([])

    def fit(
        self,
        ds_times: np.ndarray,
        ds_amplitudes: np.ndarray,
        downsampling: int = 100,
        num_of_direct_signal_bins: int = 10000,
        bottom_sensor_idx: int = 4,
        logger: logging.Logger | None = None,
        **kwargs: dict,
    ):
        """
        Fit the flow regime model for the given times and direct signals.

        Args:
            ds_times: Array of timestamps of shape (n,)
            ds_amplitudes: Array of direct signals of shape (n,8)
            downsampling: Downsampling factor for ICA. Defaults to 100.
            num_of_direct_signal_bins: Number of bins for min-max-range histogram
            bottom_sensor_idx: Index of bottom sensor. Defaults to 4.
            logger: A logger object to use for logging messages.
        """

        s = self.ica.fit_transform(ds_amplitudes)
        num_of_icas = s.shape[-1]

        # Calculate autocorrelation of all components
        daily_periodicity = []

        for ica_idx in range(num_of_icas):
            # Downsample for performance
            s_downsampled = downsample_array(s[:, ica_idx], k=downsampling)

            s_correlation = correlate(s_downsampled, s_downsampled)
            num_samples = s_correlation.shape[0]
            f = np.fft.rfftfreq(num_samples, downsampling * (ds_times[1] - ds_times[0]))
            s_fft = np.fft.rfft(s_correlation)

            # Create mask that is true for all frequencies 'f' that correspond to a period
            # between 20h and 28h, i.e., capturing daily trends.
            daily_frequency_mask = (f >= 1 / (28 * 60 * 60)) & (f <= 1.0 / (20 * 60 * 60))

            daily_periodicity.append(
                trapezoid(np.abs(s_fft[daily_frequency_mask]), f[daily_frequency_mask])
            )

        self.env_idx = np.argmax(daily_periodicity)

        ds_amplitudes_wo_env = self._remove_environmental(ds_amplitudes=ds_amplitudes)

        self.ds_amplitudes_floors, self.ds_amplitudes_ceils = self._get_min_max_range(
            ds_amplitudes=ds_amplitudes_wo_env,
            bottom_sensor_idx=bottom_sensor_idx,
            num_of_direct_signal_bins=num_of_direct_signal_bins,
        )

        if logger is not None:
            logger.log("LiquidCoverageCalculator fitting completed.")

    def predict(self, context, data: dict) -> list[Feature]:
        """
        Predict features with the AbstractFeatureCalculator class. This
        methods determines the minimum and maximum values that are
        associated with an empty and filled pipe and rescales the direct
        signals accordingly with an exponential law. Afterwards, the results
        are interpreted as the coverage ratio (0% to 100%).

        Args:
            data: Dictionary containing the following items:
                - ds_times: np.ndarray,
                - ds_amplitudes: np.ndarray,
                - logger: A logger object to use for logging messages.

        Returns:
            List of predicted liquid coverage features
        """

        ds_times = data["ds_times"]
        ds_amplitudes = data["ds_amplitudes"]

        ds_amplitudes_wo_env = self._remove_environmental(ds_amplitudes=ds_amplitudes)

        ds_amplitudes_scaled = self._scale_min_max_range(
            ds_amplitudes=ds_amplitudes_wo_env,
            direct_signal_floors=self.ds_amplitudes_floors,
            direct_signal_ceils=self.ds_amplitudes_ceils,
        )

        liquid_coverage_amplitudes = self._get_liquid_coverage(ds_amplitudes=ds_amplitudes_scaled)

        feature_list = [
            Feature(
                timestamp=ds_times[feature_idx],
                feature_dict={"liquid_coverage": liquid_coverage_amplitudes[feature_idx]},
            )
            for feature_idx in range(ds_times.shape[0])
        ]

        return feature_list

    def _get_min_max_range(
        self,
        ds_amplitudes: np.ndarray,
        bottom_sensor_idx: int = 4,
        num_of_direct_signal_bins: int = 10000,
    ) -> float:
        """
        Calculates the floor and ceiling of the direct signal by transforming
        the data into a histogramm and fitting a Gaussian distribution to
        the main and side peaks.

        Args:
            ds_amplitudes: Array with direct signal amplitudes
            bottom_sensor_idx: Index of bottom sensor, e.g. sensor 4
            num_of_direct_signal_bins: Number of bins of histogramm

        Returns:
            Minimum of side peak as mean - 3*std (bottom sensor) and
                mean of main peak (top sensor)
        """

        # Find ceiling
        ds_amplitudes_ceils = []
        for sensor_idx in range(ds_amplitudes.shape[1]):
            hist, bin_edges = np.histogram(
                ds_amplitudes[:, sensor_idx], bins=num_of_direct_signal_bins
            )
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            cumsum = np.cumsum(hist)

            ds_amplitudes_ceil = bin_centers[np.searchsorted(cumsum, 0.99 * cumsum[-1])]
            ds_amplitudes_ceils.append(ds_amplitudes_ceil)

            if sensor_idx == bottom_sensor_idx:
                # Assuming that the floor is the minimum value of "non-max" values without outliers
                ds_floor_at_bottom = bin_centers[np.searchsorted(cumsum, 0.01 * cumsum[-1])]

        def gaussian_fnc(x: np.ndarray, a: float, b: float, mu: float, sigma: float) -> np.ndarray:
            """Gaussian function for fitting"""
            return a * np.exp(-((x - mu) ** 2) / (2 * sigma**2)) + b

        p0 = [
            np.min(ds_amplitudes_ceils) - np.max(ds_amplitudes_ceils),
            np.min(ds_amplitudes_ceils),
            ds_amplitudes.shape[1] // 2,
            ds_amplitudes.shape[1] // 2,
        ]
        lower = [
            -np.max(ds_amplitudes_ceils),
            np.min(ds_amplitudes_ceils),
            0.0,
            0.0,
        ]
        upper = [
            0.0,
            np.max(ds_amplitudes_ceils),
            ds_amplitudes.shape[1],
            ds_amplitudes.shape[1],
        ]
        x = np.linspace(0, ds_amplitudes.shape[1] - 1, ds_amplitudes.shape[1])
        popt, _ = curve_fit(gaussian_fnc, x, ds_amplitudes_ceils, p0=p0, bounds=(lower, upper))

        ds_amplitudes_ceils = np.array(ds_amplitudes_ceils) - gaussian_fnc(
            x, popt[0], 0, popt[2], popt[3]
        )
        direct_signal_floors = (
            ds_floor_at_bottom
            * np.array(ds_amplitudes_ceils)
            / ds_amplitudes_ceils[bottom_sensor_idx]
        )

        return direct_signal_floors, ds_amplitudes_ceils

    def _remove_environmental(self, ds_amplitudes: np.ndarray) -> np.ndarray:
        """
        Remove the environmental component that is marked with env_idx.

        Args:
            ds_amplitudes: Array of direct signals of shape (n,8)

        Returns:
            Array of direct signals of shape (n,8) without environmental
                influences
        """

        s = self.ica.transform(ds_amplitudes)
        s[:, self.env_idx] = 0.0  # Remove Temperature

        return s @ self.ica.mixing_.T + self.ica.mean_

    def _scale_min_max_range(
        self,
        ds_amplitudes: np.ndarray,
        direct_signal_floors: np.ndarray,
        direct_signal_ceils: np.ndarray,
    ) -> np.ndarray:
        """
        Transforms the direct signals into values from zero to one, where
        zero means no liquid and one means fully covered with liquid. This
        transformation is done by rescaling the direct signals and clipping
        the values that are above or below the ceiling and floor, respectively.

        Args:
            ds_amplitudes: Array with direct signal amplitudes
            direct_signal_floors: Floor value of direct signals, i.e.,
                with liquid
            direct_signal_ceils: Ceiling value of direct signals, i.e.,
                without liquid

        Returns:
            Thresholded direct signals
        """

        if (direct_signal_floors - direct_signal_ceils > 0).any():
            raise ValueError(
                f"Floor value must be lower than ceil value. "
                f"Got {direct_signal_floors=} and {direct_signal_ceils=}"
            )

        activation = (np.log(ds_amplitudes) - np.log(direct_signal_ceils)) / (
            np.log(direct_signal_floors) - np.log(direct_signal_ceils)
        )

        return np.clip(activation, 0, 1)

    def _get_liquid_coverage(self, ds_amplitudes: np.ndarray) -> np.ndarray:
        """
        Calculate the liquid covered area around the pipe from the activation
        of the direct signals.

        Args:
            ds_amplitudes: Array with activations of the direct signals

        Returns:
            Fraction of sensor arc area that is wetted
        """

        return np.mean(ds_amplitudes, axis=1)
