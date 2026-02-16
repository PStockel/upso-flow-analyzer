"""Feature model that predicts the flow stability."""

import logging

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import detrend, spectrogram

from flowanalyzer.data.flow.feature import (
    Feature,
)
from flowanalyzer.model.flowregime.abstractfeaturecalculator import AbstractFeatureCalculator


class FlowStabilityCalculator(AbstractFeatureCalculator):
    """Model to predict the flow stability"""

    def _initialize_model(
        self,
        **kwargs: dict,
    ):
        """
        _initialize_model method not required for FlowStabilityModel; implemented
        to be compliant with AbstractFeatureCalculator class.
        """

        pass

    def fit(self, logger: logging.Logger | None = None, **kwargs: dict):
        """
        Fit method not required for FlowStabilityModel; implemented to be compliant
        with AbstractFeatureCalculator class.
        """

        pass

    def predict(self, context, data: dict) -> list[Feature]:
        """
        Predict the flow stability feature by applying a spectrogram to the
        direct signals. The method parameters allow to tune the period of
        interest, i.e., the period/frequencies that are analyzed. Note that
        the output shape depends on the period of interest, i.e., the
        longer the period of interest, the coarser are the data points.

        Args:
            data: Dictionary containing the following items:
                - ds_times: Array of timestamps of shape (n,)
                - ds_amplitudes: Array of direct signals of shape (n,8)
                - period_of_interest_min: Start period for frequency analysis
                - period_of_interest_max: Stop period for frequency analysis
                - min_cycle_count: Minimum number of cycles of t_max frequency
                - logger: A logger object to use for logging messages.

        Returns:
            List of predicted flow stability features
        """

        ds_times = data["ds_times"]
        ds_amplitudes = data["ds_amplitudes"]
        period_of_interest_min = data["period_of_interest_min"]
        period_of_interest_max = data["period_of_interest_max"]
        min_cycle_count = data["min_cycle_count"]

        ds_times_uniform, _ = self._unify_timestamps(ds_times=ds_times, ds_amplitudes=ds_amplitudes)

        flow_stability_times, flow_stability_amplitudes, _, _ = self._get_spectrograms(
            ds_amplitudes=ds_amplitudes,
            sampling_step=ds_times_uniform[1] - ds_times_uniform[0],
            f_min=1.0 / period_of_interest_max,
            f_max=1.0 / period_of_interest_min,
            min_cycle_count=min_cycle_count,
        )

        flow_stability_times += ds_times[0]

        feature_list = [
            Feature(
                timestamp=flow_stability_times[feature_idx],
                feature_dict={"flow_stability": flow_stability_amplitudes[feature_idx]},
            )
            for feature_idx in range(flow_stability_times.shape[0])
        ]

        return feature_list

    def _unify_timestamps(self, ds_times: np.ndarray, ds_amplitudes: np.ndarray) -> np.ndarray:
        """
        Interpolates the direct signal data to be on a uniform grid by
        taking the median time delta.

        Args:
            ds_times: Timestamp array
            ds: Direct signal time series

        Returns:
            Uniform direct signal array
        """

        num_of_sensors = ds_amplitudes.shape[1]

        dt = np.median(np.diff(ds_times))
        ds_times_uniform = np.arange(ds_times[0], ds_times[-1], dt)

        ds_amplitudes_uniform = np.empty((ds_times_uniform.shape[0], num_of_sensors))

        for sensor_idx in range(num_of_sensors):
            interp = interp1d(ds_times, ds_amplitudes[:, sensor_idx], kind="linear")
            ds_amplitudes_uniform[:, sensor_idx] = interp(ds_times_uniform)

        return ds_times_uniform, ds_amplitudes_uniform

    def _get_spectrograms(
        self,
        ds_amplitudes: np.ndarray,
        sampling_step: float,
        f_min: float,
        f_max: float,
        min_cycle_count: float,
        window_overlap: float = 0.5,
        window_fn="hann",
    ):
        """
        Compute time-resolved band energy [J/Hz] between the frequencies [fmin, fmax] from a 1D
        time series signal.

        Args:
            ds: Direct signal time series
            sampling_step: Sampling time of direct signal
            f_min: Lower frequency edge
            f_max: Upper frequency edge
            min_cycle_count: Minimum number of cycles of t_max frequency
            window_length: Window length of STFT in seconds
            window_overlap: Window overlap as relative factor
            window_fn: Window to reduce leakage; internal power correction preserves total variance.
                Possible options are 'hann' 'hamming' (non exhaustive).

        Returns:
            Tuple of time stamps (center of each window), energy [J/Hz] versus time, frequencies,
                and spectogram (PSD)
        """

        num_of_sensors = ds_amplitudes.shape[1]
        min_cycle_count = 3

        energy_density = None
        for sensor_idx in range(num_of_sensors):
            # Remove DC offset
            ds_amplitudes_detrended = detrend(ds_amplitudes[:, sensor_idx], type="constant")

            nperseg = int(min_cycle_count / (sampling_step * f_min))
            nperseg = max(nperseg, 8)
            nperseg = min(nperseg, int(ds_amplitudes.shape[0] * 0.2))
            noverlap = round(window_overlap * nperseg) - 1

            # Spectrogram as PSD over time
            f, t, sxx = spectrogram(
                ds_amplitudes_detrended,
                fs=1.0 / sampling_step,
                window=window_fn,
                nperseg=nperseg,
                noverlap=noverlap,
                detrend=False,
                scaling="density",
                mode="psd",
            )

            # Select frequency band
            if energy_density is None:
                energy_density = np.full((sxx.shape[-1], num_of_sensors), fill_value=np.nan)

            band_mask = (f >= f_min) & (f <= f_max)

            if np.any(band_mask):
                # Integrate PSD over frequency to get band power
                energy_density[:, sensor_idx] = np.mean(sxx[band_mask, :], axis=0)

            else:
                # Interpolate PSD
                energy_density[:, sensor_idx] = self.interpolate_spectrogram(
                    f=f, sxx=sxx, f0=(f_max + f_min) / 2
                )

        energy_density = 10 * np.log10(np.mean(energy_density, axis=-1) / 1e-3 + 1e-12)

        return t, energy_density, f, sxx
