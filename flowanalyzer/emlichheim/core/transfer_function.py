"""This module provides functionality for handling transfer functions in the Emlichheim model."""

import logging
from typing import Any

import mlflow
import numpy as np
from sklearn.exceptions import NotFittedError

from flowanalyzer.emlichheim.core.doppler_evaluation import DopplerStateData


class TransferFunctionModel(mlflow.pyfunc.PythonModel):
    """MLflow Python model wrapper for the TransferFunction."""

    nco_frequency: float
    model: np.ndarray | None

    def __init__(self, nco_frequency: float):
        """
        Initialize the TransferFunctionModel.

        Args:
            nco_frequency (float): NCO frequency of the sensor the model is fitted for.
        """
        self.nco_frequency = nco_frequency
        self.model = None

        if self.nco_frequency is None:
            raise ValueError("nco_frequency must be provided to initialize TransferFunctionModel.")

    @property
    def transfer_function(self) -> np.ndarray | None:
        """
        Get the fitted transfer function model.

        Returns:
            np.ndarray | None: The fitted transfer function model.

        Raises:
            NotFittedError: If the model has not been fitted yet.
        """
        if self.model is None:
            raise NotFittedError("Transfer function model has not been fitted yet.")

        return self.model

    def fit(self, doppler_states: list[DopplerStateData], logger: logging.Logger | None = None):
        """
        Fit the transfer function based on the provided state data.
        Corresponds to the variable transfer_function in the script.

        Args:
            doppler_states: List of doppler state data to fit the transfer function on.
            logger (Optional[logging.Logger]): Logger for logging information.
        """

        # shape (num_samples_total, num_channels)
        iq_noise_fwd = np.concatenate([s.iq_noise_fwd for s in doppler_states], axis=0)

        iq_doppler_fwd = np.concatenate([s.iq_doppler_fwd for s in doppler_states], axis=0)

        noise_measurement_fwd = (iq_doppler_fwd, iq_noise_fwd)

        noise_sensor_fwd_iq = noise_measurement_fwd[1] - np.mean(noise_measurement_fwd[1], axis=0)

        # this sensor will later pick up doppler signals
        # (here noise only, too, because tx was deativated):
        doppler_sensor_fwd_iq = noise_measurement_fwd[0] - np.mean(noise_measurement_fwd[0], axis=0)

        # calculate spectra. Here, arrays of 1D-FFTs along the time axis
        # are calculated, in contrast to 2D-FFTs used later for Doppler:

        n_fft = 2048  # use FFT length longer than iq_signals for nicer plotting
        # n_fft = noise_sensor_iq.shape[-1]  # use FFT length that matches the orignal signal length

        # shape (n_samples, n_fft)
        noise_sensor_spectra = np.fft.fft(noise_sensor_fwd_iq, n_fft, axis=-1)

        doppler_sensor_spectra = np.fft.fft(doppler_sensor_fwd_iq, n_fft, axis=-1)

        # a 'transfer function' is needed to calculate the noise in the
        # doppler-sensor data from the noise in the noise-sensor data.
        # The transfer function adjusts phase and amplitude in FFT-Space
        # and compensates differences in hardware channels and coupling
        # of the same EMI source into the different sensors.

        # calculate transfer function (not scaled by amplitude) for each
        # shot and average over all shots:
        transfer_function = np.mean(doppler_sensor_spectra * np.conj(noise_sensor_spectra), axis=0)

        # calculate the average noise sensor's power spectrum for scaling:
        noise_sensor_power = np.mean(noise_sensor_spectra * np.conj(noise_sensor_spectra), axis=0)

        # scale the transfer function:
        transfer_function = transfer_function / noise_sensor_power

        # array of shape (n_fft, ), complex values
        self.model = transfer_function

    def transform(
        self,
        doppler_states: list[DopplerStateData],
        logger: logging.Logger | None = None,
    ) -> np.ndarray:
        """
        Apply the noise reductiontransfer function to the provided Emat state data.

        Args:
            doppler_states: List of doppler state data to be cleaned.
            logger (Optional[logging.Logger]): Logger for logging information.
        Returns:
            list[np.ndarray]: The cleaned state data
        """

        if self.transfer_function is None:
            raise ValueError("Transfer function model has not been fitted yet.")

        # this comes from the fitting on the noise data
        transfer_function = self.transfer_function

        n_fft = 2048

        # concatenate states
        iq_noise_fwd = np.concatenate(
            [s.iq_noise_fwd for s in doppler_states], axis=0
        )  # shape (num_samples_total, num_channels)

        iq_doppler_fwd = np.concatenate(
            [s.iq_doppler_fwd for s in doppler_states], axis=0
        )  # shape (num_samples_total, num_channels)

        real_measurement_fwd = (iq_doppler_fwd, iq_noise_fwd)

        noise_sensor_fwd_iq = real_measurement_fwd[1] - np.mean(real_measurement_fwd[1], axis=0)

        # this sensor will later pick up doppler signals
        # (here noise only, too, because tx was deativated):
        doppler_sensor_fwd_iq = real_measurement_fwd[0] - np.mean(real_measurement_fwd[0], axis=0)

        # calculate spectra. Here, arrays of 1D-FFTs along the time axis
        # are calculated, in contrast to 2D-FFTs used later for Doppler:
        noise_sensor_spectra = np.fft.fft(noise_sensor_fwd_iq, n_fft, axis=-1)

        doppler_sensor_spectra = np.fft.fft(doppler_sensor_fwd_iq, n_fft, axis=-1)

        # subtract EMI data:
        cleaned_spectra = doppler_sensor_spectra - transfer_function * noise_sensor_spectra

        cleaned_iq = np.fft.ifft(cleaned_spectra, n_fft, axis=-1)

        return cleaned_iq

    def predict(
        self,
        context,
        model_input: list[DopplerStateData],
    ) -> Any:
        """
        Apply the transfer function to the input data.
        Args:
            context: MLflow model context.
            model_input: List of state data dictionaries to be cleaned.
        Returns:
            The cleaned state data.
        """
        return self.transform(doppler_states=model_input)
