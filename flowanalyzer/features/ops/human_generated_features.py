"""Human generated feature extraction operations."""

import numpy as np

from flowanalyzer.data.sensor.bscan import BScan


def direct_signal_analysis(
    bscans: list[BScan], focus_idx: int, measurement_indices: list[int]
) -> np.ndarray:
    """
    Perform spectral analysis on the given B-scan data.

    Args:
        bscans (np.ndarray): 3D numpy array of shape (num_bscans, num_measurements, num_ascans).
        measurement_indices (list[int]): List of measurement indices to analyze.

    Returns:
        np.ndarray: Spectral features extracted from the B-scan data.
    """

    max_magnitude_idx = np.argmax(
        np.mean(abs(bscans[0].scan_data[measurement_indices]), axis=1), axis=1
    )

    direct_signals_array = np.array(
        [abs(bscan.scan_data[measurement_indices, :, max_magnitude_idx]) for bscan in bscans]
    )
    direct_signals_array = np.transpose(direct_signals_array, (1, 0, 2))
    direct_signals_array = direct_signals_array.reshape((direct_signals_array.shape[0], -1))

    # magnitude analysis
    window_min = np.min(direct_signals_array, axis=1, keepdims=True)
    window_max = np.max(direct_signals_array, axis=1, keepdims=True)

    direct_signals_array_focused = direct_signals_array[:, focus_idx:]
    direct_signals_normalized = (direct_signals_array_focused - window_min) / (
        window_max - window_min
    )

    direct_signals_mean = np.mean(direct_signals_normalized, axis=1)
    direct_signals_std = np.std(direct_signals_normalized, axis=1)

    # spectral analysis
    direct_signals_dc_blocked = direct_signals_array - np.mean(
        direct_signals_array, axis=1, keepdims=True
    )

    nfft = 2 ** (direct_signals_array.shape[1] - 1).bit_length()  # Next power of 2
    spectrum = abs(np.fft.fft(direct_signals_dc_blocked, n=nfft, axis=1))[:, : nfft // 2]
    freqs = np.fft.fftfreq(n=nfft, d=bscans[0].ascan_sampling_time)[: nfft // 2]

    spectrum_normalized = spectrum / np.sum(spectrum, axis=1, keepdims=True)

    spectral_peak_idx = np.argmax(spectrum_normalized, axis=1)

    spectral_peak_values = spectrum_normalized[
        np.arange(spectrum_normalized.shape[0]), spectral_peak_idx
    ]
    spectral_peak_freq = freqs[spectral_peak_idx]

    min_freq = 2 / (direct_signals_array.shape[1] * bscans[0].ascan_sampling_time)
    spectral_peak_values[spectral_peak_freq < min_freq] = 0
    spectral_peak_freq[spectral_peak_freq < min_freq] = 0

    features = {
        "mean": direct_signals_mean,
        "std": direct_signals_std,
        "spectral_peak_freq": spectral_peak_freq,
        "spectral_peak_values": spectral_peak_values,
    }

    return features


def doppler_analysis(bscans: list[BScan], measurement_indices: list[int]) -> np.ndarray:
    """
    Perform Doppler analysis on the given B-scan data.

    Args:
        bscans (list[BScan]): List of BScan objects.
        measurement_indices (list[int]): List of measurement indices to analyze.
    Returns:
        np.ndarray: Doppler features extracted from the B-scan data.
    """

    ascan_start = 5
    ascan_stop = 30
    signal_frequency = 190e3  # Hz
    pulse_repetition_frequency = 1 / 0.5e-3  # Hz
    v_ph = 1500  # m/s

    bscan_array = np.array([bscan.scan_data[measurement_indices] for bscan in bscans])

    bscan_array = bscan_array - np.mean(bscan_array, axis=2, keepdims=True)

    bscan_array_cropped = bscan_array[:, :, :, ascan_start:ascan_stop]
    rel_magnitude = (
        np.mean(np.abs(bscan_array_cropped), axis=(1, 3))
        / np.mean(np.abs(bscan_array), axis=(1, 3))
    ).reshape((-1, 1))

    mm01 = bscan_array_cropped[:, 0:-1, :, :] * np.conj(bscan_array_cropped[:, 1::, :, :])

    mm01 = np.max(mm01, axis=(1, 3)).reshape((-1, 1))
    real = np.real(mm01)
    imaginary = np.imag(mm01)

    phase = np.arctan2(imaginary, real) / (2.0 * np.pi)  # in periods

    phase[phase < 0] = np.mod(phase[phase < 0], 1)

    tau = phase / signal_frequency
    v_tau = v_ph * tau * pulse_repetition_frequency / 2

    magnitude_threshold = 1.5

    validity_mask = rel_magnitude > magnitude_threshold

    validity_factor = np.sum(validity_mask) / len(validity_mask)
    liquid_velocity = np.mean(v_tau[validity_mask])

    feature = {
        "liquid_velocity": liquid_velocity,
        "validity_factor": validity_factor,
    }

    return feature


# def doppler_longterm_analysis(bscans: list[BScan], measurement_indices: list[int]) -> np.ndarray:
#     """
#     Perform Doppler analysis on the given B-scan data.

#     Args:
#         bscans (list[BScan]): List of BScan objects.
#         measurement_indices (list[int]): List of measurement indices to analyze.
#     Returns:
#         np.ndarray: Doppler features extracted from the B-scan data.
#     """

#     ascan_start =5
#     ascan_stop =30
#     signal_frequency = 1.90e3  # Hz
#     pulse_repetition_frequency = 1/0.5e-3  # Hz
#     v_ph = 1500  # m/s

#     max_magnitude_idx = np.argmax(np.mean(
#         abs(bscans[0][measurement_indices:measurement_indices+1]),axis=1), axis=1)

#     magnitude_array = np.array([abs(bscan.scan_data[measurement_indices,:,max_magnitude_idx])
#                                  for bscan in bscans])
#     magnitude_array = np.transpose(magnitude_array, (1, 0, 2))
#     magnitude_array = magnitude_array.reshape((magnitude_array.shape[0], -1))


#     magnitude_array = magnitude_array - np.mean(magnitude_array, axis=1, keepdims=True)

#     nfft = np.nextpow(2, magnitude_array.shape[1])
#     spectrum = abs(np.fft.fft(magnitude_array,nfft=nfft, axis=1))
#     freqs=  np.fft.fftfreq(nfft, d=bscans[0].ascan_sampling_time)

#     spectrum_normalized = spectrum / np.sum(spectrum, axis=1, keepdims=True)

#     spectral_peak_idx = np.argmax(spectrum_normalized, axis=1)
#     spectral_peak_values = spectrum_normalized[np.arange(spectrum_normalized.shape[0]),
#                                                spectral_peak_idx]
#     spectral_peak_freq = freqs[spectral_peak_idx]

#     return spectral_peak_freq, spectral_peak_values
