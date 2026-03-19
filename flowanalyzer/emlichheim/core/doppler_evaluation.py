"""Doppler evaluation functions for Emlichheim flow analyzer data."""

import logging
from collections.abc import Iterator

import numpy as np
from common.data_types.state_data import StateDataKey
from common.ids import MpfSensorId
from common.waveform import WaveformDataType
from config import MpfConfigType
from config.measurement import MpfMeasurementCfg
from datalogging_v2.hdf5_file_data_record import Hdf5FileDataRecord
from pydantic import BaseModel
from scipy.signal import lfilter

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.utils.ioutils import get_max_batch_size

# Constants
MULTI_SEQUENCE_LENGTH = 8  # TX sequence length for multi-pattern mode


class DopplerStateData(BaseModel):
    """Pydantic model for doppler state data.

    Attributes:
        timestamps: Array of timestamps for the state data.
        iq_noise_fwd: Complex IQ data for forward noise signal.
        iq_doppler_fwd: Complex IQ data for forward doppler signal.
    """

    timestamps: np.ndarray
    iq_noise_fwd: np.ndarray
    iq_doppler_fwd: np.ndarray

    class Config:  # noqa: D106
        arbitrary_types_allowed = True


def get_nco_frequency(sensor_file: EmatSensorDataFile) -> float:
    """Get the NCO frequency from the given EmatSensorDataFile.
    Args:
        sensor_file: EmatSensorDataFile instance to read from.
    Returns:
        NCO frequency in Hz.
    """

    with sensor_file.get() as buffer:
        with Hdf5FileDataRecord.reader(buffer, allow_unsafe_config_reads=True) as data_log:
            measurement_cfg: MpfMeasurementCfg
            measurement_cfg = data_log.config[MpfConfigType.MpfMeasurement]

            nco_frequency_idx = (
                measurement_cfg.state_list[1]
                .timeslot_list[0]
                .sensor_timeslots[0]
                .rx.nco_frequency_id
            )
            nco_frequency_key = f"NcoFrequency{nco_frequency_idx:d}"
            nco_frequency = measurement_cfg.iq_demodulation_params[nco_frequency_key]

    return nco_frequency


def read_doppler_signals_from_hdf5(
    sensor_file: EmatSensorDataFile, *, logger: logging.Logger
) -> Iterator[DopplerStateData | None]:
    """Read doppler signals from the given EmatSensorDataFile.
    Args:
        sensor_file: EmatSensorDataFile instance to read from.

    Returns:
        Iterator of DopplerStateData instances containing doppler signal data.
        If a state does not contain meaningful data, None is yielded.
    """

    with sensor_file.get() as buffer:
        with Hdf5FileDataRecord.reader(buffer, allow_unsafe_config_reads=True) as data_log:
            # this data contains the doppler signals:
            key_00_fwd = StateDataKey(0, MpfSensorId.SENSOR_A, WaveformDataType.COMPLEX_IQ_FORWARD)
            key_01_fwd = StateDataKey(0, MpfSensorId.SENSOR_B, WaveformDataType.COMPLEX_IQ_FORWARD)

            for state_data in data_log.iter_state_data():
                try:
                    doppler_state = DopplerStateData(
                        timestamps=state_data.get_timestamps(),
                        iq_noise_fwd=state_data.get_data(key_01_fwd),
                        iq_doppler_fwd=state_data.get_data(key_00_fwd),
                    )
                    yield doppler_state
                except Exception as e:
                    logger.warning(
                        f"Could not read doppler signals from state {state_data.state_iter}: {e}"
                    )
                    yield None


def check_batch_size_doppler_data(
    sensor_files: list[EmatSensorDataFile],
    batch_size_in: int,
    logger: logging.Logger,
) -> int:
    """Check and adjust the batch size for processing state data from sensor files.
    This assumes that a single file fits into memory.
    Args:
        sensor_files: List of EmatSensorDataFile instances to be processed.
        batch_size_in: Initial batch size input.
        logger: Logger instance to log warnings or info.
    Returns:
        Adjusted batch size for processing.
    """

    for sensor_file in sensor_files:
        try:
            state_dict_list = list(
                read_doppler_signals_from_hdf5(
                    sensor_file=sensor_file,
                    logger=logger,
                )
            )
            if len(state_dict_list) > 0:
                break
        except Exception as e:
            logger.warning(f"Could not load bscans from file {sensor_file.filename}: {e}")
            continue

    bscan_memory = len(state_dict_list) * np.sum(
        [
            np.prod(getattr(state_dict_list[0], field).shape)  # bscan shape
            * np.dtype(getattr(state_dict_list[0], field).dtype).itemsize
            for field in state_dict_list[0].model_fields.keys()
        ]
    )

    max_batch_size = get_max_batch_size(
        bscan_memory=bscan_memory,
        device_type="cpu",
    )
    logger.info(f"Maximum batch size for current configuration: {max_batch_size}")
    batch_size = min(
        batch_size_in,
        max_batch_size,
    )
    if batch_size < batch_size_in:
        logger.warning(
            f"Reducing batch size from {batch_size_in} to {batch_size} due to memory constraints.",
        )
    return batch_size


def calc_circular_segment_area(h: float, r: float) -> float:
    """
    Calculate the area of a circular segment given height h and radius r.

    The input geometry must be physically and mathematically valid. In
    particular, the radius must be positive and the segment height must
    lie between 0 and 2 * r (inclusive). Violating these constraints
    would cause domain errors in the underlying arccos/sqrt operations
    and result in NaN values.

    Args:
        h (float): Height of the segment.
        r (float): Radius of the circle.
    Returns:
        float: Area of the circular segment.
    Raises:
        ValueError: If ``r`` is not positive or ``h`` is outside the
            valid range [0, 2 * r].
    """

    if r <= 0:
        raise ValueError(f"Invalid circular segment geometry: radius must be positive, got r={r}.")
    if h < 0 or h > 2 * r:
        raise ValueError(
            "Invalid circular segment geometry: height must satisfy "
            f"0 <= h <= 2 * r (0 <= h <= {2 * r}), got h={h}."
        )
    area = (r**2) * np.arccos(1 - h / r) - (r - h) * (np.sqrt(2 * r * h - h**2))
    return area


def evaluate_doppler_signals(
    timestamps: np.ndarray,
    cleaned_iq: np.ndarray,
    nco_frequency: float,
    channel_slice: slice = slice(20, 30),
) -> tuple[float, float]:
    """Evaluate the cleaned doppler signals from a single measurement.

    Args:
        timestamps (np.ndarray): Array of timestamp values.
        cleaned_iq(np.ndarray): Cleaned IQ data of shape (num_samples, num_channels).
        nco_frequency (float): NCO frequency.
        channel_slice (slice): Slice to select specific channels.

    Returns:
        float: Estimated liquid velocity in m/s.
        float: Timestamp corresponding to the evaluated doppler signal.
    """
    # it actually could make sense to move this to the pyfunc predict to reduce the
    # memory footprint

    doppler_prf = 1.0 / 1.24e-3
    v_ph = 2651.0

    # Apply channel slice
    cleaned_iq_sliced = cleaned_iq[:, channel_slice]

    doppler_shift = np.sum(cleaned_iq_sliced[:-1, :] * np.conj(cleaned_iq_sliced[1:, :]), axis=1)

    n = 500
    b = np.ones(n) / n
    a = 1.0

    doppler_shift_avr = lfilter(b, a, doppler_shift)
    tau_avr = np.angle(doppler_shift_avr, deg=False) / (2.0 * np.pi * nco_frequency)
    v_tau_avr = v_ph * tau_avr * doppler_prf / 2

    selection = np.abs(v_tau_avr) > 0.0
    if np.any(selection):
        v_tau_avr = float(np.mean(v_tau_avr[selection]))
    else:
        logging.warning(
            "evaluate_doppler_signals: no non-zero velocity samples found; "
            "falling back to 0.0 m/s.",
        )
        v_tau_avr = 0.0
    timestamp = timestamps[0]

    return v_tau_avr, timestamp


def compute_flowrate(
    liquid_velocity: float, pipe_inner_diameter: float = 0.0729, liquid_height: float = 0.0729
) -> float:
    """Compute the liquid flowrate based on the liquid velocity, the liquid height,
        and the pipe inner diameter.

    Args:
        liquid_velocity (float): Liquid flow velocity value in m/s.
        pipe_inner_diameter (float): Inner diameter of the pipe in meters.
        liquid_height (float): Height of the liquid in the pipe in meters.

    Returns:
        float: Flowrate in m^3/h.
    """

    area = calc_circular_segment_area(h=liquid_height, r=pipe_inner_diameter / 2.0)

    flowrate_m3s = area * liquid_velocity
    flowrate_m3h = flowrate_m3s * 3600.0

    return flowrate_m3h
