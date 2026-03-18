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
        iq_noise_bwd: Complex IQ data for backward noise signal.
        iq_doppler_fwd: Complex IQ data for forward doppler signal.
        iq_doppler_bwd: Complex IQ data for backward doppler signal.
    """

    timestamps: np.ndarray
    iq_noise_fwd: np.ndarray
    iq_noise_bwd: np.ndarray
    iq_doppler_fwd: np.ndarray
    iq_doppler_bwd: np.ndarray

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
    sensor_file: EmatSensorDataFile, *, swap_sensors: bool, logger: logging.Logger
) -> Iterator[DopplerStateData | None]:
    """Read doppler signals from the given EmatSensorDataFile.
    Args:
        sensor_file: EmatSensorDataFile instance to read from.
        swap_sensors: Boolean flag to indicate if sensors should be swapped.

    Returns:
        Iterator of DopplerStateData instances containing doppler signal data.
        If a state does not contain meaningful data, None is yielded.
    """

    with sensor_file.get() as buffer:
        with Hdf5FileDataRecord.reader(buffer, allow_unsafe_config_reads=True) as data_log:
            if swap_sensors:
                (sensor_a, sensor_b) = (MpfSensorId.SENSOR_B, MpfSensorId.SENSOR_A)
            else:
                (sensor_a, sensor_b) = (MpfSensorId.SENSOR_A, MpfSensorId.SENSOR_B)

            measurement_cfg: MpfMeasurementCfg
            measurement_cfg = data_log.config[MpfConfigType.MpfMeasurement]

            # read pattern sequence from sensor 01,
            # because in Emlicheim, mux-boards A and B are swapped:
            tx_sequence_index = (
                measurement_cfg.state_list[0].timeslot_list[0].sensor_timeslots[0].tx.mux_pattern_id
            )
            tx_sequence = (
                measurement_cfg.sensor_setups[0]
                .mux_pattern_list[tx_sequence_index]
                .mux_active_pin_id_list
            )

            # this data contains the doppler signals:
            key_00_fwd = StateDataKey(0, sensor_b, WaveformDataType.COMPLEX_IQ_FORWARD)
            key_00_bwd = StateDataKey(0, sensor_b, WaveformDataType.COMPLEX_IQ_BACKWARD)

            # this data is recorded at the opposite side of the pipe and
            # hopefully does not contain doppler data:
            key_01_fwd = StateDataKey(0, sensor_a, WaveformDataType.COMPLEX_IQ_FORWARD)
            key_01_bwd = StateDataKey(0, sensor_a, WaveformDataType.COMPLEX_IQ_BACKWARD)

            for state_data in data_log.iter_state_data():
                try:
                    should_process = len(tx_sequence) == 1 or (
                        len(tx_sequence) == MULTI_SEQUENCE_LENGTH
                        and state_data.super_loop_iter == 0
                    )

                    if should_process:
                        doppler_state = DopplerStateData(
                            timestamps=state_data.get_timestamps(),
                            iq_noise_fwd=state_data.get_data(key_01_fwd),
                            iq_noise_bwd=state_data.get_data(key_01_bwd),
                            iq_doppler_fwd=state_data.get_data(key_00_fwd),
                            iq_doppler_bwd=state_data.get_data(key_00_bwd),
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
                    swap_sensors=True,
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


def evaluate_doppler_signals(
    cleaned_iq: np.ndarray, nco_frequency: float, channel_slice: slice
) -> np.ndarray:
    """Evaluate the cleaned doppler signals from a single measurement.

    Args:
        cleaned_iq(np.ndarray): Cleaned IQ data of shape (num_samples, num_channels).
        nco_frequency (float): NCO frequency.
        channel_slice (slice): Slice to select specific channels.

    Returns:
        np.ndarray: Evaluated doppler velocity signal.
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

    return v_tau_avr
