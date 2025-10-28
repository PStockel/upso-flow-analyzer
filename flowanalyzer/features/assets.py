"""Assets for fingerprint generation of EMAT sensor data."""

import numpy as np
from dagster import AssetExecutionContext, asset

from flowanalyzer.data.sensor.bscan import (
    get_measurement_indices,
    load_bscans_from_file_list,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.features.configs import FeatureConfig
from flowanalyzer.features.ops.feature import (
    Feature,
    generate_feature_filename,
    save_features_to_hdf5,
)
from flowanalyzer.features.ops.human_generated_features import (
    direct_signal_analysis,
    doppler_analysis,
)


@asset(
    required_resource_keys={"output_storage"},
    group_name="feature_extraction",
)
def human_generated_features(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    config: FeatureConfig,
):
    """Asset to preprocess EMAT sensor data with given NormalizationParameters."""

    measurement_selection = [
        *config.measurements_for_spectral_features,
        *config.measurements_for_doppler_features,
    ]

    if len(sensor_files) == 0:
        err_msg = "No sensor files provided for feature extraction."
        context.log.error(err_msg)
        raise AttributeError(err_msg)

    dummy_bscan = load_bscans_from_file_list(
        sensor_files=[sensor_files[0]],
        measurements_to_load=measurement_selection,
        logger=context.log,
    )[0]

    window_size = int(
        config.window_duration_seconds
        / (dummy_bscan.scan_data.shape[1] * dummy_bscan.ascan_sampling_time)
    )

    max_bscans_num = 100
    if window_size > max_bscans_num:
        context.log.warning(
            f"Window size {window_size} exceeds max bscans number "
            f"{max_bscans_num}, setting window size to {max_bscans_num}."
        )
        window_size = max_bscans_num
    bscan_stride = int(
        config.window_stride_seconds
        / (dummy_bscan.scan_data.shape[1] * dummy_bscan.ascan_sampling_time)
    )
    if bscan_stride > window_size:
        context.log.warning(
            f"B-scan stride {bscan_stride} exceeds window size "
            f"{window_size}, setting stride to {window_size}."
        )
        bscan_stride = window_size

    indices_for_spectral_features = get_measurement_indices(
        dummy_bscan, config.measurements_for_spectral_features
    )
    indices_for_doppler_features = get_measurement_indices(
        dummy_bscan, config.measurements_for_doppler_features
    )

    bscan_window = []
    for sensor_file in sensor_files:
        bscans_loaded = load_bscans_from_file_list(
            sensor_files=[sensor_file],
            measurements_to_load=measurement_selection,
            logger=context.log,
        )

        bscan_idx = 0
        while bscan_idx < len(bscans_loaded):
            if len(bscan_window) == window_size:
                for _ in range(bscan_stride):
                    bscan_window.pop(0)
            bscans_to_add = min(window_size - len(bscan_window), len(bscans_loaded) - bscan_idx)
            bscan_window.extend(bscans_loaded[bscan_idx : bscan_idx + bscans_to_add])
            bscan_idx += bscans_to_add

            if len(bscan_window) == window_size:
                bscans_focused = [
                    bscan_window[window_size - 1 - idx] for idx in range(bscan_stride, 0, -1)
                ]
                # process direct signal and extract (percentual filling of pipe per bscan
                direct_signal_features = direct_signal_analysis(
                    bscans=bscan_window,
                    focus_idx=window_size - bscan_stride,
                    measurement_indices=indices_for_spectral_features,
                )

                doppler_features = doppler_analysis(bscans_focused, indices_for_doppler_features)

                # doppler_longterm_feature = doppler_longterm_analysis(bscans_loaded)

                timestamp = np.mean([bscan.timestamp for bscan in bscans_focused])
                feature = Feature(
                    timestamp=timestamp,
                    direct_signal_features=direct_signal_features,
                    doppler_features=doppler_features,
                    #  doppler_longterm_feature=doppler_longterm_feature,
                )

                filename = generate_feature_filename(sensor_file, timestamp)
                save_features_to_hdf5(
                    data_storage=context.resources.output_storage,
                    file_features=[feature],
                    filename=filename,
                    logger=context.log,
                    job_name=context.job_name,
                    run_id=context.run_id,
                )
