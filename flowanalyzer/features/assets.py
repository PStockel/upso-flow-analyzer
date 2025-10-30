"""Assets for fingerprint generation of EMAT sensor data."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.data.sensor.bscan import (
    get_measurement_indices,
    load_bscans_from_file_list,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.features.configs import FeatureConfig
from flowanalyzer.features.ops.feature import (
    Feature,
    save_features_to_hdf5,
)
from flowanalyzer.features.ops.human_generated_features import (
    direct_signal_analysis,
    doppler_analysis,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data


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
        sensor_files=[sensor_files[1]],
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

        bscans_sampled = sample_emat_sensor_data(
            bscans=bscans_loaded,
            ascan_start=config.ascan_start,
            ascan_stop=config.ascan_stop,
            a_scan_stride=config.a_scan_stride,
            num_of_partitions=config.num_of_partitions,
        )

        bscan_idx = 0
        feature_list = []
        while bscan_idx < len(bscans_sampled):
            if len(bscan_window) == window_size:
                bscan_window.pop(0)

            bscans_to_add = min(window_size - len(bscan_window), len(bscans_sampled) - bscan_idx)
            bscan_window.extend(bscans_sampled[bscan_idx : bscan_idx + bscans_to_add])
            bscan_idx += bscans_to_add

            if len(bscan_window) == window_size:
                direct_signal_features = direct_signal_analysis(
                    bscans=bscan_window,
                    measurement_indices=indices_for_spectral_features,
                )
                doppler_features = doppler_analysis(bscan_window[-1], indices_for_doppler_features)
                # doppler_longterm_feature = doppler_longterm_analysis(bscans_loaded)

                timestamp = bscan_window[-1].timestamp
                feature = Feature(
                    timestamp=timestamp,
                    direct_signal_features=direct_signal_features,
                    doppler_features=doppler_features,
                    #  doppler_longterm_feature=doppler_longterm_feature,
                )

                feature_list.append(feature)

        save_features_to_hdf5(
            data_storage=context.resources.output_storage,
            file_features=feature_list,
            filename=sensor_file.filename,
            logger=context.log,
            job_name=context.job_name,
            run_id=context.run_id,
        )
