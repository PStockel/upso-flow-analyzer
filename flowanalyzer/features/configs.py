"""Configs for fingerprint generation of EMAT sensor data."""

from dagster import Config


class FeatureConfig(Config):
    """Configuration for training/fitting the parameters for normalization."""

    window_duration_seconds: float = 30 * 60  # 30 minutes
    measurements_for_spectral_features: list[str] = [  # noqa: RUF012
        "04F_12B_00",
        "03F_11B_00",
        "02F_10B_00",
        "01F_09B_00",
        "00F_08B_00",
    ]
    measurements_for_doppler_features: list[str] = [  # noqa: RUF012
        "04F_04F_02",
        "04F_04F_03",
        "04F_04F_04",
        "04F_04F_05",
        "04F_04F_06",
        "04F_04F_07",
        "04F_04F_08",
    ]
    ascan_start: int = 5
    ascan_stop: int = 108
    a_scan_stride: int = 2
    num_of_partitions: int = 2
