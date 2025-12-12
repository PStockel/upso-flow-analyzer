import numpy as np

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.fingerprint.ops.normalization import (
    BscanNormalizationParams,
    normalize_emat_sensor_data,
)


def mock_data(num_of_measurements=16, num_of_ascans=64, num_of_points=64):
    """
    Generates artificial mock data for testing of the normalization pipeline

    Args:
        num_of_measurements: Number of measurements in bscan
        num_of_ascans: Number of ascans per bscan
        num_of_points: Number of data points per ascan

    Returns:
        np.ndarray: Artificial IQ data of complex data type
    """

    mock_scan_data = np.random.rand(
        num_of_measurements, num_of_ascans, num_of_points
    ) + 1.0j * np.random.rand(num_of_measurements, num_of_ascans, num_of_points)

    return mock_scan_data


def test_normalize_emat_sensor_data():
    """
    Tests the sample_emat_sensor_data function with mock data.
    """

    np.random.seed(42)  # Set seed for reproducibility

    num_of_bscans = 5
    bscans = []

    for bscan_idx in range(num_of_bscans):
        mock_scan_data = mock_data(num_of_measurements=16, num_of_ascans=64, num_of_points=64)

        current_bscan = BScan(
            timestamp=np.random.rand(),
            scan_data=mock_scan_data,
            ascan_sampling_time=1.0,
            source_file=EmatSensorDataFile(
                "./scr_short_config_20240506_121212_000.hdf5",
                storage=create_data_storage("."),
                config_type="short",
            ),
            measurement_names=[],
        )

        bscans.append(current_bscan)

    normalization_parameters = BscanNormalizationParams(
        mean=np.array([[0.5003914657421691 + 0.4998149850148897j]]),
        maximum=np.array([[0.706143719913616]]),
        total_data_seen=100,
        metric="max",
    )

    bscans_normalized = normalize_emat_sensor_data(
        bscans=bscans, normalization_parameters=normalization_parameters
    )

    targets = {
        "mean": [
            -0.0011174830691618026 - 0.001199142499480335j,
            0.0034394013899517756 + 0.00046562985326061625j,
            -0.0008630550719530824 + 1.91237967472313e-06j,
            -0.000921756788798051 + 0.0008794684122324257j,
            -0.0005371064600389713 - 0.0001478681456869524j,
        ],
        "max": [
            0.9970916697543083,
            1.0000000000000002,
            0.9976717717970434,
            0.9999170507043,
            0.9992459502503684,
        ],
    }

    for bscan_normalized_idx, bscan_normalized in enumerate(bscans_normalized):
        assert np.isclose(
            np.mean(bscan_normalized.scan_data), targets["mean"][bscan_normalized_idx], atol=1e-6
        ), "Mean prediction deviates from target."

        assert np.isclose(
            np.max(np.abs(bscan_normalized.scan_data)),
            targets["max"][bscan_normalized_idx],
            atol=1e-6,
        ), "Maximum prediction deviates from target."
