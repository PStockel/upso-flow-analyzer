import numpy as np

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.preprocessing.ops.sampling import sample_emat_sensor_data


def mock_data(num_of_measurements=16, num_of_ascans=64, num_of_points=64):
    """
    Generates artificial mock data for testing of the sampling pipeline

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


def test_clean_emat_sensor_data():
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
            scr_file=DataFile("./scr_short_config_20240506_121212_000.hdf5"),
            measurement_names=[],
        )

        bscans.append(current_bscan)

    bscans_sampled = sample_emat_sensor_data(
        bscans=bscans, ascan_start=5, ascan_stop=108, a_scan_stride=2, num_of_partitions=2
    )

    assert len(bscans_sampled) == 10, (
        f"Wrong number of sampled bscans. Got {len(bscans)} instead of 10."
    )
    assert bscans_sampled[0].scan_data.shape == (16, 16, 59), (
        f"Wrong shape of scan_data. Got {bscans_sampled[0].scan_data.shape} "
        f"instead of (16, 16, 59)."
    )
    assert np.isclose(
        bscans_sampled[0].scan_data[8, 8, 30], 0.408172388731037 + 0.815454948762138j, atol=1e-6
    ), "Wrong value in scan_data."
