import numpy as np

from dagster import build_op_context
from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data


def mock_data(num_of_measurements=16, num_of_ascans=64, num_of_points=64):
    """
    Generates artificial mock data for testing of the cleaning pipeline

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
    mock_scan_data[8, 32:48, :] = np.inf
    mock_scan_data[8, 16:32, :] = np.nan

    return mock_scan_data


def test_clean_emat_sensor_data():
    """
    Tests the clean_emat_sensor_data function with mock data.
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
            source_file=DataFile(
                "./source_short_config_20240506_121212_000.hdf5", storage=create_data_storage(".")
            ),
            measurement_names=[],
        )

        bscans.append(current_bscan)

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log, bscans=bscans, interpolate=True, interpolation_type="mean"
    )

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for infs
        has_infs = np.isinf(bscan_cleaned.scan_data).any()
        assert not has_infs, "Cleaned bscan data contains infs."

        # Check for nans
        has_nans = np.isnan(bscan_cleaned.scan_data).any()
        assert not has_nans, "Cleaned bscan data contains nans."

    targets = [
        0.4949856451970852 + 0.49512814604387273j,
        0.4993907248512906 + 0.49812753494951834j,
        0.500991897287591 + 0.5098850132386377j,
        0.4954693338504445 + 0.5055511074886225j,
        0.49640947653194867 + 0.4922241019579583j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for mean
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from targets."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log, bscans=bscans, interpolate=True, interpolation_type="zeros"
    )

    target = 0.0

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for zeros
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, target, atol=1e-56).any(), (
            "Mean prediction deviates from target."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log, bscans=bscans, interpolate=True, interpolation_type="linear"
    )

    targets = [
        0.4908193430920087 + 0.5143035033373407j,
        0.45947123831161074 + 0.5118476129324313j,
        0.5062376915481703 + 0.5325498820822601j,
        0.4782830864084428 + 0.49499632609141675j,
        0.48370838546582007 + 0.4954869999890552j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for linear
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from target."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log,
        bscans=bscans,
        interpolate=True,
        interpolation_type="nearest",
    )

    targets = [
        0.4908193430920087 + 0.5143035033373407j,
        0.45947123831161074 + 0.5118476129324312j,
        0.5062376915481702 + 0.5325498820822601j,
        0.4782830864084428 + 0.4949963260914167j,
        0.48370838546582007 + 0.4954869999890552j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for nearest
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from target."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log,
        bscans=bscans,
        interpolate=True,
        interpolation_type="slinear",
    )

    targets = [
        0.49081934309200903 + 0.5143035033373407j,
        0.45947123831161074 + 0.5118476129324316j,
        0.5062376915481703 + 0.5325498820822596j,
        0.47828308640844275 + 0.49499632609141664j,
        0.4837083854658198 + 0.49548699998905515j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for slinear
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from target."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log, bscans=bscans, interpolate=True, interpolation_type="cubic"
    )

    targets = [
        0.7210615467601729 + 0.5061917345317917j,
        0.21363400268959348 - 0.06182832510083776j,
        0.5529576354757719 + 0.5312980570391275j,
        0.207103042693699 + 0.2828135217785681j,
        0.35778971414557076 - 0.12468361302227163j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for cubic
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from target."
        )

    bscans_cleaned = clean_emat_sensor_data(
        logger=build_op_context().log,
        bscans=bscans,
        interpolate=True,
        interpolation_type="quintic",
    )

    targets = [
        4.502507544699448 + 2.1720782225533894j,
        -1.6620377511350828 - 6.609497958181644j,
        0.9466314012502186 - 1.6227433523939476j,
        -1.384469296261202 - 0.4293881340065473j,
        0.33400545167608436 - 5.642658936761325j,
    ]

    for bscan_cleaned_idx, bscan_cleaned in enumerate(bscans_cleaned):
        # Check for quintic
        prediction = np.mean(bscan_cleaned.scan_data[8, 16:48, :])
        assert np.isclose(prediction, targets[bscan_cleaned_idx], atol=1e-6).any(), (
            "Mean prediction deviates from target."
        )
