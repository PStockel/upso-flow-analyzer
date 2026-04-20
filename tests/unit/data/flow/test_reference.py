# The tests for the function
from os.path import join

import numpy as np
import polars as pl
import pytest

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import (
    get_separator_dataframe_in_timerange,
    interpolate_reference_data,
)
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage


@pytest.fixture
def local_storage(tmp_path):
    """
    Fixture to create a LocalDataStorage instance with a temporary 'base path'.
    """
    return LocalDataStorage(base_path=tmp_path)


@pytest.fixture
def mock_data_setup(local_storage):
    # Setup mock data for tests
    file1_path = join("data", "file1.csv")
    file2_path = join("data", "file2.csv")

    mock_csv1 = pl.DataFrame(
        {
            "unix_timestamp": [100.0, 101.0, 102.0, 103.0],
            "flowrate_m3/h": [10.0, 20.0, 30.0, 40.0],
            "segment": [1, 1, 1, 1],
        }
    ).write_csv()

    mock_csv2 = pl.DataFrame(
        {
            "unix_timestamp": [104.0, 105.0, 106.0],
            "flowrate_m3/h": [50.0, 60.0, 70.0],
            "segment": [1, 1, 1],
        }
    ).write_csv()

    file1 = DataFile(filepath=file1_path, storage=local_storage)
    file2 = DataFile(filepath=file2_path, storage=local_storage)

    local_storage.put(file1_path, mock_csv1.encode())
    local_storage.put(file2_path, mock_csv2.encode())

    return file1, file2


@pytest.mark.parametrize(
    "start_time, stop_time, expected_count, expected_timestamps, expected_flowrates, "
    "expected_source_file_path",
    [
        # Case 1: Standard time range in a single file
        (
            101.0,
            103.0,
            2,
            [101.0, 102.0],
            [20.0, 30.0],
            [join("data", "file1.csv"), join("data", "file1.csv")],
        ),
        # Case 2: Time range spanning multiple files
        (
            103.0,
            105.0,
            2,
            [103.0, 104.0],
            [40.0, 50.0],
            [join("data", "file1.csv"), join("data", "file2.csv")],
        ),
        # Note the bug! Source file is always file1
        # Case 3: Empty range (start and stop are the same)
        (102.0, 102.0, 0, [], [], None),
        # Case 4: No data in the time range
        (110.0, 120.0, 0, [], [], None),
        # Case 5: Time range includes all data
        (
            90.0,
            110.0,
            7,
            [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            [
                join("data", "file1.csv"),
                join("data", "file1.csv"),
                join("data", "file1.csv"),
                join("data", "file1.csv"),
                join("data", "file2.csv"),
                join("data", "file2.csv"),
                join("data", "file2.csv"),
            ],
        ),  # Note the bug again
        # Case 6: Time range at the beginning
        (100.0, 101.0, 1, [100.0], [10.0], [join("data", "file1.csv"), join("data", "file2.csv")]),
    ],
)
def test_get_separator_dataframe_in_timerange(
    mock_data_setup,
    start_time,
    stop_time,
    expected_count,
    expected_timestamps,
    expected_flowrates,
    expected_source_file_path,
):
    file1, file2 = mock_data_setup
    reference_files = [file1, file2]

    result = get_separator_dataframe_in_timerange(reference_files, start_time, stop_time)

    # Check the number of items returned
    assert len(result) == expected_count

    # If the list is not empty, check the details
    if expected_count > 0:
        # Check timestamps and flowrates
        actual_timestamps = result["unix_timestamp"].to_list()
        actual_flowrates = result["flowrate_m3/h"].to_list()

        assert actual_timestamps == expected_timestamps
        assert actual_flowrates == expected_flowrates


@pytest.fixture
def test_data(local_storage):
    file1 = DataFile(filepath=join("data", "file1.csv"), storage=local_storage)
    file2 = DataFile(filepath=join("data", "file2.csv"), storage=local_storage)

    return {
        "water": [
            FlowData(
                phase_name="water", timestamp=100.0, flowrate=10.0, segment=1, source_file=file1
            ),
            FlowData(
                phase_name="water", timestamp=110.0, flowrate=15.0, segment=1, source_file=file1
            ),
            FlowData(
                phase_name="water", timestamp=120.0, flowrate=20.0, segment=1, source_file=file1
            ),
        ],
        "oil": [
            FlowData(
                phase_name="oil", timestamp=102.0, flowrate=50.0, segment=1, source_file=file2
            ),
            FlowData(
                phase_name="oil", timestamp=112.0, flowrate=55.0, segment=1, source_file=file2
            ),
            FlowData(
                phase_name="oil", timestamp=122.0, flowrate=60.0, segment=1, source_file=file2
            ),
        ],
    }


@pytest.fixture
def single_phase_data(local_storage):
    file1 = DataFile(filepath=join("data", "file1.csv"), storage=local_storage)
    return {
        "gas": [
            FlowData(
                phase_name="gas", timestamp=100.0, segment=1, flowrate=10.0, source_file=file1
            ),
            FlowData(
                phase_name="gas", timestamp=105.0, segment=1, flowrate=15.0, source_file=file1
            ),
            FlowData(
                phase_name="gas", timestamp=110.0, segment=1, flowrate=20.0, source_file=file1
            ),
        ],
    }


@pytest.fixture
def non_overlapping_data(local_storage):
    file1 = DataFile(filepath=join("data", "file1.csv"), storage=local_storage)
    file2 = DataFile(filepath=join("data", "file2.csv"), storage=local_storage)
    return {
        "water": [
            FlowData(
                phase_name="water", timestamp=100.0, segment=1, flowrate=10.0, source_file=file1
            ),
            FlowData(
                phase_name="water", timestamp=110.0, segment=1, flowrate=20.0, source_file=file1
            ),
        ],
        "oil": [
            FlowData(
                phase_name="oil", timestamp=200.0, segment=1, flowrate=50.0, source_file=file2
            ),
            FlowData(
                phase_name="oil", timestamp=210.0, segment=1, flowrate=60.0, source_file=file2
            ),
        ],
        "gas": [
            FlowData(
                phase_name="gas", timestamp=300.0, segment=1, flowrate=100.0, source_file=file2
            ),
            FlowData(
                phase_name="gas", timestamp=310.0, segment=1, flowrate=110.0, source_file=file2
            ),
        ],
    }


@pytest.mark.parametrize(
    "input_data, separator_sampling_time, expected_timestamps, expected_flowrates_water, "
    "expected_flowrates_oil, expected_flowrates_gas",
    [
        (  # Standard overlapping case
            "test_data",
            5.0,
            np.array([102.0, 107.0, 112.0, 117.0]),
            np.array([11.0, 13.5, 16.0, 18.5]),
            np.array([50.0, 52.5, 55.0, 57.5]),
            None,  # No gas data for this case
        ),
        (  # Non-overlapping case
            "non_overlapping_data",
            5.0,
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([]),
        ),
        (  # Single-phase case
            "single_phase_data",
            2.0,
            np.array([100.0, 102.0, 104.0, 106.0, 108.0]),
            np.array([]),
            None,  # No oil data for this case
            np.array([10.0, 12.0, 14.0, 16.0, 18.0]),
        ),
        (  # Case to test the buggy time filtering explicitly
            "test_data",
            3.0,
            np.array([102.0, 108.0, 111.0, 114.0]),
            np.array([11.0, 14.0, 15.5, 17.0]),
            np.array([50.0, 53.0, 54.5, 56.0]),
            None,  # No gas data
        ),
    ],
)
def test_interpolate_reference_data(
    request,
    input_data,
    separator_sampling_time,
    expected_timestamps,
    expected_flowrates_water,
    expected_flowrates_oil,
    expected_flowrates_gas,
):
    # Use request.getfixturevalue to get the fixture by its name (string)
    data = request.getfixturevalue(input_data)
    result = interpolate_reference_data(data, separator_sampling_time)

    # Check for non-overlapping case
    if not expected_timestamps.size:
        assert result == {"water": [], "oil": [], "gas": []}
        return

    # Check the interpolated timestamps
    for phase, flowdata_list in result.items():
        actual_timestamps = np.array([d.timestamp for d in flowdata_list])
        assert np.allclose(actual_timestamps, expected_timestamps)

    # Check interpolated flowrates
    if "water" in result:
        actual_flowrates_water = np.array([d.flowrate for d in result["water"]])
        assert np.allclose(actual_flowrates_water, expected_flowrates_water)
    else:
        assert expected_flowrates_water is None or not expected_flowrates_water.size > 0

    if "oil" in result:
        actual_flowrates_oil = np.array([d.flowrate for d in result["oil"]])
        assert np.allclose(actual_flowrates_oil, expected_flowrates_oil)
    else:
        assert not expected_flowrates_oil

    if "gas" in result:
        actual_flowrates_gas = np.array([d.flowrate for d in result["gas"]])
        assert np.allclose(actual_flowrates_gas, expected_flowrates_gas)
    else:
        assert expected_flowrates_gas is None
