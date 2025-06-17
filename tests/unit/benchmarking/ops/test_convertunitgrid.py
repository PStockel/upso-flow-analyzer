import time

import pandas as pd
import pytest

from flowanalyzer.benchmarking.configs import ConvertToUnitGridConfig
from flowanalyzer.benchmarking.ops.convertunitgrid import (
    convert_to_unit_grid_interpolation,
    get_timestamp_col,
)


@pytest.fixture
def sample_ground_truths():
    """
    Creates a sample ground truth DataFrame for testing.
    """
    data = {
        "Timestamp": [
            time.mktime(pd.to_datetime("2024-01-01 00:02:00").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:07:00").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:12:00").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:17:00").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:22:00").timetuple()),
        ],
        "Phase1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "Phase2": [5.0, 6.0, 7.0, 8.0, 9.0],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_predictions():
    """
    Creates a sample predictions DataFrame for testing.
    """
    data = {
        "Timestamp": [
            time.mktime(pd.to_datetime("2024-01-01 00:02:30").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:07:30").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:12:30").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:17:30").timetuple()),
            time.mktime(pd.to_datetime("2024-01-01 00:22:30").timetuple()),
        ],
        "Phase1": [1.1, 2.1, 3.1, 4.1, 5.1],
        "Phase2": [5.1, 6.1, 7.1, 8.1, 9.1],
    }
    return pd.DataFrame(data)


def test_get_timestamp_col(sample_ground_truths):
    """
    Tests the get_timestamp_col function.
    """
    columns = sample_ground_truths.columns
    timestamp_col = get_timestamp_col(columns)

    # Assert that the function returns the correct timestamp column name
    assert timestamp_col == "Timestamp"


def test_get_timestamp_col_multiple_timestamp_columns(sample_ground_truths):
    """
    Tests the get_timestamp_col function when multiple timestamp columns are present.
    """
    sample_ground_truths["time"] = sample_ground_truths["Timestamp"]
    columns = sample_ground_truths.columns

    # Assert that the function raises a ValueError
    with pytest.raises(ValueError, match="Multiple timestamp columns found"):
        get_timestamp_col(columns)


def test_get_timestamp_col_no_timestamp_column(sample_ground_truths):
    """
    Tests the get_timestamp_col function when no timestamp column is present.
    """
    sample_ground_truths.rename(columns={"Timestamp": "default"}, inplace=True)
    columns = sample_ground_truths.columns

    # Assert that the function raises a ValueError
    with pytest.raises(ValueError, match="No timestamp column found"):
        get_timestamp_col(columns)


def test_convert_to_unit_grid_interpolation(sample_ground_truths, sample_predictions):
    """
    Tests the convert_to_unit_grid_interpolation function.
    """
    config = ConvertToUnitGridConfig()
    ground_truths_integrated, predictions_integrated = convert_to_unit_grid_interpolation(
        config_obj=config, ground_truths=sample_ground_truths, predictions=sample_predictions
    )

    # Assert that the function returns two DataFrames
    assert isinstance(ground_truths_integrated, pd.DataFrame)
    assert isinstance(predictions_integrated, pd.DataFrame)

    # Assert that the predictions DataFrame has the same number of rows as the ground truths
    # DataFrame
    assert len(predictions_integrated) == len(ground_truths_integrated)
    assert not predictions_integrated.isnull().values.any()


def test_convert_to_unit_grid_interpolation_time_mismatch(sample_ground_truths, sample_predictions):
    """
    Tests the convert_to_unit_grid_interpolation function when the time ranges of the ground truths
    and predictions do not match.
    """
    # Modify the time ranges of the ground truths and predictions to create a mismatch
    sample_ground_truths["Timestamp"] = [
        time.mktime(pd.to_datetime("2024-01-01 00:10:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:20:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:30:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:40:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:50:00").timetuple()),
    ]
    sample_predictions["Timestamp"] = [
        time.mktime(pd.to_datetime("2024-01-01 00:00:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:05:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:10:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:15:00").timetuple()),
        time.mktime(pd.to_datetime("2024-01-01 00:20:00").timetuple()),
    ]
    config = ConvertToUnitGridConfig()

    # Assert that the function raises an Exception
    with pytest.raises(Exception, match="Mismatch of time range"):
        convert_to_unit_grid_interpolation(
            config_obj=config, ground_truths=sample_ground_truths, predictions=sample_predictions
        )


def test_convert_to_unit_grid_interpolation_different_interpolation_kind(
    sample_ground_truths, sample_predictions
):
    """
    Tests the convert_to_unit_grid_interpolation function with different interpolation kinds.
    """
    config = ConvertToUnitGridConfig(kind="linear")
    ground_truths_integrated, predictions_integrated = convert_to_unit_grid_interpolation(
        config_obj=config, ground_truths=sample_ground_truths, predictions=sample_predictions
    )

    # Assert that the function returns two DataFrames
    assert isinstance(ground_truths_integrated, pd.DataFrame)
    assert isinstance(predictions_integrated, pd.DataFrame)

    # Assert that the predictions DataFrame has the same number of rows as the ground truths
    # DataFrame
    assert len(predictions_integrated) == len(ground_truths_integrated)

    assert not predictions_integrated.isnull().values.any()
