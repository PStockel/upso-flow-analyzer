"""Tests for loading module."""

import logging
from unittest.mock import Mock

from flowanalyzer.autocalibration.core.loading import filter_embedding_files_with_references
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.file import EmatSensorDataFile


def create_mock_embedding_file(unix_timestamp: float, filename: str = "test.hdf5") -> Mock:
    """Create a mock EmatSensorDataFile for testing.

    Args:
        unix_timestamp: Unix timestamp for the file.
        filename: Filename for the mock file.

    Returns:
        Mock EmatSensorDataFile object.
    """
    mock_file = Mock(spec=EmatSensorDataFile)
    mock_file.unix_timestamp = unix_timestamp
    mock_file.filename = filename
    return mock_file


def create_flow_data(timestamp: float, phase: str = "water") -> FlowData:
    """Create a FlowData object for testing.

    Args:
        timestamp: Unix timestamp for the flow data.
        phase: Phase name (gas, water, oil, or liquid).

    Returns:
        FlowData object.
    """
    return FlowData(
        phase_name=phase,
        timestamp=timestamp,
        flowrate=100.0,
    )


def test_filter_embedding_files_with_references_within_threshold():
    """Test filtering when embedding files are within time threshold of references."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
        create_mock_embedding_file(3000.0),
    ]

    flow_data = {
        "water": [
            create_flow_data(1050.0),  # Within 20 min of first embedding
            create_flow_data(2100.0),  # Within 20 min of second embedding
        ]
    }

    time_threshold_seconds = 20 * 60  # 20 minutes

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    # All 3 embeddings are within threshold:
    # 1000 is 50s from 1050, 2000 is 100s from 2100, 3000 is 900s from 2100
    assert len(result) == 3
    assert result[0].unix_timestamp == 1000.0
    assert result[1].unix_timestamp == 2000.0
    assert result[2].unix_timestamp == 3000.0


def test_filter_embedding_files_with_references_outside_threshold():
    """Test that embedding files outside threshold are excluded."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(5000.0),  # Far from any reference
    ]

    flow_data = {
        "water": [
            create_flow_data(1050.0),  # Within threshold of first embedding only
        ]
    }

    time_threshold_seconds = 20 * 60  # 20 minutes

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    assert len(result) == 1
    assert result[0].unix_timestamp == 1000.0


def test_filter_embedding_files_with_references_empty_flow_data():
    """Test handling of empty reference data."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
    ]

    flow_data = {}  # Empty flow data

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
    )

    # Assert
    assert len(result) == 0


def test_filter_embedding_files_with_references_exactly_at_threshold():
    """Test boundary condition where embedding is exactly at threshold distance."""
    # Arrange
    time_threshold_seconds = 1200  # 20 minutes
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(3000.0),
    ]

    flow_data = {
        "water": [
            create_flow_data(2200.0),  # Exactly 1200 seconds from first, 800 from second
        ]
    }

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    # Both embeddings are within threshold (1000: 1200s, 3000: 800s)
    assert len(result) == 2
    assert result[0].unix_timestamp == 1000.0
    assert result[1].unix_timestamp == 3000.0


def test_filter_embedding_files_with_references_multiphase():
    """Test filtering with multiple phases in flow data."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
        create_mock_embedding_file(3000.0),
        create_mock_embedding_file(10000.0),
    ]

    flow_data = {
        "water": [create_flow_data(1100.0, "water")],
        "gas": [create_flow_data(2050.0, "gas")],
        "oil": [create_flow_data(3200.0, "oil")],
    }

    time_threshold_seconds = 20 * 60

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    assert len(result) == 3
    assert result[0].unix_timestamp == 1000.0
    assert result[1].unix_timestamp == 2000.0
    assert result[2].unix_timestamp == 3000.0


def test_filter_embedding_files_with_references_multiple_references_per_phase():
    """Test filtering when phases have multiple reference points."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
        create_mock_embedding_file(5000.0),
    ]

    flow_data = {
        "water": [
            create_flow_data(1050.0),
            create_flow_data(1100.0),
            create_flow_data(1150.0),
        ],
        "gas": [
            create_flow_data(2050.0),
            create_flow_data(2100.0),
        ],
    }

    time_threshold_seconds = 20 * 60

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    assert len(result) == 2
    assert result[0].unix_timestamp == 1000.0
    assert result[1].unix_timestamp == 2000.0


def test_filter_embedding_files_with_references_unsorted_embedding_files():
    """Test that function works correctly even with unsorted embedding files."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(3000.0),
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
    ]

    flow_data = {
        "water": [
            create_flow_data(1050.0),
            create_flow_data(3100.0),
        ]
    }

    time_threshold_seconds = 20 * 60

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    # All 3 embeddings are within threshold of at least one reference
    assert len(result) == 3
    # Results should maintain original order
    assert result[0].unix_timestamp == 3000.0
    assert result[1].unix_timestamp == 1000.0
    assert result[2].unix_timestamp == 2000.0


def test_filter_embedding_files_with_references_edge_case_single_file():
    """Test with a single embedding file."""
    # Arrange
    embedding_files = [create_mock_embedding_file(1000.0)]

    flow_data = {
        "water": [create_flow_data(1100.0)],
    }

    time_threshold_seconds = 20 * 60

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    assert len(result) == 1
    assert result[0].unix_timestamp == 1000.0


def test_filter_embedding_files_with_references_edge_case_single_reference():
    """Test with a single reference point."""
    # Arrange
    embedding_files = [
        create_mock_embedding_file(1000.0),
        create_mock_embedding_file(2000.0),
        create_mock_embedding_file(10000.0),
    ]

    flow_data = {
        "water": [create_flow_data(1500.0)],
    }

    time_threshold_seconds = 20 * 60

    # Act
    result = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=time_threshold_seconds,
    )

    # Assert
    assert len(result) == 2
    assert result[0].unix_timestamp == 1000.0
    assert result[1].unix_timestamp == 2000.0


def test_filter_embedding_files_with_references_with_logger(caplog):
    """Test that logger warning is emitted when no reference data is found."""

    logger = logging.getLogger(__name__)

    embedding_files = [
        create_mock_embedding_file(1000.0),
    ]

    flow_data = {}  # Empty flow data

    # Act
    with caplog.at_level(logging.WARNING):
        result = filter_embedding_files_with_references(
            embedding_files=embedding_files,
            flow_data=flow_data,
            logger=logger,
        )

    # Assert
    assert len(result) == 0
    assert "No reference data found" in caplog.text
