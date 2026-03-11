"""Tests for reference_filtering module."""

import numpy as np
import pytest

from flowanalyzer.autocalibration.core.reference_filtering import (
    detect_median_outliers_in_segments,
    detect_temporal_outliers,
    remove_outliers_from_reference,
)
from flowanalyzer.data.flow.flowdata import FlowData


def test_detect_median_outliers_in_segments_no_outliers():
    """
    Test detect_median_outliers_in_segments with no outliers present.
    """
    # Use consistent values within each segment to avoid false positives
    signal = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0])
    segment_ids = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    mad_threshold = 3.0

    outliers = detect_median_outliers_in_segments(signal, segment_ids, mad_threshold)

    assert outliers.shape == signal.shape
    # With identical values, MAD is 0, so no outliers should be detected
    assert not np.any(outliers)


def test_detect_median_outliers_in_segments_with_outliers():
    """
    Test detect_median_outliers_in_segments with clear outliers.
    """
    signal = np.array([10, 11, 10, 100, 10, 20, 21, 20, 200, 20])
    segment_ids = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    mad_threshold = 3.0

    outliers = detect_median_outliers_in_segments(signal, segment_ids, mad_threshold)

    assert outliers.shape == signal.shape
    assert outliers[3]  # Index 3 (value 100) should be an outlier
    assert outliers[8]  # Index 8 (value 200) should be an outlier
    assert not outliers[0]  # Normal values should not be outliers
    assert not outliers[5]


def test_detect_median_outliers_in_segments_single_segment():
    """
    Test with only one segment.
    """
    signal = np.array([10, 11, 10, 50, 10, 11])
    segment_ids = np.array([1, 1, 1, 1, 1, 1])
    mad_threshold = 3.0

    outliers = detect_median_outliers_in_segments(signal, segment_ids, mad_threshold)

    assert outliers.shape == signal.shape
    assert outliers[3]  # Value 50 is an outlier
    assert not outliers[0]


def test_detect_median_outliers_in_segments_threshold_sensitivity():
    """
    Test that threshold affects outlier detection.
    """
    signal = np.array([10, 11, 10, 15, 10])
    segment_ids = np.array([1, 1, 1, 1, 1])

    # With strict threshold
    outliers_strict = detect_median_outliers_in_segments(signal, segment_ids, mad_threshold=1.0)

    # With lenient threshold
    outliers_lenient = detect_median_outliers_in_segments(signal, segment_ids, mad_threshold=10.0)

    assert np.sum(outliers_strict) >= np.sum(outliers_lenient)


def test_detect_temporal_outliers_no_outliers():
    """
    Test detect_temporal_outliers with evenly spaced timestamps.
    """
    time = np.array([0, 60, 120, 180, 240, 300])
    threshold = 120

    outliers = detect_temporal_outliers(time, threshold)

    assert not np.any(outliers)  # No outliers expected


def test_detect_temporal_outliers_with_gap():
    """
    Test detect_temporal_outliers with isolated timestamp.
    """
    time = np.array([0, 60, 120, 500, 900, 960, 1020])
    threshold = 200

    outliers = detect_temporal_outliers(time, threshold)

    assert outliers[3]  # Index 3 (time=500) is isolated


def test_detect_temporal_outliers_first_last():
    """
    Test detect_temporal_outliers for first and last elements.
    """
    time = np.array([0, 500, 560, 1200])
    threshold = 200

    outliers = detect_temporal_outliers(time, threshold)

    assert outliers[0]  # First element is isolated
    assert not outliers[1]  # Second element is not isolated
    assert outliers[-1]  # Last element is isolated


def test_detect_temporal_outliers_all_isolated():
    """
    Test with all points isolated.
    """
    time = np.array([0, 1000, 2000, 3000])
    threshold = 500

    outliers = detect_temporal_outliers(time, threshold)

    assert np.all(outliers)  # All points are isolated


def test_remove_outliers_from_reference_no_outliers():
    """
    Test remove_outliers_from_reference with clean data.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=60, flowrate=105, segment=1),
        FlowData(phase_name="oil", timestamp=120, flowrate=95, segment=1),
        FlowData(phase_name="oil", timestamp=180, flowrate=100, segment=1),
    ]

    result = remove_outliers_from_reference(
        flowdata_list=flowdata_list,
        max_time_diff=120,
        mad_outlier_threshold=3.0,
        logger=None,
    )

    assert len(result) == 4  # All data should remain


def test_remove_outliers_from_reference_with_flowrate_outlier():
    """
    Test remove_outliers_from_reference with flowrate outlier.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=60, flowrate=105, segment=1),
        FlowData(phase_name="oil", timestamp=120, flowrate=500, segment=1),  # Outlier
        FlowData(phase_name="oil", timestamp=180, flowrate=100, segment=1),
    ]

    result = remove_outliers_from_reference(
        flowdata_list=flowdata_list,
        max_time_diff=120,
        mad_outlier_threshold=3.0,
        logger=None,
    )

    assert len(result) == 3  # One outlier should be removed
    assert all(fd.flowrate < 200 for fd in result)


def test_remove_outliers_from_reference_with_temporal_outlier():
    """
    Test remove_outliers_from_reference with temporal outlier.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=60, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=120, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=600, flowrate=100, segment=1),  # Temporal outlier
        FlowData(phase_name="oil", timestamp=1200, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=1260, flowrate=100, segment=1),
    ]

    result = remove_outliers_from_reference(
        flowdata_list=flowdata_list,
        max_time_diff=200,
        mad_outlier_threshold=3.0,
        logger=None,
    )

    # Temporal outlier at index 3 should be removed
    assert len(result) < len(flowdata_list)
    # Check that timestamps are not isolated
    result_timestamps = [fd.timestamp for fd in result]
    for i in range(len(result_timestamps)):
        if i > 0:
            time_diff_prev = result_timestamps[i] - result_timestamps[i - 1]
            if i < len(result_timestamps) - 1:
                time_diff_next = result_timestamps[i + 1] - result_timestamps[i]
                # At least one neighbor should be within threshold
                assert time_diff_prev <= 200 or time_diff_next <= 200


def test_remove_outliers_from_reference_no_segments():
    """
    Test that function handles missing segment IDs gracefully.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=None),
        FlowData(phase_name="oil", timestamp=60, flowrate=105, segment=None),
    ]

    result = remove_outliers_from_reference(
        flowdata_list=flowdata_list,
        max_time_diff=120,
        mad_outlier_threshold=3.0,
        logger=None,
    )

    # Should return original list when segments are not assigned
    assert len(result) == 2


def test_remove_outliers_from_reference_invalid_time_diff():
    """
    Test that function raises error when max_time_diff is too small.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=60, flowrate=105, segment=1),
        FlowData(phase_name="oil", timestamp=120, flowrate=95, segment=1),
    ]

    with pytest.raises(ValueError, match=r"max_time_diff.*too low"):
        remove_outliers_from_reference(
            flowdata_list=flowdata_list,
            max_time_diff=10,  # Too small
            mad_outlier_threshold=3.0,
            logger=None,
        )


def test_remove_outliers_from_reference_multiple_segments():
    """
    Test with multiple segments to ensure outlier detection is segment-wise.
    """
    flowdata_list = [
        FlowData(phase_name="oil", timestamp=0, flowrate=100, segment=1),
        FlowData(phase_name="oil", timestamp=60, flowrate=105, segment=1),
        FlowData(phase_name="oil", timestamp=120, flowrate=500, segment=1),  # Outlier in seg 1
        FlowData(phase_name="oil", timestamp=180, flowrate=200, segment=2),
        FlowData(phase_name="oil", timestamp=240, flowrate=205, segment=2),
        FlowData(phase_name="oil", timestamp=300, flowrate=195, segment=2),
    ]

    result = remove_outliers_from_reference(
        flowdata_list=flowdata_list,
        max_time_diff=120,
        mad_outlier_threshold=3.0,
        logger=None,
    )

    assert len(result) == 5  # One outlier should be removed
    # Check that the outlier from segment 1 was removed
    segment_1_flowrates = [fd.flowrate for fd in result if fd.segment == 1]
    assert all(fr < 200 for fr in segment_1_flowrates)
