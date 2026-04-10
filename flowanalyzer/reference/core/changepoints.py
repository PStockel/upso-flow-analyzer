"""Functions to detect change points in data."""

import numpy as np
import ruptures as rpt


def cluster_changepoints_by_time(
    change_points: list[int], cluster_delta: int = 3600, min_cluster_size: int = 2
) -> list[int]:
    """
    Cluster change points that are within a certain time delta.
    Args:
        change_points (list[int]): List of change point timestamps.
        cluster_delta (int): Time delta (in seconds) to cluster change points.
        min_cluster_size (int): Minimum number of change points to form a cluster.
    Returns:
        list[int]: List of clustered change point timestamps.
    """
    if len(change_points) == 0:
        return []

    clustered_change_points = []
    cluster_start = change_points[0]
    cluster_size = 1
    for t in change_points[1:]:
        if t - cluster_start < cluster_delta:
            cluster_size += 1
            continue
        elif cluster_size >= min_cluster_size:
            clustered_change_points.append(cluster_start)
            cluster_start = t
            cluster_size = 1
        else:
            cluster_start = t
            cluster_size = 1

    if cluster_size >= min_cluster_size:
        clustered_change_points.append(cluster_start)
    return clustered_change_points


def detect_change_points(
    timestamps_list: list[np.ndarray],
    signal_list: list[np.ndarray],
    timestamp_maxdiff_threshold=6 * 3600,
    timestamp_cluster_threshold=3600,
) -> np.ndarray:
    """
    Detect change points based on time gaps and signal changes.
    Args:
        timestamps_list (list[np.ndarray]): List of arrays with timestamps.
        signal_list (list[np.ndarray]): List of arrays with signal values corresponding to the
            timestamps.
        timestamp_maxdiff_threshold (int): Maximum time difference (in seconds) to consider a gap
            as a change point.
        timestamp_cluster_threshold (int): Time threshold (in seconds) to cluster detected change
            points.
    Returns:
        np.ndarray: Array of detected change point timestamps.
    """
    change_points = []

    for phase_reference_timestamps, phase_reference_array in zip(timestamps_list, signal_list):
        algo = rpt.Pelt(model="rbf").fit(phase_reference_array)
        signal_change_points_idx = np.array(algo.predict(pen=3)) - 1
        time_change_points_idx = np.where(
            np.diff(phase_reference_timestamps, prepend=0) > timestamp_maxdiff_threshold
        )[0]
        phase_change_point_idx = np.sort(
            np.unique(np.concatenate((signal_change_points_idx, time_change_points_idx)))
        )
        change_point_timestamps = phase_reference_timestamps[phase_change_point_idx]
        phase_change_point_idx = phase_change_point_idx[
            np.where(np.diff(change_point_timestamps, prepend=0) > timestamp_maxdiff_threshold)[0]
        ]
        if 0 not in phase_change_point_idx:
            phase_change_point_idx = np.insert(phase_change_point_idx, 0, 0)

        change_points.extend(phase_reference_timestamps[phase_change_point_idx])
    change_points = np.sort(change_points)
    change_points = cluster_changepoints_by_time(
        change_points, cluster_delta=timestamp_cluster_threshold, min_cluster_size=2
    )
    return np.array(change_points)
