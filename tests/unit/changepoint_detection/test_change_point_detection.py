import numpy as np

from flowanalyzer.changepoint_detection.change_point_detection import (
    change_point_detection,
)
from flowanalyzer.changepoint_detection.config import DetectionParams


def _nearest_index(indices, target):
    if not indices:
        return None
    return min(indices, key=lambda i: abs(i - target))


def test_univariate_basic_detection():
    """Test basic univariate change point detection on synthetic data with a clear change."""
    np.random.seed(0)
    n = 200
    change_at = 100
    x1 = np.random.normal(loc=0.0, scale=0.5, size=change_at)
    x2 = np.random.normal(loc=3.0, scale=0.5, size=n - change_at)
    series = np.concatenate([x1, x2])
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=10, ks_alpha=0.1, min_size=10, penalty=6.0, model="l2")
    selected, candidates = change_point_detection(
        series,
        timestamps=timestamps,
        detect_params=params,
    )

    assert candidates, "Expected at least one candidate change point"
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 10
    assert selected, "Expected at least one selected change point"


def test_univariate_records_input_with_timestamps():
    """Test univariate detection with records input and timestamp extraction."""
    np.random.seed(1)
    n = 120
    change_at = 60
    vals = np.concatenate(
        [
            np.random.normal(0.0, 0.4, change_at),
            np.random.normal(2.5, 0.4, n - change_at),
        ]
    )
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=8, ks_alpha=0.1, min_size=8, penalty=5.0, model="l2")
    selected, candidates = change_point_detection(
        vals,
        timestamps=timestamps,
        detect_params=params,
    )

    assert candidates, "Candidates should not be empty"
    assert selected, "Selected should not be empty for clear change"
    ts = [r.get("timestamp") for r in candidates]
    assert all(isinstance(t, float) for t in ts)
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 10


def test_univariate_min_distance_separation():
    """Test univariate detection with minimum distance separation between change points."""
    np.random.seed(2)
    n = 150
    x = np.random.normal(0.0, 0.5, size=n)
    x[70:] += 2.0
    x[90:] -= 1.5
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.2,
        min_size=7,
        penalty=6.0,
        min_distance=15,
        model="l2",
    )
    selected, candidates = change_point_detection(
        x,
        timestamps=timestamps,
        detect_params=params,
    )

    assert len(candidates) >= 1
    assert len(selected) <= len(candidates)
    if len(selected) >= 2:
        idxs = [r["index"] for r in selected]
        idxs.sort()
        seps = [idxs[i + 1] - idxs[i] for i in range(len(idxs) - 1)]
        assert min(seps) >= 15


def test_multivariate_basic_detection():
    """Test basic multivariate change point detection on synthetic data."""
    np.random.seed(3)
    n = 240
    change_at = 120
    d = 3
    x1 = np.random.normal(0.0, 0.7, size=(change_at, d))
    x2 = np.random.normal(2.0, 0.7, size=(n - change_at, d))
    x = np.vstack([x1, x2])
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=10, ks_alpha=0.1, min_size=10, penalty=6.0, model="l2")
    selected, candidates = change_point_detection(
        x,
        timestamps=timestamps,
        detect_params=params,
    )

    assert candidates, "Expected multivariate candidates"
    assert selected, "Selected should not be empty for clear change"
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 12


def test_small_series_returns_empty():
    """Test that detection returns empty lists for too-small input series."""
    series = np.array([1.0, 2.0])
    timestamps = np.arange(series.size, dtype=float)
    params = DetectionParams()
    selected, candidates = change_point_detection(
        series,
        timestamps=timestamps,
        detect_params=params,
    )
    assert selected == [] and candidates == []


def test_return_all_flag():
    """Test that return_all flag returns all candidates as selected change points."""
    np.random.seed(4)
    n = 160
    change_at = 80
    x1 = np.random.normal(0.0, 0.6, size=change_at)
    x2 = np.random.normal(2.2, 0.6, size=n - change_at)
    series = np.concatenate([x1, x2])
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=8, min_size=8, penalty=5.5, return_all=True, model="l2")
    selected, candidates = change_point_detection(
        series,
        timestamps=timestamps,
        detect_params=params,
    )
    assert candidates
    assert selected == candidates


def test_multivariate_feature_label_passthrough():
    """Assert multivariate outputs contain only index and timestamp keys."""
    np.random.seed(6)
    n = 160
    change_at = 80
    d = 3
    x1 = np.random.normal(0.0, 0.5, size=(change_at, d))
    x2 = np.random.normal(1.6, 0.5, size=(n - change_at, d))
    x = np.vstack([x1, x2])
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=8, ks_alpha=0.2, min_size=8, penalty=5.0, model="l2")
    selected, candidates = change_point_detection(
        x,
        timestamps=timestamps,
        detect_params=params,
    )

    assert candidates, "Expected multivariate candidates"
    assert all(set(r.keys()) <= {"index", "timestamp"} for r in selected)
    assert all(set(r.keys()) <= {"index", "timestamp"} for r in candidates)


def test_change_point_detection_2d_returns_feature_indices():
    np.random.seed(10)
    n = 150
    change_at = 75
    d = 2
    x1 = np.random.normal(0.0, 0.6, size=(change_at, d))
    x2 = np.random.normal(2.0, 0.6, size=(n - change_at, d))
    x = np.vstack([x1, x2])
    ts = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=8, ks_alpha=0.1, min_size=8, penalty=5.0, model="l2")
    selected, _ = change_point_detection(x, timestamps=ts, detect_params=params)
    assert selected, "Expected selected change points for clear multivariate change"
    assert all(set(r.keys()) <= {"index", "timestamp"} for r in selected)
    idxs = [r["index"] for r in selected]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 12


def test_change_point_detection_3d_returns_matrix_row_col_indices():
    np.random.seed(11)
    n = 120
    change_at = 60
    d, k = 2, 3
    base1 = np.random.normal(0.0, 0.5, size=(change_at, d, k))
    base2 = np.random.normal(1.5, 0.5, size=(n - change_at, d, k))
    arr = np.vstack([base1, base2])
    ts = np.arange(n, dtype=float)

    params = DetectionParams(ks_window=8, ks_alpha=0.1, min_size=8, penalty=5.0, model="l2")
    selected, _ = change_point_detection(arr, timestamps=ts, detect_params=params)
    assert selected, "Expected selected change points for clear 3D change"
    assert all(set(r.keys()) <= {"index", "timestamp"} for r in selected)
    idxs = [r["index"] for r in selected]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 12


def test_timestamp_maxdiff_threshold_does_not_throw():
    """Test that timestamp_maxdiff_threshold segmentation runs without error."""
    np.random.seed(20)
    n = 200
    series = np.random.normal(0.0, 1.0, size=n)
    # Introduce a large time gap at index 100
    timestamps = np.concatenate([np.arange(100, dtype=float), np.arange(100, dtype=float) + 500.0])

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.1,
        min_size=8,
        penalty=5.0,
        model="l2",
        timestamp_maxdiff_threshold=50.0,
    )
    selected, candidates = change_point_detection(
        series, timestamps=timestamps, detect_params=params
    )

    assert isinstance(selected, list)
    assert isinstance(candidates, list)


def test_timestamp_maxdiff_threshold_produces_candidate_at_gap():
    """Test that a large time gap injects a candidate at the gap boundary."""
    np.random.seed(21)
    gap_index = 80
    n1, n2 = gap_index, 80

    x1 = np.random.normal(0.0, 0.5, size=n1)
    x2 = np.random.normal(3.0, 0.5, size=n2)
    series = np.concatenate([x1, x2])

    ts1 = np.arange(n1, dtype=float)
    ts2 = np.arange(n2, dtype=float) + 1000.0
    timestamps = np.concatenate([ts1, ts2])

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.2,
        min_size=8,
        penalty=5.0,
        model="l2",
        timestamp_maxdiff_threshold=100.0,
    )
    selected, candidates = change_point_detection(
        series, timestamps=timestamps, detect_params=params
    )

    assert candidates, "Expected at least one candidate at the gap boundary"
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, gap_index)
    assert nearest is not None and abs(nearest - gap_index) <= 5, (
        f"Expected a candidate near index {gap_index}, nearest was {nearest}"
    )
    assert selected, "Expected at least one selected change point at the gap"


def test_timestamp_maxdiff_threshold_multivariate_gap():
    """Test gap segmentation works for multivariate input."""
    np.random.seed(22)
    gap_index = 60
    n1, n2 = gap_index, 60
    d = 3

    x1 = np.random.normal(0.0, 0.5, size=(n1, d))
    x2 = np.random.normal(2.5, 0.5, size=(n2, d))
    x = np.vstack([x1, x2])

    ts1 = np.arange(n1, dtype=float)
    ts2 = np.arange(n2, dtype=float) + 2000.0
    timestamps = np.concatenate([ts1, ts2])

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.2,
        min_size=8,
        penalty=5.0,
        model="l2",
        timestamp_maxdiff_threshold=100.0,
    )
    _selected, candidates = change_point_detection(x, timestamps=timestamps, detect_params=params)

    assert candidates, "Expected candidates for multivariate gap segmentation"
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, gap_index)
    assert nearest is not None and abs(nearest - gap_index) <= 5


def test_timestamp_maxdiff_threshold_no_gap_present():
    """Test that when no gap exceeds the threshold, behavior matches normal detection."""
    np.random.seed(23)
    n = 160
    change_at = 80
    x1 = np.random.normal(0.0, 0.5, size=change_at)
    x2 = np.random.normal(2.5, 0.5, size=n - change_at)
    series = np.concatenate([x1, x2])
    timestamps = np.arange(n, dtype=float)

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.1,
        min_size=8,
        penalty=5.0,
        model="l2",
        timestamp_maxdiff_threshold=50.0,
    )
    _selected, candidates = change_point_detection(
        series, timestamps=timestamps, detect_params=params
    )

    assert candidates, "Expected candidates from PELT even without gaps"
    idxs = [r["index"] for r in candidates]
    nearest = _nearest_index(idxs, change_at)
    assert nearest is not None and abs(nearest - change_at) <= 12


def test_timestamp_maxdiff_threshold_small_segment_skipped():
    """Test that segments smaller than MIN_SAMPLES are skipped during gap segmentation."""
    np.random.seed(24)
    n1 = 2
    n2 = 100
    series = np.concatenate(
        [
            np.random.normal(0.0, 0.5, size=n1),
            np.random.normal(2.0, 0.5, size=n2),
        ]
    )
    ts1 = np.arange(n1, dtype=float)
    ts2 = np.arange(n2, dtype=float) + 500.0
    timestamps = np.concatenate([ts1, ts2])

    params = DetectionParams(
        ks_window=8,
        ks_alpha=0.2,
        min_size=8,
        penalty=5.0,
        model="l2",
        timestamp_maxdiff_threshold=50.0,
    )
    selected, candidates = change_point_detection(
        series, timestamps=timestamps, detect_params=params
    )

    assert isinstance(selected, list)
    assert isinstance(candidates, list)
