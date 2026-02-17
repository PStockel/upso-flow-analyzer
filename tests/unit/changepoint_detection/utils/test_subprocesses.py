import numpy as np

from flowanalyzer.changepoint_detection.utils.subprocesses import (
    _adjust_params_for_small_samples,
    _ensure_timestamps_array,
    _format_results,
    _normalize_samples,
    _zscore_1d,
    _zscore_along_time,
    _zscore_columns,
)


def test_zscore_1d_constant_fallback():
    """Test z-score normalization fallback for constant arrays."""
    x = np.ones(10)
    z = _zscore_1d(x)
    assert z.shape == x.shape
    assert np.allclose(z, 0.0)


def test_zscore_columns_with_constant_column():
    """Test z-score normalization for columns with constant values."""
    x = np.column_stack([np.arange(10, dtype=float), np.ones(10)])
    z = _zscore_columns(x)
    assert z.shape == x.shape
    assert abs(z[:, 0].mean()) < 1e-8
    assert abs(z[:, 1].mean()) < 1e-8


def test_ensure_timestamps_array_validates_and_reshapes():
    """Ensure timestamps are required and reshaped to 1D float array."""
    try:
        _ensure_timestamps_array(None)
        assert False, "Expected ValueError when timestamps are None"
    except ValueError:
        pass

    # From list
    ts_list = [1, 2, 3]
    arr = _ensure_timestamps_array(ts_list)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == float
    assert arr.ndim == 1
    assert np.allclose(arr, np.array([1.0, 2.0, 3.0]))

    # From column vector
    ts_col = np.array([[1.0], [2.0], [3.0]])
    arr2 = _ensure_timestamps_array(ts_col)
    assert arr2.ndim == 1
    assert np.allclose(arr2, np.array([1.0, 2.0, 3.0]))


def test_zscore_along_time_matches_1d_behavior():
    """For 1D input, along-time z-score should match _zscore_1d."""
    x = np.linspace(0.0, 9.0, 10)
    z1 = _zscore_1d(x)
    z2 = _zscore_along_time(x)
    assert z2.shape == x.shape
    assert np.allclose(z1, z2)
    assert abs(z2.mean()) < 1e-8
    assert abs(z2.std() - 1.0) < 1e-6


def test_zscore_along_time_2d_with_constant_column():
    """Z-score along time for 2D arrays with a constant column uses fallback."""
    n = 20
    x = np.column_stack(
        [
            np.arange(n, dtype=float),
            np.ones(n, dtype=float),
        ]
    )
    z = _zscore_along_time(x)
    assert z.shape == x.shape
    # First column should be standardized
    assert abs(z[:, 0].mean()) < 1e-8
    assert abs(z[:, 0].std() - 1.0) < 1e-6
    # Constant column should become zeros (fallback sd=1 and x-mu=0)
    assert np.allclose(z[:, 1], 0.0)


def test_zscore_along_time_3d_basic():
    """Z-score along axis=0 for 3D arrays results in zero mean features."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(15, 3, 2))
    # Make one feature constant across time to trigger fallback
    x[:, 0, 1] = 5.0
    z = _zscore_along_time(x)
    assert z.shape == x.shape
    # Means across time axis should be ~0 for all features
    means = z.mean(axis=0)
    assert np.all(np.abs(means) < 1e-7)
    # Constant feature should be exactly zero after normalization
    assert np.allclose(z[:, 0, 1], 0.0)


def test_normalize_samples_empty_array():
    """Test _normalize_samples returns None for empty input."""
    samples = np.array([])
    result = _normalize_samples(samples)
    assert result is None


def test_normalize_samples_1d():
    """Test _normalize_samples with 1D input reshapes and normalizes."""
    samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = _normalize_samples(samples)
    assert result is not None
    assert result.shape == (5, 1)
    # Should be z-scored
    assert abs(result.mean()) < 1e-8
    assert abs(result.std() - 1.0) < 1e-6


def test_normalize_samples_2d():
    """Test _normalize_samples with 2D input normalizes along time axis."""
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=10.0, scale=2.0, size=(20, 3))
    result = _normalize_samples(samples)
    assert result is not None
    assert result.shape == (20, 3)
    # Each column should have approximately zero mean
    means = result.mean(axis=0)
    assert np.all(np.abs(means) < 1e-7)


def test_normalize_samples_2d_with_constant_column():
    """Test _normalize_samples handles constant column with fallback."""
    samples = np.column_stack(
        [
            np.arange(10, dtype=float),
            np.ones(10, dtype=float),  # Constant column
        ]
    )
    result = _normalize_samples(samples)
    assert result is not None
    assert result.shape == (10, 2)
    # First column should be normalized
    assert abs(result[:, 0].mean()) < 1e-8
    # Constant column should become zeros (fallback)
    assert np.allclose(result[:, 1], 0.0)


def test_adjust_params_for_small_samples_large_dataset():
    """Test no adjustment for larger datasets."""
    n_samples = 100
    min_size = 5
    ks_window = 7
    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)
    # Should return unchanged
    assert adj_min_size == min_size
    assert adj_ks_window == ks_window


def test_adjust_params_for_small_samples_small_dataset():
    """Test parameter adjustment for small datasets."""
    n_samples = 9  # < MIN_ATTRIBUTES (10) and < SMALL_SAMPLE_THRESHOLD (15)
    min_size = 5  # >= MIN_PARAM_FOR_ADJUSTMENT (5)
    ks_window = 7  # >= MIN_PARAM_FOR_ADJUSTMENT (5)

    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)

    # Should be adjusted for small sample
    # min_size = max(1, n_samples // 4) = max(1, 9 // 4) = max(1, 2) = 2
    assert adj_min_size == 2
    # ks_window = max(2, n_samples // 3) = max(2, 9 // 3) = max(2, 3) = 3
    assert adj_ks_window == 3


def test_adjust_params_for_small_samples_very_small_dataset():
    """Test parameter adjustment doesn't go below minimum."""
    n_samples = 4
    min_size = 10
    ks_window = 10

    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)

    # Should be adjusted but respect minimums
    # min_size = max(1, 4 // 4) = max(1, 1) = 1
    assert adj_min_size == 1
    # ks_window = max(2, 4 // 3) = max(2, 1) = 2
    assert adj_ks_window == 2


def test_adjust_params_for_small_samples_below_threshold():
    """Test no adjustment when params are below MIN_PARAM_FOR_ADJUSTMENT."""
    n_samples = 10
    min_size = 2
    ks_window = 3

    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)

    assert adj_min_size == min_size
    assert adj_ks_window == ks_window


def test_format_results_with_full_records():
    """Test _format_results preserves full records when requested."""
    selected = [
        {"index": 10, "timestamp": 100.0, "pvalue": 0.01, "effect": 2.5},
        {"index": 20, "timestamp": 200.0, "pvalue": 0.02, "effect": 1.8},
    ]
    passed = [
        {"index": 10, "timestamp": 100.0, "pvalue": 0.01, "effect": 2.5},
        {"index": 15, "timestamp": 150.0, "pvalue": 0.03, "effect": 1.2},
        {"index": 20, "timestamp": 200.0, "pvalue": 0.02, "effect": 1.8},
    ]

    result_selected, result_passed = _format_results(selected, passed, return_full_records=True)

    assert result_selected == selected
    assert result_passed == passed


def test_format_results_without_full_records():
    """Test _format_results strips to index/timestamp when not full records."""
    selected = [
        {"index": 10, "timestamp": 100.0, "pvalue": 0.01, "effect": 2.5},
        {"index": 20, "timestamp": 200.0, "pvalue": 0.02, "effect": 1.8},
    ]
    passed = [
        {"index": 10, "timestamp": 100.0, "pvalue": 0.01, "effect": 2.5},
        {"index": 15, "timestamp": 150.0, "pvalue": 0.03, "effect": 1.2},
        {"index": 20, "timestamp": 200.0, "pvalue": 0.02, "effect": 1.8},
    ]

    result_selected, result_passed = _format_results(selected, passed, return_full_records=False)

    assert len(result_selected) == 2
    assert len(result_passed) == 3


def test_format_results_empty_lists():
    """Test _format_results handles empty lists gracefully."""
    selected = []
    passed = []

    result_selected, result_passed = _format_results(selected, passed, return_full_records=True)

    assert result_selected == []
    assert result_passed == []

    result_selected, result_passed = _format_results(selected, passed, return_full_records=False)

    assert result_selected == []
    assert result_passed == []
