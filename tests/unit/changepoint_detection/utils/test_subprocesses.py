import numpy as np

from flowanalyzer.changepoint_detection.config import MIN_ATTRIBUTES
from flowanalyzer.changepoint_detection.utils.subprocesses import (
    _adjust_params_for_small_samples,
    _apply_pca_if_needed,
    _ensure_timestamps_array,
    _format_results,
    _normalize_samples,
    _reshape_samples_for_pelt,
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

    ts_list = [1, 2, 3]
    arr = _ensure_timestamps_array(ts_list)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == float
    assert arr.ndim == 1
    assert np.allclose(arr, np.array([1.0, 2.0, 3.0]))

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
    assert abs(z[:, 0].mean()) < 1e-8
    assert abs(z[:, 0].std() - 1.0) < 1e-6
    assert np.allclose(z[:, 1], 0.0)


def test_zscore_along_time_3d_basic():
    """Z-score along axis=0 for 3D arrays results in zero mean features."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(15, 3, 2))
    x[:, 0, 1] = 5.0
    z = _zscore_along_time(x)
    assert z.shape == x.shape
    means = z.mean(axis=0)
    assert np.all(np.abs(means) < 1e-7)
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
    assert abs(result.mean()) < 1e-8
    assert abs(result.std() - 1.0) < 1e-6


def test_normalize_samples_2d():
    """Test _normalize_samples with 2D input normalizes along time axis."""
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=10.0, scale=2.0, size=(20, 3))
    result = _normalize_samples(samples)
    assert result is not None
    assert result.shape == (20, 3)
    means = result.mean(axis=0)
    assert np.all(np.abs(means) < 1e-7)


def test_normalize_samples_2d_with_constant_column():
    """Test _normalize_samples handles constant column with fallback."""
    samples = np.column_stack(
        [
            np.arange(10, dtype=float),
            np.ones(10, dtype=float),
        ]
    )
    result = _normalize_samples(samples)
    assert result is not None
    assert result.shape == (10, 2)
    assert abs(result[:, 0].mean()) < 1e-8
    assert np.allclose(result[:, 1], 0.0)


def test_reshape_samples_for_pelt_1d():
    """1D inputs should be reshaped to (n, 1) for PELT."""
    samples = np.arange(6, dtype=float)

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (6, 1)
    assert np.allclose(reshaped[:, 0], samples)


def test_reshape_samples_for_pelt_nd():
    """Higher-dimensional inputs should be flattened per sample."""
    samples = np.arange(24, dtype=float).reshape(4, 2, 3)

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (4, 6)
    assert np.allclose(reshaped[0], samples[0].reshape(-1))


def test_reshape_samples_for_pelt_2d_unchanged():
    """2D inputs should pass through with shape preserved."""
    samples = np.arange(12, dtype=float).reshape(4, 3)

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (4, 3)
    assert np.array_equal(reshaped, samples)


def test_reshape_samples_for_pelt_4d_flattened():
    """4D inputs should flatten all trailing dimensions per sample."""
    samples = np.arange(48, dtype=float).reshape(2, 3, 2, 4)

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (2, 24)
    assert np.allclose(reshaped[1], samples[1].reshape(-1))


def test_reshape_samples_for_pelt_single_sample_1d():
    """A single-element 1D array should become shape (1, 1)."""
    samples = np.array([42.0])

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (1, 1)
    assert reshaped[0, 0] == 42.0


def test_reshape_samples_for_pelt_single_sample_2d():
    """A single-row 2D array should remain (1, d)."""
    samples = np.array([[1.0, 2.0, 3.0]])

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (1, 3)
    assert np.array_equal(reshaped, samples)


def test_reshape_samples_for_pelt_integer_input():
    """Integer inputs should be converted to float."""
    samples = np.arange(5)

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.dtype == float
    assert reshaped.shape == (5, 1)


def test_reshape_samples_for_pelt_list_input():
    """Plain Python list inputs should be handled via np.asarray."""
    samples = [10.0, 20.0, 30.0]

    reshaped = _reshape_samples_for_pelt(samples)

    assert isinstance(reshaped, np.ndarray)
    assert reshaped.shape == (3, 1)
    assert np.allclose(reshaped[:, 0], [10.0, 20.0, 30.0])


def test_reshape_samples_for_pelt_preserves_values():
    """All original values should be preserved after reshaping a 3D array."""
    rng = np.random.default_rng(99)
    samples = rng.normal(size=(5, 3, 2))

    reshaped = _reshape_samples_for_pelt(samples)

    assert reshaped.shape == (5, 6)
    for i in range(5):
        assert np.allclose(reshaped[i], samples[i].reshape(-1))


def test_apply_pca_if_needed_noop_for_small_dimensions():
    """PCA should be skipped when dimensions do not exceed thresholds."""
    rng = np.random.default_rng(1)
    n_samples = MIN_ATTRIBUTES
    n_features = MIN_ATTRIBUTES
    samples = rng.normal(size=(n_samples, n_features))

    transformed = _apply_pca_if_needed(samples, n_samples=n_samples, n_features=n_features)

    assert transformed.shape == samples.shape
    assert np.allclose(transformed, samples)


def test_apply_pca_if_needed_reduces_dimensions():
    """PCA should reduce dimensions when data is high-dimensional and redundant."""
    rng = np.random.default_rng(2)
    n_samples = MIN_ATTRIBUTES + 5
    n_features = MIN_ATTRIBUTES + 2
    latent = rng.normal(size=(n_samples, 2))
    features = [
        latent[:, 0],
        latent[:, 1],
        latent[:, 0] + 0.1 * latent[:, 1],
        latent[:, 1] - 0.2 * latent[:, 0],
    ]
    while len(features) < n_features:
        features.append(features[-1] + 0.01 * rng.normal(size=n_samples))
    samples = np.column_stack(features)

    transformed = _apply_pca_if_needed(samples, n_samples=n_samples, n_features=n_features)

    assert transformed.shape[0] == n_samples
    assert transformed.shape[1] < n_features


def test_adjust_params_for_small_samples_large_dataset():
    """Test no adjustment for larger datasets."""
    n_samples = 100
    min_size = 5
    ks_window = 7
    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)
    assert adj_min_size == min_size
    assert adj_ks_window == ks_window


def test_adjust_params_for_small_samples_small_dataset():
    """Test parameter adjustment for small datasets."""
    n_samples = 9
    min_size = 5
    ks_window = 7

    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)

    assert adj_min_size == 2
    assert adj_ks_window == 3


def test_adjust_params_for_small_samples_very_small_dataset():
    """Test parameter adjustment doesn't go below minimum."""
    n_samples = 4
    min_size = 10
    ks_window = 10

    adj_min_size, adj_ks_window = _adjust_params_for_small_samples(n_samples, min_size, ks_window)
    assert adj_min_size == 1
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
