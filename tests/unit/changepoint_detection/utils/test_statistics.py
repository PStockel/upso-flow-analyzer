import numpy as np

from flowanalyzer.changepoint_detection.config import (
    MIN_SAMPLES,
    MIN_SEGMENT_SIZE,
    SEGMENT_MULTIPLIER,
    SEGMENT_SIZE_DIVISOR,
    CandidateContext,
)
from flowanalyzer.changepoint_detection.utils.statistics import (
    _adjust_min_size_value,
    _compute_multivariate_ks,
    _compute_univariate_ks,
    _default_penalty,
    _ensure_penalty_value,
    _get_breakpoints_with_pelt,
    _get_candidates_with_ks_test,
)


def test_ensure_penalty_value_defaults_for_invalid():
    """Invalid penalties should fall back to the default heuristic."""
    n_samples = 20
    expected = _default_penalty(n_samples=n_samples)

    for penalty in [None, float("nan"), -1.0, 0.0]:
        assert _ensure_penalty_value(penalty=penalty, n_samples=n_samples) == expected


def test_ensure_penalty_value_returns_valid_input():
    """A positive finite penalty should be returned unchanged."""
    assert _ensure_penalty_value(penalty=3.5, n_samples=20) == 3.5


def test_default_penalty_daily_like_scales():
    """Daily-like series should scale the default penalty by 1.5."""
    base = _default_penalty(n_samples=10, daily_like=False)
    scaled = _default_penalty(n_samples=10, daily_like=True)

    assert np.isclose(scaled, base * 1.5)


def test_adjust_min_size_value_downscales_for_small_series():
    """Min size should be reduced when the series is too short."""
    n_samples = 15
    min_size = 10

    expected = max(MIN_SEGMENT_SIZE, n_samples // SEGMENT_SIZE_DIVISOR)
    assert _adjust_min_size_value(min_size=min_size, n_samples=n_samples) == expected


def test_adjust_min_size_value_keeps_feasible_value():
    """Min size should stay unchanged when the series is long enough."""
    n_samples = 30
    min_size = 10

    assert n_samples >= SEGMENT_MULTIPLIER * min_size
    assert _adjust_min_size_value(min_size=min_size, n_samples=n_samples) == min_size


def test_get_breakpoints_with_pelt_returns_empty_for_short_series():
    """PELT should return no breakpoints when n < MIN_SAMPLES."""
    nd_array = np.arange(MIN_SAMPLES - 1, dtype=float).reshape(-1, 1)

    assert (
        _get_breakpoints_with_pelt(
            nd_array,
            model="l2",
            min_size=2,
            penalty=1.0,
            fallback_n_bkps=1,
        )
        == []
    )


def test_get_breakpoints_with_pelt_indices_within_bounds():
    """Detected breakpoints should be inside the open interval (0, n)."""
    n_samples = 40
    left = np.zeros((n_samples // 2, 1))
    right = np.ones((n_samples // 2, 1))
    nd_array = np.vstack([left, right])

    cp_idxs = _get_breakpoints_with_pelt(
        nd_array,
        model="l2",
        min_size=2,
        penalty=1.0,
        fallback_n_bkps=1,
    )

    assert isinstance(cp_idxs, list)
    assert all(0 < int(idx) < n_samples for idx in cp_idxs)


def test_compute_univariate_ks_with_clear_change():
    """Test univariate KS computation with clear distribution shift."""
    np.random.seed(42)
    left = np.random.normal(0.0, 0.5, size=(20, 1))
    right = np.random.normal(2.0, 0.5, size=(20, 1))

    ks_stat, ks_p, delta = _compute_univariate_ks(left, right)

    assert isinstance(ks_stat, float)
    assert isinstance(ks_p, float)
    assert isinstance(delta, float)
    assert 0.0 <= ks_stat <= 1.0
    assert 0.0 <= ks_p <= 1.0
    assert delta > 0.0  # Mean shifted upward


def test_compute_univariate_ks_with_nan_values():
    """Test univariate KS computation filters NaN values correctly."""
    left = np.array([[1.0], [2.0], [np.nan], [3.0]])
    right = np.array([[5.0], [np.nan], [6.0], [7.0]])

    ks_stat, ks_p, delta = _compute_univariate_ks(left, right)

    assert isinstance(ks_stat, float)
    assert isinstance(ks_p, float)
    assert isinstance(delta, float)
    assert 0.0 <= ks_stat <= 1.0
    assert 0.0 <= ks_p <= 1.0


def test_compute_univariate_ks_with_empty_after_cleaning():
    """Test univariate KS returns defaults when all values are NaN."""
    left = np.array([[np.nan], [np.nan]])
    right = np.array([[1.0], [2.0]])

    ks_stat, ks_p, delta = _compute_univariate_ks(left, right)

    assert ks_stat == 0.0
    assert ks_p == 1.0
    assert delta == 0.0


def test_compute_multivariate_ks_with_clear_change():
    """Test multivariate KS computation uses max statistic across features."""
    np.random.seed(7)
    n_left, n_right = 30, 30
    d = 3
    left = np.random.normal(0.0, 0.5, size=(n_left, d))
    right = np.random.normal(2.0, 0.5, size=(n_right, d))

    ks_stat, ks_p, delta = _compute_multivariate_ks(left, right)

    assert isinstance(ks_stat, float)
    assert isinstance(ks_p, float)
    assert isinstance(delta, float)
    assert 0.0 <= ks_stat <= 1.0
    assert 0.0 <= ks_p <= 1.0
    assert delta > 0.0


def test_compute_multivariate_ks_with_nan_values():
    """Test multivariate KS computation handles NaN values per feature."""
    left = np.array([[1.0, 2.0], [np.nan, 3.0], [2.0, 4.0], [3.0, np.nan], [1.5, 2.5]])
    right = np.array([[5.0, 6.0], [6.0, np.nan], [np.nan, 7.0], [7.0, 8.0], [6.5, 7.5]])

    ks_stat, ks_p, delta = _compute_multivariate_ks(left, right)

    assert isinstance(ks_stat, float)
    assert isinstance(ks_p, float)
    assert isinstance(delta, float)
    assert 0.0 <= ks_stat <= 1.0
    assert 0.0 <= ks_p <= 1.0


def test_compute_multivariate_ks_with_all_nan_features():
    """Test multivariate KS returns defaults when means are invalid."""
    left = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    right = np.array([[np.nan, np.nan], [np.nan, np.nan]])

    ks_stat, ks_p, delta = _compute_multivariate_ks(left, right)

    assert ks_stat == 0.0
    assert ks_p == 1.0
    assert delta == 0.0


def test_get_candidates_univariate_basic():
    """Compute KS stats for univariate candidates with clear change and timestamps."""
    np.random.seed(42)
    n = 200
    change_at = 100
    x1 = np.random.normal(0.0, 0.5, size=change_at)
    x2 = np.random.normal(2.5, 0.5, size=n - change_at)
    series = np.concatenate([x1, x2]).reshape(-1, 1)
    ts_arr = np.arange(n, dtype=float)

    cp_idxs = [change_at]
    cand = _get_candidates_with_ks_test(
        samples=series,
        cp_indices=cp_idxs,
        context=CandidateContext(ks_window=10, ts_arr=ts_arr, n_features=1),
    )

    assert isinstance(cand, list) and len(cand) == len(cp_idxs)
    rec = cand[0]
    for k in [
        "index",
        "ks_stat",
        "ks_pvalue",
        "delta_mean",
        "left_size",
        "right_size",
        "left_idx_range",
        "right_idx_range",
        "timestamp",
    ]:
        assert k in rec
    assert isinstance(rec["index"], int) and rec["index"] == change_at
    assert 0.0 <= float(rec["ks_pvalue"]) <= 1.0
    expected_ts = ts_arr[max(0, min(len(ts_arr) - 1, change_at - 1))]
    assert rec["timestamp"] == float(expected_ts)
    l_start, l_end = rec["left_idx_range"]
    r_start, r_end = rec["right_idx_range"]
    assert rec["left_size"] == l_end - l_start
    assert rec["right_size"] == r_end - r_start
    assert float(rec["delta_mean"]) > 0.0


def test_get_candidates_univariate_small_window_skips():
    """When windowed samples are too small, candidate is skipped."""
    series = np.arange(5, dtype=float).reshape(-1, 1)
    ts_arr = np.arange(5, dtype=float)
    cand = _get_candidates_with_ks_test(
        samples=series,
        cp_indices=[1],
        context=CandidateContext(ks_window=1, ts_arr=ts_arr, n_features=1),
    )
    assert len(cand) == 0


def test_get_candidates_multivariate_basic():
    """Compute KS stats for multivariate candidates using max-KS across features."""
    np.random.seed(7)
    n = 180
    d = 3
    change_at = 90
    x1 = np.random.normal(0.0, 0.6, size=(change_at, d))
    x2 = np.random.normal(2.0, 0.6, size=(n - change_at, d))
    x = np.vstack([x1, x2])
    ts_arr = np.arange(n, dtype=float)

    cand = _get_candidates_with_ks_test(
        samples=x,
        cp_indices=[change_at],
        context=CandidateContext(ks_window=10, ts_arr=ts_arr, n_features=d),
    )

    assert isinstance(cand, list) and len(cand) == 1
    rec = cand[0]
    for k in [
        "index",
        "ks_stat",
        "ks_pvalue",
        "delta_mean",
        "left_size",
        "right_size",
        "left_idx_range",
        "right_idx_range",
        "timestamp",
    ]:
        assert k in rec
    assert rec["index"] == change_at
    assert 0.0 <= float(rec["ks_pvalue"]) <= 1.0
    expected_ts = ts_arr[max(0, min(len(ts_arr) - 1, change_at - 1))]
    assert rec["timestamp"] == float(expected_ts)
    assert float(rec["delta_mean"]) > 0.0


def test_get_candidates_multivariate_small_window_skips():
    """Candidate is skipped when either side has < MIN_KS_SAMPLE_SIZE samples."""
    x = np.arange(6, dtype=float).reshape(-1, 1)
    ts_arr = np.arange(6, dtype=float)
    cand = _get_candidates_with_ks_test(
        samples=x,
        cp_indices=[1],
        context=CandidateContext(ks_window=1, ts_arr=ts_arr, n_features=1),
    )
    assert len(cand) == 0
