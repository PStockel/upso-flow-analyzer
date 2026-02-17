import numpy as np

from flowanalyzer.changepoint_detection.utils.selection import (
    _select_with_separation,
    _strip_to_index_timestamp,
    is_far_enough_for_separation,
    key_fn_for_separation,
)


def test_select_with_separation_strategy_and_order():
    """Test selection of change points with separation and ordering strategies."""
    cands = [
        {"index": 50, "ks_pvalue": 0.01, "delta_mean": 0.5},
        {"index": 55, "ks_pvalue": 0.02, "delta_mean": 1.0},
        {"index": 80, "ks_pvalue": 0.05, "delta_mean": 0.2},
    ]
    selected = _select_with_separation(cands, min_distance=10, strategy="pvalue")
    assert selected[0]["index"] in {50, 55}
    idxs = [r["index"] for r in selected]
    assert all(idxs[i] < idxs[i + 1] for i in range(len(idxs) - 1))


def test_key_fn_for_separation_modes():
    """Test key function for separation using different modes (pvalue, effect)."""
    cands = [
        {"index": 1, "ks_pvalue": 0.05, "delta_mean": 0.2},
        {"index": 2, "ks_pvalue": 0.01, "delta_mean": 0.1},
        {"index": 3, "ks_pvalue": 0.01, "delta_mean": 0.5},
    ]
    ordered_p = sorted(cands, key=lambda r: key_fn_for_separation(r, "pvalue"))
    assert [r["index"] for r in ordered_p] == [3, 2, 1]

    ordered_e = sorted(cands, key=lambda r: key_fn_for_separation(r, "effect"))
    assert [r["index"] for r in ordered_e] == [3, 1, 2]


def test_key_fn_prefers_ks_delta_mean_over_delta_mean():
    """Ensure ks_delta_mean is preferred over delta_mean for effect sorting."""
    cands = [
        {"index": 1, "ks_pvalue": 0.02, "delta_mean": 5.0, "ks_delta_mean": 0.1},
        {"index": 2, "ks_pvalue": 0.02, "delta_mean": 0.2, "ks_delta_mean": 0.5},
    ]
    ordered_e = sorted(cands, key=lambda r: key_fn_for_separation(r, "effect"))
    assert [r["index"] for r in ordered_e] == [2, 1]


def test_select_with_separation_effect_vs_pvalue_priority():
    """Verify selection prioritizes effect or pvalue based on strategy when conflicted."""
    cands = [
        {"index": 50, "ks_pvalue": 0.02, "ks_delta_mean": 0.3},
        {"index": 55, "ks_pvalue": 0.01, "ks_delta_mean": 0.2},
    ]
    selected_effect = _select_with_separation(cands, min_distance=10, strategy="effect")
    assert [r["index"] for r in selected_effect] == [50]

    selected_pvalue = _select_with_separation(cands, min_distance=10, strategy="pvalue")
    assert [r["index"] for r in selected_pvalue] == [55]


def test_is_far_enough_for_separation_distance_and_time():
    """Test distance and time-based separation logic for change point selection."""
    kept = [{"index": 50, "timestamp": 100.0}]
    assert is_far_enough_for_separation((55, 110.0), kept=kept, min_distance=10) is False
    assert is_far_enough_for_separation((65, 120.0), kept=kept, min_distance=10) is True
    assert (
        is_far_enough_for_separation(
            (60, 103.0), kept=kept, min_distance=0, timestamps=np.array([0.0]), min_time_sep=5.0
        )
        is False
    )
    assert (
        is_far_enough_for_separation(
            (60, 110.0), kept=kept, min_distance=0, timestamps=np.array([0.0]), min_time_sep=5.0
        )
        is True
    )


def test_is_far_enough_uses_timestamps_fallback_when_t_missing():
    """Ensure timestamps array is used to derive candidate time when t is None."""
    kept = [{"index": 50, "timestamp": 100.0}]
    ts = np.arange(0.0, 300.0)

    assert (
        is_far_enough_for_separation(
            (101, None), kept=kept, min_distance=0, timestamps=ts, min_time_sep=5.0
        )
        is False
    )

    assert (
        is_far_enough_for_separation(
            (106, None), kept=kept, min_distance=0, timestamps=ts, min_time_sep=5.0
        )
        is True
    )


def test_is_far_enough_missing_t_no_timestamps_ignores_time_separation():
    """If both t and timestamps are missing, time separation does not apply."""
    kept = [{"index": 50, "timestamp": 100.0}]
    assert (
        is_far_enough_for_separation(
            (101, None), kept=kept, min_distance=0, timestamps=None, min_time_sep=5.0
        )
        is True
    )


def test_select_with_separation_time_based_filtering_with_timestamps():
    """Validate time-based separation using timestamps-derived candidate times."""
    cands = [
        {"index": 50, "timestamp": 100.0, "ks_pvalue": 0.01},
        {"index": 55, "timestamp": 102.0, "ks_pvalue": 0.02},
        {"index": 65, "timestamp": 111.0, "ks_pvalue": 0.02},
    ]

    ts = np.zeros(200)
    ts[49] = 100.0
    ts[54] = 102.0
    ts[64] = 111.0

    selected = _select_with_separation(
        cands, min_distance=0, timestamps=ts, min_time_sep=5.0, strategy="pvalue"
    )
    assert [r["index"] for r in selected] == [50, 65]


def test_select_with_separation_empty_candidates_returns_empty():
    """Ensure empty candidates input returns an empty list."""
    selected = _select_with_separation([], min_distance=10, strategy="pvalue")
    assert selected == []


def test_strip_to_index_timestamp_basic_includes_timestamp():
    """_strip_to_index_timestamp should coerce index to int and include timestamp."""
    records = [{"index": "10", "timestamp": 123.45, "extra": "x"}]
    out = _strip_to_index_timestamp(records)
    assert out == [{"index": 10, "timestamp": 123.45}]


def test_strip_to_index_timestamp_omits_none_timestamp():
    """If timestamp is None, it should be omitted from output."""
    records = [{"index": 5, "timestamp": None}]
    out = _strip_to_index_timestamp(records)
    assert out == [{"index": 5}]


def test_strip_to_index_timestamp_missing_timestamp_key_only_index():
    """If timestamp key is missing, only index should be present."""
    records = [{"index": 7}]
    out = _strip_to_index_timestamp(records)
    assert out == [{"index": 7}]


def test_strip_to_index_timestamp_empty_records_returns_empty():
    """Empty input should produce an empty list without errors."""
    out = _strip_to_index_timestamp([])
    assert out == []
