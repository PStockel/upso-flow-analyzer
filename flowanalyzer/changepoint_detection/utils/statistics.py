"""Statistical utilities for change point detection.

This module provides helpers to compute penalties and robustly detect
breakpoints using `ruptures` (PELT with fallbacks), and to build
candidate change points via a dimension-wise Kolmogorov-Smirnov (KS) test.

Key functions:
- `_ensure_penalty_value`: validates or derives a positive penalty value.
- `_default_penalty`: heuristic penalty scaled by series length.
- `_adjust_min_size_value`: ensures feasible minimum segment size.
- `_get_breakpoints_with_pelt`: detects change points with PELT and Binseg fallback.
- `_get_candidates_with_ks_test`: builds candidates using max-KS across features.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import ruptures as rpt
from scipy.stats import ks_2samp

from flowanalyzer.changepoint_detection.config import (
    MIN_ATTRIBUTES,
    MIN_JUMP,
    MIN_KS_SAMPLE_SIZE,
    MIN_SAMPLES,
    MIN_SEGMENT_SIZE,
    PELT_JUMP_DIVISOR,
    SEGMENT_MULTIPLIER,
    SEGMENT_SIZE_DIVISOR,
    CandidateContext,
)

logger = logging.getLogger(__name__)


def _ensure_penalty_value(penalty: float | None, n_samples: int) -> float:
    """Return a valid positive penalty, falling back to heuristic when needed.

    Args:
        penalty: Optional penalty value to validate.
        n_samples: Number of samples in the series used to compute default.
    """

    if penalty is None or not np.isfinite(penalty) or float(penalty) <= 0:
        return _default_penalty(n_samples=n_samples)
    return float(penalty)


def _default_penalty(n_samples: int, *, daily_like: bool = False) -> float:
    """Compute a heuristic penalty for PELT based on series length.

    The penalty scales like `2 * log(max(10, n))` with an optional multiplier
    for daily-like series.

    Args:
        n_samples: Number of samples in the series.
        daily_like: Whether to increase the penalty for daily-like data.

    Returns:
        float: Penalty value suitable for ruptures PELT.
    """

    base = 2.0 * np.log(max(10, int(n_samples)))
    return float(base * (1.5 if daily_like else 1.0))


def _adjust_min_size_value(min_size: int, n_samples: int) -> int:
    """Ensure `min_size` is feasible relative to the series length.

    Args:
        min_size: Desired minimum segment size.
        n_samples: Number of samples in the input series.
    """

    min_size = int(min_size)
    if n_samples < SEGMENT_MULTIPLIER * min_size:
        return max(MIN_SEGMENT_SIZE, n_samples // SEGMENT_SIZE_DIVISOR)
    return min_size


def _get_breakpoints_with_pelt(
    nd_array: np.ndarray,
    *,
    model: str,
    min_size: int,
    penalty: float,
    fallback_n_bkps: int = 1,
) -> list[int]:
    """Detect change points using ruptures PELT with robust fallbacks.

    Handles small series by adjusting `jump` and `min_size`, and falls back to
    `Binseg` when PELT fails or finds no breakpoints in very short inputs.

    Args:
        nd_array: Array of shape (n,) or (n, d) containing the time-series samples.
        model: Cost model for ruptures (e.g., "rbf", "l2", "normal").
        min_size: Desired minimum segment length; may be adjusted for small `n`.
        penalty: Positive penalty value for PELT.
        fallback_n_bkps: Number of breakpoints to predict in Binseg fallback.

    Returns:
        list[int]: Detected change point indices in the open interval (0, n).
                   Returns an empty list on failure or insufficient data.
    """
    n = int(nd_array.shape[0])
    if n < MIN_SAMPLES:
        return []

    if n < MIN_ATTRIBUTES:
        jump = 1
        min_size = max(1, min(min_size, n // 2))
    else:
        jump = max(MIN_JUMP, n // PELT_JUMP_DIVISOR)

    try:
        algo = rpt.Pelt(model=model, min_size=int(min_size), jump=int(jump)).fit(nd_array)
        bkps = algo.predict(pen=float(penalty))

        if len(bkps) <= 1 and n < MIN_ATTRIBUTES:
            raise ValueError("PELT found no change points, forcing fallback")

    except Exception as error:
        logger.warning("PELT failed; falling back to Binseg", exc_info=error)
        nb = max(1, int(fallback_n_bkps))
        try:
            algo = rpt.Binseg(model=model, min_size=int(min_size), jump=int(jump)).fit(nd_array)
            bkps = algo.predict(n_bkps=nb)
        except Exception as error:
            logger.warning(
                "Binseg failed after PELT failure; returning no breakpoints",
                exc_info=error,
            )
            return []

    cp_idxs = [int(i) for i in bkps[:-1] if 0 < int(i) < n]

    return cp_idxs


def _compute_univariate_ks(
    left_data: np.ndarray, right_data: np.ndarray
) -> tuple[float, float, float]:
    """Compute KS test and delta for univariate data.

    Args:
        left_data: Left window samples of shape (n, 1).
        right_data: Right window samples of shape (n, 1).

    Returns:
        tuple[float, float, float]: (ks_stat, ks_pvalue, delta_mean)
    """
    l_flat = left_data.flatten()
    r_flat = right_data.flatten()

    l_clean = l_flat[np.isfinite(l_flat)]
    r_clean = r_flat[np.isfinite(r_flat)]

    if l_clean.size == 0 or r_clean.size == 0:
        return 0.0, 1.0, 0.0

    stat, pval = ks_2samp(l_clean, r_clean)
    ks_stat, ks_p = float(stat), float(pval)

    l_mean = np.mean(l_clean)
    r_mean = np.mean(r_clean)
    delta = float(r_mean - l_mean)

    return ks_stat, ks_p, delta


def _compute_multivariate_ks(
    left_data: np.ndarray, right_data: np.ndarray
) -> tuple[float, float, float]:
    """Compute KS test and delta for multivariate data using max statistic.

    Args:
        left_data: Left window samples of shape (n, d).
        right_data: Right window samples of shape (n, d).

    Returns:
        tuple[float, float, float]: (ks_stat, ks_pvalue, delta_mean)
    """
    d = left_data.shape[1]
    best_stat = 0.0
    best_p = 1.0

    for feat_i in range(d):
        l_col = left_data[:, feat_i]
        r_col = right_data[:, feat_i]

        l_c = l_col[np.isfinite(l_col)]
        r_c = r_col[np.isfinite(r_col)]

        if l_c.size < MIN_KS_SAMPLE_SIZE or r_c.size < MIN_KS_SAMPLE_SIZE:
            continue

        stat, pval = ks_2samp(l_c, r_c)

        if stat > best_stat:
            best_stat = float(stat)
            best_p = float(pval)

    ks_stat, ks_p = best_stat, best_p

    l_means = np.nanmean(left_data, axis=0)
    r_means = np.nanmean(right_data, axis=0)

    valid_mask = np.isfinite(l_means) & np.isfinite(r_means)
    if np.any(valid_mask):
        delta = float(np.linalg.norm(r_means[valid_mask] - l_means[valid_mask]))
    else:
        delta = 0.0

    return ks_stat, ks_p, delta


def _get_candidates_with_ks_test(
    samples: np.ndarray,
    cp_indices: Sequence[int],
    context: CandidateContext,
) -> list[dict[str, object]]:
    """Build candidate change points using a dimension-wise max KS test.

    For univariate inputs, applies a standard two-sample KS test around each
    candidate index. For multivariate inputs, computes KS statistics per
    feature and selects the maximum statistic to avoid dilution across noisy
    dimensions.

    Args:
        samples: Array of shape (n, d) with time-series samples.
        cp_indices: Candidate indices to evaluate using KS windows around each.
        context: `CandidateContext` with configuration such as `ks_window` and
                 optional timestamps array `ts_arr`.

    Returns:
        list[dict[str, object]]: A list of candidate records containing:
            - "index": int, candidate index.
            - "ks_stat": float, KS statistic (max over dimensions if d>1).
            - "ks_pvalue": float, KS p-value.
            - "delta_mean": float, mean-shift magnitude between windows.
            - "left_size"/"right_size": int, window sizes.
            - "left_idx_range"/"right_idx_range": tuple[int, int], window bounds.
            - "timestamp": float, optional timestamp sampled near the index.
    """
    n, d = samples.shape
    ks_w = max(1, int(context.ks_window))

    out: list[dict[str, object]] = []

    for idx in cp_indices:
        left_start = max(0, idx - ks_w)
        left_end = idx
        right_start = idx
        right_end = min(n, idx + ks_w)
        left_data = samples[left_start:left_end]
        right_data = samples[right_start:right_end]

        if left_data.shape[0] < MIN_KS_SAMPLE_SIZE or right_data.shape[0] < MIN_KS_SAMPLE_SIZE:
            continue

        if d == 1:
            ks_stat, ks_p, delta = _compute_univariate_ks(left_data, right_data)
        else:
            ks_stat, ks_p, delta = _compute_multivariate_ks(left_data, right_data)

        rec: dict[str, object] = {
            "index": int(idx),
            "ks_stat": ks_stat,
            "ks_pvalue": ks_p,
            "delta_mean": delta,
            "left_size": int(left_data.shape[0]),
            "right_size": int(right_data.shape[0]),
            "left_idx_range": (int(left_start), int(left_end)),
            "right_idx_range": (int(right_start), int(right_end)),
        }

        if context.ts_arr is not None:
            pos = max(0, min(len(context.ts_arr) - 1, idx - 1))
            rec["timestamp"] = float(context.ts_arr[pos])

        out.append(rec)

    return out
