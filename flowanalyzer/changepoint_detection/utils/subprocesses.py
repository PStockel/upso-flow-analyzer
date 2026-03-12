"""Preprocessing utilities for change point detection.

This module provides NumPy-based helpers to safely prepare time-series
inputs for change point detection:

- `_ensure_timestamps_array()`: validates and converts timestamps to a 1D array.
- `_zscore_1d()`: z-score normalization for a 1D array with a safe std fallback.
- `_zscore_columns()`: column-wise z-score normalization for 2D arrays.
- `_zscore_along_time()`: z-score along the time axis for arrays of any shape.

All z-score functions use a standard deviation fallback of 1.0 when the
computed std is non-finite or below ``SD_THRESHOLD`` to avoid numerical
instability.

These utilities are internal to the change point detection pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.changepoint_detection.config import (
    MIN_ATTRIBUTES,
    MIN_PARAM_FOR_ADJUSTMENT,
    SD_THRESHOLD,
    SMALL_SAMPLE_THRESHOLD,
)
from flowanalyzer.changepoint_detection.utils.selection import _strip_to_index_timestamp

logger = logging.getLogger(__name__)


def _ensure_timestamps_array(
    timestamps: np.ndarray | Sequence[float] | None,
) -> np.ndarray:
    """Validate and convert timestamps to a 1D numpy array.

    Raises a ValueError when timestamps are missing.
    """
    if timestamps is None:
        raise ValueError("timestamps are required for change point detection")
    return np.asarray(timestamps, dtype=float).reshape(-1)


def _zscore_1d(array_1d: np.ndarray) -> np.ndarray:
    """Compute z-scores for a 1D array with a safe variance fallback.

    The standard deviation fallback of 1.0 is applied if the computed standard
    deviation is non-finite or extremely small to avoid numerical instability.

    Args:
        array_1d: One-dimensional numeric array.

    Returns:
        np.ndarray: Z-scored array of the same shape as array_1d.
    """

    mu = float(np.nanmean(array_1d))
    sd = float(np.nanstd(array_1d))
    if not np.isfinite(sd) or sd < SD_THRESHOLD:
        sd = 1.0
    return (array_1d - mu) / sd


def _zscore_columns(array_2d: np.ndarray) -> np.ndarray:
    """Apply z-score normalization column-wise to a 2D array.

    A per-column standard deviation fallback of 1.0 is used when necessary to
    handle low-variance or non-finite columns.

    Args:
        array_2d: Two-dimensional numeric array (n, d).

    Returns:
        np.ndarray: Array of the same shape as array_2d with each column z-scored.
    """

    array_2d = np.asarray(array_2d, dtype=float)
    out = array_2d.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        mu = float(np.nanmean(col))
        sd = float(np.nanstd(col))
        if not np.isfinite(sd) or sd < SD_THRESHOLD:
            sd = 1.0
        out[:, j] = (col - mu) / sd
    return out


def _zscore_along_time(array: np.ndarray) -> np.ndarray:
    """Z-score normalize along the time axis (axis=0) for any shape.

    Works for arrays shaped (n,), (n, d), (n, d, k), etc. Computes
    column-wise statistics along axis=0 with NaN-safe mean/std and applies
    a per-feature fallback when the standard deviation is non-finite or
    below ``SD_THRESHOLD`` to avoid division by near-zero values.

    Args:
        array: Numeric array with the first axis representing time/samples.

    Returns:
        np.ndarray: Z-scored array of the same shape as ``array``.
    """

    x = np.asarray(array, dtype=float)
    mean = np.nanmean(x, axis=0, keepdims=True)
    std = np.nanstd(x, axis=0, keepdims=True)
    invalid = (~np.isfinite(std)) | (std < SD_THRESHOLD)
    if np.any(invalid):
        std = np.where(invalid, 1.0, std)
    return (x - mean) / std


def _normalize_samples(samples: np.ndarray) -> np.ndarray | None:
    """Normalize samples, handling both 1D and 2D cases.

    Args:
        samples: Input array to normalize.

    Returns:
        Normalized array reshaped to 2D, or None if samples is empty.
    """
    if samples.size == 0:
        return None

    if samples.ndim == 1:
        samples_norm = _zscore_columns(array_2d=samples.reshape(-1, 1))
        samples_norm = samples_norm.reshape(-1, 1)
    else:
        samples_norm = _zscore_along_time(samples)

    return samples_norm.reshape(samples.shape[0], -1)


def _reshape_samples_for_pelt(samples: np.ndarray) -> np.ndarray:
    """Reshape samples to 2D without normalization for PELT.

    Args:
        samples: Input array of shape (n,), (n, d), or higher.

    Returns:
        np.ndarray: Array reshaped to (n, d_flat).
    """
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    n_features = int(np.prod(arr.shape[1:]))
    return arr.reshape(arr.shape[0], n_features)


def _apply_pca_if_needed(
    samples_norm: np.ndarray,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Apply PCA for dimensionality reduction if needed.

    Args:
        samples_norm: Normalized samples array.
        n_samples: Number of samples.
        n_features: Number of features.

    Returns:
        Array with PCA applied if conditions met, otherwise original array.
    """
    if n_features > MIN_ATTRIBUTES and n_samples > MIN_ATTRIBUTES:
        try:
            pca = PCA(n_components=0.95, svd_solver="full")
            return pca.fit_transform(samples_norm)
        except Exception as e:
            logger.warning(f"PCA dimensionality reduction failed, using original features: {e}")
    return samples_norm


def _adjust_params_for_small_samples(
    n_samples: int,
    min_size: int,
    ks_window: int,
) -> tuple[int, int]:
    """Adjust min_size and ks_window for small sample sizes.

    Args:
        n_samples: Number of samples.
        min_size: Original minimum segment size.
        ks_window: Original KS window size.

    Returns:
        Tuple of (adjusted_min_size, adjusted_ks_window).
    """
    eff_min_size = min_size
    eff_ks_window = ks_window

    if n_samples < MIN_ATTRIBUTES:
        if eff_min_size >= MIN_PARAM_FOR_ADJUSTMENT and n_samples < SMALL_SAMPLE_THRESHOLD:
            eff_min_size = max(1, n_samples // 4)
        if eff_ks_window >= MIN_PARAM_FOR_ADJUSTMENT and n_samples < SMALL_SAMPLE_THRESHOLD:
            eff_ks_window = max(2, n_samples // 3)

    return eff_min_size, eff_ks_window


def _format_results(
    selected: list[dict[str, object]],
    passed: list[dict[str, object]],
    return_full_records: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Format results based on return_full_records setting.

    Args:
        selected: Selected change points.
        passed: All candidates that passed KS test.
        return_full_records: Whether to return full records or stripped versions.

    Returns:
        Tuple of (selected, passed) formatted according to settings.
    """
    if return_full_records:
        return selected, passed
    return _strip_to_index_timestamp(selected), _strip_to_index_timestamp(passed)
