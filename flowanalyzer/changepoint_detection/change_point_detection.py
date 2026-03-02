"""Pipelines for change point detection (PELT + KS)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from flowanalyzer.changepoint_detection.config import (
    MIN_SAMPLES,
    CandidateContext,
    DetectionParams,
)
from flowanalyzer.changepoint_detection.utils.selection import _select_with_separation
from flowanalyzer.changepoint_detection.utils.statistics import (
    _ensure_penalty_value,
    _get_breakpoints_with_pelt,
    _get_candidates_with_ks_test,
)
from flowanalyzer.changepoint_detection.utils.subprocesses import (
    _adjust_params_for_small_samples,
    _apply_pca_if_needed,
    _ensure_timestamps_array,
    _format_results,
    _normalize_samples,
)

logger = logging.getLogger(__name__)


def change_point_detection(
    samples: np.ndarray | Sequence[Sequence[float]],
    *,
    timestamps: np.ndarray | Sequence[float] | None = None,
    model: str = "l2",
    detect_params: DetectionParams | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Detect change points in multivariate data using PELT + KS.

    This function normalizes input samples, optionally applies PCA for dimensionality
    reduction, finds candidate change points using PELT, evaluates them via a
    Kolmogorov-Smirnov (KS) test, and finally enforces separation constraints to
    select a subset of significant change points.

    Args:
            samples: Input array of shape (n_samples, n_features) or a sequence of
                    sequences convertible to a 2D `numpy.ndarray`. A 1D input is treated
                    as a single-feature series.
            timestamps: Optional array aligned with `samples` of shape (n_samples,).
                    When provided, selection can additionally enforce minimum time
                    separation. If `None`, selection uses only index-based separation.
            model: Cost model for PELT segmentation (e.g., "l2").
            detect_params: Parameters controlling detection behavior. If `None`, default
                    parameters are used and printed to console. Key fields from
                    `flowanalyzer.changepoint_detection.config.DetectionParams`:
                    - ks_window: Integer window size used around each candidate for the
                        KS comparison (left/right context).
                    - ks_alpha: Significance level threshold; candidates with p-value
                        <= `ks_alpha` pass the KS test.
                    - min_size: Minimum segment size for PELT between change points; should
                        generally be larger than `ks_window`.
                    - penalty: Penalty term for PELT; lower selects more candidates,
                        higher selects fewer. If `None`, a heuristic based on series length
                        is used.
                    - min_distance: Minimum index separation enforced among selected
                        candidates.
                    - min_time_sep: Optional minimum separation in timestamp units. Used
                        only when `timestamps` are provided; otherwise ignored.
                    - fallback_n_bkps: Number of breakpoints to use if PELT falls back to
                        a Binseg-like behavior when needed.
                    - return_all: When `True`, returns all KS-passing candidates (after
                        optional stripping to index/timestamp) instead of only the selected
                        subset.
                    - strategy: Selection strategy among KS-passing candidates: "pvalue"
                        prioritizes lower p-values, "effect" prioritizes larger effect sizes.
                    - return_full_records: When `True`, returns full candidate records
                        including KS statistics and window details; when `False`, results
                        are stripped to `{index, timestamp}`.

    Returns:
            A tuple `(selected, passed)` where:
            - `selected`: List of selected change points after enforcing separation.
            - `passed`: List of all candidates that passed the KS threshold.

            Each element is a dict. When `detect_params.return_full_records` is
            `False`, dicts contain at least `{"index": int, "timestamp": Optional[float]}`.
            When `True`, dicts include additional fields such as KS statistics and
            window metadata.
    """
    if detect_params is None:
        detect_params = DetectionParams()
        logger.info(
            f"Using default DetectionParams: ks_window={detect_params.ks_window}, "
            f"ks_alpha={detect_params.ks_alpha}, min_size={detect_params.min_size}, "
            f"penalty={detect_params.penalty}, min_distance={detect_params.min_distance}, "
            f"min_time_sep={detect_params.min_time_sep}, "
            f"fallback_n_bkps={detect_params.fallback_n_bkps}, "
            f"return_all={detect_params.return_all}, strategy='{detect_params.strategy}', "
            f"return_full_records={detect_params.return_full_records}"
        )

    samples = np.asarray(samples, dtype=float)

    # Normalize samples
    samples_norm = _normalize_samples(samples)
    if samples_norm is None:
        return [], []

    n_samples, n_features = samples_norm.shape

    # Apply PCA if needed for dimensionality reduction
    samples_for_detection = _apply_pca_if_needed(samples_norm, n_samples, n_features)

    ts_arr = _ensure_timestamps_array(timestamps)
    m = str(model)

    n, d = int(samples_for_detection.shape[0]), int(samples_for_detection.shape[1])
    if n < MIN_SAMPLES or d < 1:
        return [], []

    # Adjust parameters for small sample sizes
    eff_min_size, eff_ks_window = _adjust_params_for_small_samples(
        n, detect_params.min_size, detect_params.ks_window
    )

    penalty_val = _ensure_penalty_value(penalty=detect_params.penalty, n_samples=n)

    cp_idxs = _get_breakpoints_with_pelt(
        nd_array=samples_for_detection,
        model=m,
        min_size=eff_min_size,
        penalty=float(penalty_val),
        fallback_n_bkps=int(detect_params.fallback_n_bkps),
    )

    if not cp_idxs:
        return [], []

    candidates = _get_candidates_with_ks_test(
        samples=samples_norm,
        cp_indices=cp_idxs,
        context=CandidateContext(
            ks_window=int(eff_ks_window),
            ts_arr=ts_arr,
            feat_labels=None,
            n_features=int(samples_norm.shape[1]),
        ),
    )

    for r in candidates:
        r.setdefault("ks_window", int(eff_ks_window))

    # Return all candidates if requested
    if detect_params.return_all:
        return _format_results(
            candidates, candidates, getattr(detect_params, "return_full_records", False)
        )

    # Filter candidates that pass KS test
    passed = [
        r for r in candidates if float(r.get("ks_pvalue", 1.0)) <= float(detect_params.ks_alpha)
    ]

    # Select candidates with separation constraints
    selected = _select_with_separation(
        passed,
        min_distance=int(detect_params.min_distance),
        timestamps=ts_arr,
        min_time_sep=detect_params.min_time_sep,
        strategy=detect_params.strategy,
    )

    return _format_results(selected, passed, getattr(detect_params, "return_full_records", False))
