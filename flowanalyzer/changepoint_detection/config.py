"""Centralized configuration for change point detection parameters.

This module now only exposes the detection parameter dataclass and
constants. Input configuration classes were removed to simplify the API:
callers are expected to pass inputs in the required shapes (1D for
univariate, 2D for multivariate) and provide optional timestamps as a
plain array.
"""

# Imports needed for dataclasses used by change point detection
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# This is just added to pass the magic number error.
# this is used to check the dimension of the array.
NDIM_2D = 2
# Keys to ignore as features, so you don't use them individually for analysis
KEYS_TO_IGNORE = {"data", "config", "Data", "Config", "meta", "result_data"}
# Minimum standard deviation threshold for z-scoring
SD_THRESHOLD = 1e-12
# Minimum number of samples (timestamps) required for detection
MIN_SAMPLES = 3
# Minimum attributes for PCA and KS test
MIN_ATTRIBUTES = 10
# Minimum sample size for each side in KS test
MIN_KS_SAMPLE_SIZE = 2
# Minimum number of features for multivariate detection
MIN_FEATURES = 1
# Multiplier for segment size adjustment
SEGMENT_MULTIPLIER = 2
# Divisor for fallback segment size
SEGMENT_SIZE_DIVISOR = 3
# Minimum allowed segment size
MIN_SEGMENT_SIZE = 2
# Threshold for using jump parameter in PELT
JUMP_THRESHOLD = 5000
# Divisor for jump stride in PELT
JUMP_DIVISOR = 2000
# Minimum jump size for PELT when scaling by sample count
MIN_JUMP = 2
# Divisor for scaling PELT jump with sample count in small/medium series
PELT_JUMP_DIVISOR = 20
# Minimum parameter value that triggers adjustment for small datasets
MIN_PARAM_FOR_ADJUSTMENT = 5
# Maximum sample size considered "small" requiring parameter adjustment
SMALL_SAMPLE_THRESHOLD = 15


@dataclass(frozen=True)
class DetectionParams:
    """Common detection parameters shared by uni/multivariate pipelines."""

    # Window size for KS test around each candidate; PELT partitions the series
    # using this context (e.g., 10 means 10 samples on each side)
    ks_window: int = 7
    # Cost model for ruptures PELT segmentation (e.g., "l2", "rbf", "normal")
    model: str = "l2"
    # Significance level for the KS test to pass candidates; lower alpha picks
    # fewer, more significant candidates
    ks_alpha: float = 0.05
    # Minimum segment size between change points; should be larger than ks_window
    min_size: int = 5
    # Penalty term for PELT: lower picks more candidates, higher picks fewer; if
    # None, a heuristic based on series length is used
    penalty: float | None = None
    # Minimum index separation between selected candidates
    min_distance: int = 0
    # Optional minimum time separation between selected candidates in timestamp
    # units; ignored if timestamps are not provided
    min_time_sep: float | None = None
    # Optional maximum time gap (in timestamp units) used to segment the series
    # before PELT and to add gap indices as candidates; when None, no gap
    # preprocessing is applied.
    timestamp_maxdiff_threshold: float | None = None
    # Number of breakpoints to use in Binseg fallback (used if PELT fails or
    # returns no candidates)
    fallback_n_bkps: int = 1
    # Whether to return all candidates passing KS threshold or only the selected
    # ones after enforcing separation
    return_all: bool = False
    # Selection strategy: "pvalue" or "effect". Either prioritize smaller
    # p-values first, then larger effect size, or pick by larger T-statistic
    # (difference in means) among those below the p-value threshold.
    strategy: str = "pvalue"
    # When true, detection functions return full candidate records including
    # KS statistics and window metadata, instead of stripping to index/timestamp.
    return_full_records: bool = False


@dataclass(frozen=True)
class CandidateContext:
    """Context for building multivariate candidates for KS computations.

    Supports either a single `feat_label` for aggregated features or a list of
    per-column `feat_labels`. Downstream code should use `feat_label` when
    provided, otherwise join `feat_labels` for display.
    """

    # Window size used to build KS test context around each candidate
    ks_window: int
    # Optional timestamps array aligned with the data; None if not available
    ts_arr: np.ndarray | None
    # Number of features (dimensionality) in the multivariate input
    n_features: int
    # Optional feature names used in outputs and record building (one per column)
    feat_labels: Sequence[str] | None = None
    # Optional single label representing the multivariate feature set
    feat_label: str | None = None
