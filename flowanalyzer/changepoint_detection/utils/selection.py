"""This module implements selection of change point candidates
with enforced separation in samples or time.
It provides functions to select candidates based on KS test statistics
while ensuring a minimum distance between selected change points."""

from __future__ import annotations

from typing import Any

import numpy as np


def key_fn_for_separation(candidate: dict, mode: str):
    """Key function for sorting candidates by strategy.

    Strategies:
    - "pvalue": prioritize lower KS p-values; tie-break by larger absolute effect.
    - "effect": prioritize larger absolute effect; tie-break by lower KS p-value.

    Uses `ks_delta_mean` if present, otherwise falls back to `delta_mean`.

    Args:
        candidate: Candidate record containing at least `ks_pvalue` and an effect size
            (`ks_delta_mean` preferred; falls back to `delta_mean`).
        mode: Sorting strategy, either "pvalue" or "effect" (case-insensitive).

    Returns:
        A 2-tuple used for sorting candidates:
        - For mode "effect": (-abs(effect), pvalue) to sort by larger effect first,
          then lower p-value.
        - Otherwise ("pvalue"): (pvalue, -abs(effect)) to sort by lower p-value first,
          then larger effect.
    """

    p = float(candidate.get("ks_pvalue", 1.0))
    delta = float(candidate.get("ks_delta_mean", candidate.get("delta_mean", 0.0)))
    effect = abs(delta)

    mode_l = (mode or "pvalue").strip().lower()
    if mode_l == "effect":
        return (-effect, p)
    return (p, -effect)


def is_far_enough_for_separation(
    index_and_timestamp: tuple[int, float | None],
    *,
    kept: list[dict],
    min_distance: int = 0,
    timestamps: np.ndarray | None = None,
    min_time_sep: float | None = None,
) -> bool:
    """Check separation from previously kept points in samples/time.

    Uses the candidate's timestamp when provided via ``index_and_timestamp``; if missing and
    a ``timestamps`` array is available, it derives the timestamp from the
    original series (aligned by index).

    Args:
        index_and_timestamp: Tuple of (index, timestamp or None) for the candidate.
        kept: Previously selected candidates (may include "timestamp").
        min_distance: Minimum separation in samples between points.
        timestamps: Optional array aligned to the original series; used to
            derive the candidate timestamp if ``index_and_timestamp`` lacks one.
        min_time_sep: Minimum separation in time units between points.

    Returns:
        True if the candidate is far enough; False otherwise.
    """
    idx, t = index_and_timestamp
    if t is None and timestamps is not None and 0 <= idx - 1 < len(timestamps):
        t = float(timestamps[idx - 1])

    for r in kept:
        prev_idx = int(r["index"])
        if min_distance and abs(idx - prev_idx) < min_distance:
            return False
        if (
            min_time_sep is not None
            and t is not None
            and "timestamp" in r
            and abs(t - float(r["timestamp"])) < min_time_sep
        ):
            return False
    return True


def _select_with_separation(
    candidates: list[dict[str, Any]],
    *,
    min_distance: int = 0,
    timestamps: np.ndarray | None = None,
    min_time_sep: float | None = None,
    strategy: str = "pvalue",
) -> list[dict[str, Any]]:
    """Select a subset of candidates enforcing sample/time separation.

    Candidates are ordered by a selection strategy:
        - "pvalue": prioritize lower KS p-values; tie-break by larger effect size
            (prefers `ks_delta_mean` when available).
        - "effect": prioritize larger effect size (prefers `ks_delta_mean`),
            tie-break by lower KS p-values.

    Selected indices are filtered to ensure at least `min_distance` samples or
    `min_time_sep` time units apart (if timestamps are provided). The final
    output is returned in chronological order.

    Args:
        candidates: List of candidate change points with KS statistics.
        min_distance: Minimum separation in samples between selected points.
        timestamps: Optional timestamps array aligned to the original series.
        min_time_sep: Minimum separation in time units between selected points.
        strategy: Selection strategy, either "pvalue" or "effect".

    Returns:
        List[Dict[str, Any]]: Chronologically ordered subset of candidates.
    """

    if not candidates:
        return []

    mode = (strategy or "pvalue").strip().lower()
    ordered = sorted(candidates, key=lambda r: key_fn_for_separation(candidate=r, mode=mode))
    kept: list[dict[str, Any]] = []

    for r in ordered:
        idx = int(r["index"])
        t = None
        if timestamps is not None and 0 <= idx - 1 < len(timestamps):
            t = float(timestamps[idx - 1])
        if is_far_enough_for_separation(
            index_and_timestamp=(idx, t),
            kept=kept,
            min_distance=min_distance,
            timestamps=timestamps,
            min_time_sep=min_time_sep,
        ):
            kept.append(r)

    kept.sort(key=lambda rr: int(rr["index"]))
    return kept


def _strip_to_index_timestamp(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return minimal records with only `index` and optional `timestamp`.

    Ensures that `index` is an int and includes `timestamp` only when present
    and not None.

    Args:
        records: List of candidate records that may contain `index`, `timestamp`,
            and other keys.

    Returns:
        list[dict[str, object]]: A list where each element contains:
            - `index`: int
            - `timestamp`: float (optional; included only if provided and not None)
    """
    out: list[dict[str, object]] = []
    for r in records or []:
        rec: dict[str, object] = {"index": int(r.get("index", 0))}
        if "timestamp" in r and r["timestamp"] is not None:
            rec["timestamp"] = float(r["timestamp"])
        out.append(rec)
    return out
