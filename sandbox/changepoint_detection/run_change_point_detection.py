#!/usr/bin/env python3

"""Demonstrate change point detection on a downsized HDF5 file.

Loads "sampled_intermediate_data.hdf5", extracts datasets, runs
`change_point_detection`, and prints the results.
"""

from __future__ import annotations

import logging
from pathlib import Path
import argparse
import h5py
import numpy as np

from flowanalyzer.changepoint_detection.change_point_detection import change_point_detection
from flowanalyzer.changepoint_detection.config import DetectionParams, NDIM_2D

logger = logging.getLogger(__name__)


def extract_value_timestamp(dataset: h5py.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, timestamps)`` arrays extracted from an HDF5 dataset.

    Supports HDF5 compound dtype with fields ``"value"`` and ``"timestamp"``.
    Preserves the shape of the 'value' field (e.g., if value is (8, 205),
    result is (N, 8, 205)).

    Falls back to a 2D numeric array with at least two columns where column 0 is
    the value and column 1 is the timestamp.

    Args:
        dataset: An HDF5 dataset expected to be either a compound dtype containing
            ``value`` and ``timestamp`` fields, or a 2D numeric array with at
            least two columns ``[value, timestamp, ...]``.

    Returns:
        A tuple ``(values, timestamps)`` where:
        - values is an np.ndarray of shape (N, ...)
        - timestamps is a 1D np.ndarray of shape (N,)
    """
    data = dataset[...]
    names = getattr(dataset.dtype, "names", None)

    if names and ("value" in names and "timestamp" in names):
        timestamps = np.asarray(data["timestamp"], dtype=float).reshape(-1)

        val_data = data["value"]

        values = np.asarray(val_data, dtype=float)

        if values.shape[0] != timestamps.shape[0]:
            raise ValueError(
                f"Shape mismatch: values.shape[0]={values.shape[0]} != "
                f"timestamps.shape[0]={timestamps.shape[0]}"
            )

        return values, timestamps

    arr = np.asarray(data)
    if arr.ndim == NDIM_2D and arr.shape[1] >= 2:
        values = np.asarray(arr[:, 0], dtype=float)
        timestamps = np.asarray(arr[:, 1], dtype=float).reshape(-1)
        return values, timestamps

    raise ValueError(
        f"Dataset {dataset.name} must have 'value' and 'timestamp' fields or >=2 columns"
    )


def _short_record_str(record: dict) -> str:
    """Format a concise summary of a detection record.
    
    Args:
        record: A dict representing a change point candidate or selection record, expected to contain at least 'index' and optionally 'timestamp', along with other metadata fields.

    Returns:
        A concise string summarizing the record, including index, timestamp (if present), and any relevant metadata such as feature/mode/axis.
    """
    idx = record.get("index")
    ts = record.get("timestamp")
    mode = record.get("mode")
    feat_idx = record.get("feature_index")
    matrix_idx = record.get("matrix_index")
    row_idx = record.get("row_index")
    col_idx = record.get("col_index")
    axis = record.get("axis")

    def _fmt_num(x, fmt):
        try:
            return fmt.format(float(x))
        except Exception:
            return "n/a"

    ts_s = _fmt_num(ts, "{:.3f}")
    extra = None
    if matrix_idx is not None:
        extra = f"(i,j)={tuple(matrix_idx)}"
    elif feat_idx is not None:
        extra = f"feat={feat_idx}"
    elif row_idx is not None:
        extra = f"row={row_idx}"
    elif col_idx is not None:
        extra = f"col={col_idx}"

    parts = [f"idx={idx}", f"ts={ts_s}"]
    if extra:
        parts.append(extra)
    if mode:
        parts.append(f"mode={mode}")
    if axis:
        parts.append(f"axis={axis}")

    return " ".join(parts)


def _process_dataset(
    dataset: h5py.Dataset,
    name: str,
    detect_params: DetectionParams | None = None,
) -> None:
    """Extract values/timestamps, run detection, and print summaries.

    Args:
        dataset: HDF5 dataset to process.
        name: Name/path of the dataset (for logging).
        detect_params: Optional DetectionParams to use for change point detection.
    """
    try:
        values, timestamps = extract_value_timestamp(dataset)
    except Exception as e:
        logger.error(f"Failed to extract from '{name}': {e}")
        return

    n_total = int(values.shape[0])

    n_valid_elements = int(np.count_nonzero(~np.isnan(values)))
    
    logger.info(f"\n=== {name} ===")
    logger.info(
        f"Samples: total_rows={n_total}, valid_elements={n_valid_elements}, "
        f"values.shape={tuple(values.shape)}, timestamps.shape={tuple(timestamps.shape)}"
    )

    try:
        dp = detect_params
        selected, passed = change_point_detection(
            samples=values,
            timestamps=timestamps,
            detect_params=dp,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"change_point_detection failed for '{name}': {e}")
        return

    pelt_meta = None
    for src in (passed, selected):
        if src:
            pelt_meta = src[0].get("pelt_meta")
            if pelt_meta:
                break
    
    if pelt_meta:
        pm = pelt_meta
        logger.info(
            "PELT diagnostics: "
            f"algo={pm.get('algo')}, n={pm.get('n')}, "
            f"min_size={pm.get('min_size')}, penalty={pm.get('penalty')}, jump={pm.get('jump')}, "
            f"cp_count={pm.get('cp_count')}"
        )
    else:
        logger.info("PELT diagnostics: n/a (no candidates)")

    logger.info(f"Selected ({len(selected)}): final picks after separation")
    for r in selected:
        ks_p = r.get("ks_pvalue")
        ks_stat = r.get("ks_stat")
        axis = r.get("axis")
        
        delta = r.get("ks_delta_mean", r.get("delta_mean"))
        pval = ks_p if isinstance(ks_p, (int, float)) else float(ks_p)
        stat = ks_stat if isinstance(ks_stat, (int, float)) else float(ks_stat)
        
        base_str = _short_record_str(r)
        metrics = f"| KS: stat={stat:.4f} p={pval:.4g} delta={float(delta):.4f}"
        
        if axis:
            point_val = r.get("point_value", float("nan"))
            others_mean = r.get("others_mean", float("nan"))
            others_size = r.get("others_size", 0)
            logger.info(f" - {base_str} {metrics} | point={float(point_val):.4f} others_mean={float(others_mean):.4f} | others_size={int(others_size)}")
        else:
            lsz = r.get("left_size")
            rsz = r.get("right_size")
            logger.info(f" - {base_str} {metrics} | window sizes L={lsz} R={rsz}")

    logger.info(f"Passed ({len(passed)}): KS-passed candidates (pre-selection)")
    for r in passed:
        ks_p = r.get("ks_pvalue")
        ks_stat = r.get("ks_stat")
        axis = r.get("axis")
        
        delta = r.get("ks_delta_mean", r.get("delta_mean"))
        pval = ks_p if isinstance(ks_p, (int, float)) else float(ks_p)
        stat = ks_stat if isinstance(ks_stat, (int, float)) else float(ks_stat)

        base_str = _short_record_str(r)
        metrics = f"| KS: stat={stat:.4f} p={pval:.4g} delta={float(delta):.4f}"

        if axis:
            point_val = r.get("point_value", float("nan"))
            others_mean = r.get("others_mean", float("nan"))
            others_size = r.get("others_size", 0)
            logger.info(f" - {base_str} {metrics} | point={float(point_val):.4f} others_mean={float(others_mean):.4f} | others_size={int(others_size)}")
        else:
            lsz = r.get("left_size")
            rsz = r.get("right_size")
            logger.info(f" - {base_str} {metrics} | window sizes L={lsz} R={rsz}")


def main(argv: list[str] | None = None):
    """Main entry point.

    Parses command-line arguments, opens the specified HDF5 file, iterates over
    datasets, and processes each one with change point detection.

    Args:
        argv: Command-line arguments to parse. If None, uses sys.argv[1:].

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Run CPD on HDF5")
    parser.add_argument("--file", type=str, help="Input HDF5 file")
    parser.add_argument("--debug", action="store_true", help="Enable debug prints")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    fpath = Path(args.file)
    if not fpath.exists():
        logger.error(f"File not found: {fpath}")
        return

    test_detect_params = DetectionParams(
        ks_window=3,
        ks_alpha=0.3,
        min_size=2,
        penalty=0.01,
        min_distance=0,
        min_time_sep=None,
        fallback_n_bkps=1,
        return_all=False,
        strategy="pvalue",
        return_full_records=True,
    )

    logger.info(f"Opening {fpath}...")
    with h5py.File(fpath, "r") as f:
        def _iter_datasets(obj: h5py.Group, prefix: str = ""):
            for name, item in obj.items():
                path = f"{prefix}{name}" if prefix == "" else f"{prefix}/{name}"
                if isinstance(item, h5py.Dataset):
                    yield path, item
                elif isinstance(item, h5py.Group):
                    yield from _iter_datasets(item, prefix=path)

        collected = list(_iter_datasets(f))
        if not collected:
            logger.warning("No HDF5 datasets found (only groups present).")
            return

        logger.info(f"Found datasets: {[name for name, _ in collected]}")

        for ds_name, ds in collected:
            _process_dataset(ds, ds_name, detect_params=test_detect_params)


if __name__ == "__main__":
    raise SystemExit(main([
        "--file", "path_to_intermediate_data",
    ]))

