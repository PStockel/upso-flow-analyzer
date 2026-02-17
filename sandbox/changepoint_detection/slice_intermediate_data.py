#!/usr/bin/env python3
"""Slice in intermediate data HDF5 file for testing"""

from __future__ import annotations

import argparse
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Iterable

import h5py
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SliceOptions:
    slice_group: str | None
    verbose: bool
    selected_datasets: set[str] | None
    do_slice: bool

    value_fraction: float
    value_mode: str
    value_field: str
    value_axis: int
    block_rows: int


def _copy_attrs(src: h5py.AttributeManager, dst: h5py.AttributeManager) -> None:
    """Copy HDF5 attributes from `src` to `dst` safely.

    Args:
        src: Source attribute manager to read attributes from.
        dst: Destination attribute manager to write attributes to.

    Returns:
        None

    Notes:
        Any attribute that cannot be copied logs a debug message and is skipped.
    """
    for k, v in src.items():
        try:
            dst[k] = v
        except Exception as e:
            logging.debug("Attribute copy failed for %s: %s", k, e)


def _dataset_creation_kwargs(
    dset: h5py.Dataset, target_shape: tuple[int, ...] | None = None
) -> dict:
    """Build keyword arguments for creating a destination dataset.

    Mirrors compression, chunking, and filters from the source dataset,
    optionally adjusting chunk sizes to fit a `target_shape`.

    Args:
        dset: Source HDF5 dataset whose properties should be mirrored.
        target_shape: Optional shape of the destination dataset used to
            clamp chunk sizes if rank matches.

    Returns:
        A dictionary of keyword arguments suitable for `create_dataset()`.
    """
    kwargs: dict = {}
    if dset.compression is not None:
        kwargs["compression"] = dset.compression
    if dset.compression_opts is not None:
        kwargs["compression_opts"] = dset.compression_opts
    if dset.shuffle is not None:
        kwargs["shuffle"] = dset.shuffle
    if dset.fletcher32 is not None:
        kwargs["fletcher32"] = dset.fletcher32
    if dset.chunks is not None:
        if target_shape is not None and len(dset.chunks) == len(target_shape):
            new_chunks = tuple(max(1, min(c, s)) for c, s in zip(dset.chunks, target_shape))
            kwargs["chunks"] = new_chunks
        else:
            kwargs["chunks"] = dset.chunks
    return kwargs


def _slice_indices(n: int, k: int, mode: str) -> np.ndarray | slice:
    """Compute indices for slicing along one axis.

    Args:
        n: Total length of the axis to slice.
        k: Number of elements to keep (clamped to `[0, n]`).
        mode: Selection strategy: "head" keeps first k, "stride" spreads
            k picks across `[0, n-1]`, "random" samples k unique indices.

    Returns:
        Either a Python slice (for "head") or a NumPy array of indices.

    Raises:
        ValueError: If `mode` is not one of {"head", "stride", "random"}.
    """
    if k <= 0:
        return np.empty((0,), dtype=np.int64)
    k = min(k, n)
    if mode == "head":
        return slice(0, k)
    if mode == "stride":
        if k == 1:
            return np.array([0], dtype=np.int64)
        return np.linspace(0, max(0, n - 1), num=k, dtype=np.int64)
    if mode == "random":
        return np.sort(np.random.choice(n, size=k, replace=False))
    raise ValueError(f"Unknown mode: {mode}")


def _keep_count(n: int, fraction: float) -> int:
    """Convert a fraction to a valid count for an axis of length `n`.

    Ensures at least one element when `fraction > 0`, and caps at `n`.

    Args:
        n: Axis length.
        fraction: Desired fraction of elements to keep.

    Returns:
        Number of elements to keep, in `[0, n]`.
    """
    if n <= 0:
        return 0
    if fraction >= 1.0:
        return n
    if fraction <= 0.0:
        return 1
    return max(1, int(math.floor(n * fraction)))


def _normalize_path(path: str) -> str:
    """Normalize an HDF5 path to be absolute (ensure leading slash).

    Args:
        path: Group or dataset path.

    Returns:
        Normalized absolute path string.
    """
    return path if path.startswith("/") else ("/" + path)


def _should_include_dataset(item_name: str, slice_group: str | None) -> bool:
    """Check whether a dataset should be included based on `slice_group`.

    Args:
        item_name: Absolute dataset path (e.g., "/group/dset").
        slice_group: Root group to include. If `None` or empty, include all.

    Returns:
        True if the dataset is inside `slice_group` or equals it.
    """
    if slice_group is None or slice_group == "":
        return True
    sg = _normalize_path(slice_group)
    return item_name == sg or item_name.startswith(sg + "/")


def _group_overlaps_slice_group(group_name: str, slice_group: str | None) -> bool:
    """Determine whether a group overlaps or contains `slice_group`.

    Args:
        group_name: Absolute group path being visited.
        slice_group: Target slice root. If `None` or empty, treat as all.

    Returns:
        True if `group_name` equals, is within, or contains `slice_group`.
    """
    if slice_group is None or slice_group == "":
        return True
    sg = _normalize_path(slice_group)
    return group_name == sg or group_name.startswith(sg + "/") or sg.startswith(group_name + "/")


def _iter_row_blocks(n_rows: int, block_rows: int) -> Iterable[tuple[int, int]]:
    """Yield `[start, end)` row ranges in blocks.

    Args:
        n_rows: Total number of rows.
        block_rows: Desired block size (clamped to at least 1).

    Returns:
        An iterator of `(i0, i1)` pairs covering `range(n_rows)`.
    """
    br = max(1, int(block_rows))
    for i0 in range(0, n_rows, br):
        yield i0, min(n_rows, i0 + br)


def _copy_dataset_scalar_or_small(src: h5py.Dataset, dst_group: h5py.Group, name: str) -> h5py.Dataset:
    """Copy a scalar or small dataset into `dst_group` directly.

    Args:
        src: Source dataset to read from.
        dst_group: Destination group where the dataset will be created.
        name: Name of the dataset to create under `dst_group`.

    Returns:
        The newly created destination dataset.
    """
    data = src[...]
    kwargs = _dataset_creation_kwargs(src, target_shape=getattr(data, "shape", None))
    dst = dst_group.create_dataset(name, data=data, dtype=src.dtype, **kwargs)
    _copy_attrs(src.attrs, dst.attrs)
    return dst


def _copy_plain_dataset_keep_rows_slice_cols(
    src: h5py.Dataset, dst_group: h5py.Group, name: str, options: SliceOptions
) -> None:
    """Copy a plain dataset, keeping rows and slicing columns.

    For 2D or higher datasets, keeps all rows (axis 0) and downsamples
    columns (axis 1) according to `options.value_fraction` and `options.value_mode`.
    For 1D datasets, copies as-is using blocked IO.

    Args:
        src: Source dataset to copy/slice.
        dst_group: Destination group for the created dataset.
        name: Destination dataset name.
        options: Slicing and copy configuration.

    Returns:
        None
    """
    if src.ndim == 0:
        _copy_dataset_scalar_or_small(src, dst_group, name)
        return

    if src.ndim < 2 or not options.do_slice or options.value_fraction >= 1.0:
        kwargs = _dataset_creation_kwargs(src, target_shape=tuple(src.shape))
        dst = dst_group.create_dataset(name, shape=src.shape, dtype=src.dtype, **kwargs)
        _copy_attrs(src.attrs, dst.attrs)
        if src.ndim == 1:
            n_rows = src.shape[0]
            for i0, i1 in _iter_row_blocks(n_rows, options.block_rows):
                dst[i0:i1] = src[i0:i1]
        else:
            dst[...] = src[...]
        return

    n_rows = int(src.shape[0])
    n_cols = int(src.shape[1])

    keep_cols = _keep_count(n_cols, options.value_fraction)
    col_idx = _slice_indices(n_cols, keep_cols, options.value_mode)

    target_shape = list(src.shape)
    target_shape[1] = keep_cols

    kwargs = _dataset_creation_kwargs(src, target_shape=tuple(target_shape))
    dst = dst_group.create_dataset(name, shape=tuple(target_shape), dtype=src.dtype, **kwargs)
    _copy_attrs(src.attrs, dst.attrs)

    for i0, i1 in _iter_row_blocks(n_rows, options.block_rows):
        dst[i0:i1, ...] = src[i0:i1, col_idx, ...]


def _is_compound(dtype: np.dtype) -> bool:
    """Return True if dtype is a compound (has named fields)."""
    return dtype.fields is not None


def _copy_compound_dataset_slice_value_field(
    src: h5py.Dataset, dst_group: h5py.Group, name: str, options: SliceOptions
) -> bool:
    """Copy a compound dataset, slicing only the array `value_field`.

    If the `value_field` is scalar per record, the dataset is copied as-is.
    Otherwise, only the axis `options.value_axis` inside that field is
    downsampled according to `options.value_fraction` and `options.value_mode`.

    Args:
        src: Source compound dataset.
        dst_group: Destination group for the created dataset.
        name: Destination dataset name.
        options: Slicing and copy configuration.

    Returns:
        True if this function handled the copy (i.e., dataset was compound
        and contained the target `value_field`), False otherwise.

    Raises:
        ValueError: If `options.value_axis` is out of range for the field's shape.
    """
    dt = src.dtype
    if dt.fields is None:
        return False
    if options.value_field not in dt.fields:
        return False

    value_dtype = dt.fields[options.value_field][0]
    if value_dtype.shape == ():
        kwargs = _dataset_creation_kwargs(src, target_shape=tuple(src.shape))
        dst = dst_group.create_dataset(name, shape=src.shape, dtype=dt, **kwargs)
        _copy_attrs(src.attrs, dst.attrs)

        if src.ndim == 0:
            dst[()] = src[()]
        else:
            n_rows = int(src.shape[0])
            for i0, i1 in _iter_row_blocks(n_rows, options.block_rows):
                dst[i0:i1, ...] = src[i0:i1, ...]
        return True

    if (not options.do_slice) or options.value_fraction >= 1.0:
        kwargs = _dataset_creation_kwargs(src, target_shape=tuple(src.shape))
        dst = dst_group.create_dataset(name, shape=src.shape, dtype=dt, **kwargs)
        _copy_attrs(src.attrs, dst.attrs)

        n_rows = int(src.shape[0]) if src.ndim >= 1 else 0
        for i0, i1 in _iter_row_blocks(n_rows, options.block_rows):
            dst[i0:i1, ...] = src[i0:i1, ...]
        return True

    vshape = list(value_dtype.shape)
    ax = options.value_axis
    if ax < 0:
        ax = len(vshape) + ax
    if ax < 0 or ax >= len(vshape):
        raise ValueError(f"--value-axis {options.value_axis} out of range for value shape {tuple(vshape)}")

    n = int(vshape[ax])
    keep = _keep_count(n, options.value_fraction)
    vidx = _slice_indices(n, keep, options.value_mode)

    new_fields: list[tuple] = []
    for field in dt.names:
        fdt = dt.fields[field][0]
        if field == options.value_field:
            new_shape = vshape.copy()
            new_shape[ax] = keep
            new_fields.append((field, fdt.base, tuple(new_shape)))
        else:
            new_fields.append((field, fdt))
    new_dt = np.dtype(new_fields)

    kwargs = _dataset_creation_kwargs(src, target_shape=tuple(src.shape))
    dst = dst_group.create_dataset(name, shape=src.shape, dtype=new_dt, **kwargs)
    _copy_attrs(src.attrs, dst.attrs)

    if src.ndim < 1:
        dst[()] = src[()]
        return True

    take_axis = src.ndim + ax

    n_rows = int(src.shape[0])
    for i0, i1 in _iter_row_blocks(n_rows, options.block_rows):
        chunk = src[i0:i1, ...]
        out = np.empty(chunk.shape, dtype=new_dt)

        for field in dt.names:
            if field != options.value_field:
                out[field] = chunk[field]

        v = chunk[options.value_field]
        out[options.value_field] = np.take(v, indices=vidx, axis=take_axis)

        dst[i0:i1, ...] = out

    return True


def _copy_or_slice_dataset(src: h5py.Dataset, dst_group: h5py.Group, name: str, options: SliceOptions) -> None:
    """Dispatch copy logic between compound-value slicing and plain slicing.

    Args:
        src: Source dataset.
        dst_group: Destination group.
        name: Destination dataset name.
        options: Slicing options controlling behavior.

    Returns:
        None
    """
    # Prefer compound-value slicing if applicable
    if _copy_compound_dataset_slice_value_field(src, dst_group, name, options):
        return

    # Otherwise treat as plain numeric/other dataset and slice axis 1 (columns) only
    _copy_plain_dataset_keep_rows_slice_cols(src, dst_group, name, options)


def _handle_group_item(name: str, src_group: h5py.Group, dst_group: h5py.Group, options: SliceOptions) -> None:
    """Create a destination group and recurse if within slice scope.

    Args:
        name: Basename of the group under `src_group`.
        src_group: Current source group being traversed.
        dst_group: Destination group to create children under.
        options: Copy/slice configuration, including `slice_group` and verbosity.

    Returns:
        None
    """
    overlaps = _group_overlaps_slice_group(src_group.name, options.slice_group)
    if not overlaps:
        if options.verbose:
            logger.info(f"[drop ] {src_group.name} (outside slice group)")
        return
    if options.verbose:
        logger.info(f"[group] {src_group.name}")
    new_group = dst_group.create_group(name)
    _copy_group_recursive(src_group, new_group, options)


def _handle_dataset_item(name: str, src_dataset: h5py.Dataset, dst_group: h5py.Group, options: SliceOptions) -> None:
    """Copy or slice a dataset if included by selection rules.

    Applies `slice_group` and `keep_only` filters before copying/slicing.

    Args:
        name: Basename of the dataset under its parent group.
        src_dataset: Source dataset to consider.
        dst_group: Destination group.
        options: Copy/slice configuration.

    Returns:
        None
    """
    if not _should_include_dataset(src_dataset.name, options.slice_group):
        if options.verbose:
            logger.info(f"[drop ] {src_dataset.name} (outside slice group)")
        return

    base_name = src_dataset.name.rsplit("/", 1)[-1]
    if options.selected_datasets is not None and base_name not in options.selected_datasets:
        if options.verbose:
            logger.info(f"[drop ] {src_dataset.name} (not in keep-only list)")
        return

    if options.verbose:
        shape_str = "x".join(map(str, src_dataset.shape)) if src_dataset.shape is not None else "(scalar)"
        logger.info(f"[dset ] {src_dataset.name} shape={shape_str} dtype={src_dataset.dtype}")

    _copy_or_slice_dataset(src_dataset, dst_group, name, options)


def _copy_group_recursive(src_group: h5py.Group, dst_group: h5py.Group, options: SliceOptions) -> None:
    """Recursively copy groups and datasets from `src_group` into `dst_group`.

    Respects `slice_group` boundaries and dataset selection.

    Args:
        src_group: Source group to traverse.
        dst_group: Destination group to populate.
        options: Copy/slice configuration.

    Returns:
        None
    """
    _copy_attrs(src_group.attrs, dst_group.attrs)

    for name, item in src_group.items():
        if isinstance(item, h5py.Group):
            _handle_group_item(name, item, dst_group, options)
        elif isinstance(item, h5py.Dataset):
            _handle_dataset_item(name, item, dst_group, options)
        else:
            if options.verbose:
                logger.info(f"[skip ] {getattr(item, 'name', name)} type={type(item)}")


def slice_hdf5(
    input_path: str,
    output_path: str,
    *,
    slice_group: str | None = "/result_data",
    overwrite: bool = False,
    verbose: bool = True,
    keep_only: set[str] | None = None,
    no_slice: bool = False,
    value_fraction: float = 0.395,
    value_mode: str = "stride",
    value_field: str = "value",
    value_axis: int = -1,
    block_rows: int = 1024,
) -> None:
    """Slice and copy an HDF5 file, keeping all rows and downsampling values.

    Copies selected groups/datasets from `input_path` into `output_path`,
    preserving attributes. For plain arrays, downsamples axis 1 (columns).
    For compound arrays, downsamples only the `value_field` axis.

    Args:
        input_path: Path to source HDF5 file.
        output_path: Path to destination HDF5 file to create.
        slice_group: Root group to include; `None` or empty keeps all.
        overwrite: If True, replace `output_path` if it exists.
        verbose: If True, print progress info.
        keep_only: Optional set of dataset base names to include under `slice_group`.
        no_slice: If True, copy datasets as-is without downsampling.
        value_fraction: Fraction of values to keep when slicing (0, 1].
        value_mode: Selection strategy: "head", "stride", or "random".
        value_field: Compound field name containing per-timestamp values.
        value_axis: Axis inside `value_field` to downsample (supports negative indices).
        block_rows: Row block size used for streaming copy/slice.

    Returns:
        None

    Raises:
        FileNotFoundError: If `input_path` does not exist.
        FileExistsError: If `output_path` exists and `overwrite` is False.
        ValueError: For invalid `value_fraction` when slicing.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if os.path.exists(output_path):
        if not overwrite:
            raise FileExistsError(f"Output file exists: {output_path} (use --overwrite)")
        os.remove(output_path)

    if not no_slice and not (0.0 < value_fraction <= 1.0):
        raise ValueError("--value-fraction must be in (0, 1] unless --no-slice is set")

    options = SliceOptions(
        slice_group=slice_group,
        verbose=verbose,
        selected_datasets=keep_only,
        do_slice=(not no_slice),
        value_fraction=value_fraction,
        value_mode=value_mode,
        value_field=value_field,
        value_axis=value_axis,
        block_rows=block_rows,
    )

    with h5py.File(input_path, "r") as src, h5py.File(output_path, "w") as dst:
        _copy_attrs(src.attrs, dst.attrs)
        _copy_group_recursive(src, dst, options)

    if verbose:
        insize = os.path.getsize(input_path)
        outsize = os.path.getsize(output_path)
        logger.info(f"Done. Input size={insize/1024:.1f} KiB, Output size={outsize/1024:.1f} KiB")


def _make_compound_dtype_example(value_shape: tuple[int, ...] | None) -> np.dtype:
    """Construct a sample compound dtype with an optional `value` array field.

    Args:
        value_shape: Shape of the `value` field; `None` or empty for scalar.

    Returns:
        A NumPy compound dtype with fields: `superloop`, `state`, `timestamp`, `value`.
    """
    fields = [
        ("superloop", np.int64),
        ("state", np.int64),
        ("timestamp", np.float64),
    ]
    if value_shape is None or len(value_shape) == 0:
        fields.append(("value", np.float64))
    else:
        fields.append(("value", np.float64, value_shape))
    return np.dtype(fields)


def _run_selftest_in_dir(tmpdir: str) -> None:
    """Run a local self-test generating and slicing a synthetic HDF5 file.

    Args:
        tmpdir: Directory in which to create temporary input/output files.

    Returns:
        None
    """
    src_path = os.path.join(tmpdir, "hdf5_col_slicer_selftest_src.hdf5")
    out_path = os.path.join(tmpdir, "hdf5_col_slicer_selftest_out.hdf5")

    with h5py.File(src_path, "w") as h5:
        h5.attrs["description"] = "Synthetic test file"
        g = h5.create_group("data")
        n = 25

        dt_scalar = _make_compound_dtype_example(None)
        ds1 = g.create_dataset("WATER_LIQUID_RATIO", shape=(n,), dtype=dt_scalar)
        arr = np.zeros(n, dtype=dt_scalar)
        arr["superloop"] = np.arange(n)
        arr["state"] = 2
        arr["timestamp"] = np.linspace(0.0, 10.0, n)
        arr["value"] = np.linspace(0.1, 0.9, n)
        ds1[...] = arr

        dt_big = _make_compound_dtype_example((2000,))  # "thousands of values per timestamp"
        ds2 = g.create_dataset("BIG_PER_TIMESTAMP", shape=(n,), dtype=dt_big)
        arr2 = np.zeros(n, dtype=dt_big)
        arr2["superloop"] = np.arange(n)
        arr2["state"] = 2
        arr2["timestamp"] = np.linspace(0.0, 10.0, n)
        arr2["value"] = np.random.rand(n, 2000)
        ds2[...] = arr2

        g.create_dataset("MATRIX_2D", data=np.random.rand(n, 3000))

    logger.info(f"Selftest source: {src_path}")
    slice_hdf5(
        src_path,
        out_path,
        slice_group="/data",
        overwrite=True,
        verbose=True,
        value_fraction=0.1,
        value_mode="stride",
        value_field="value",
        value_axis=-1,
        block_rows=8,
    )
    logger.info(f"Selftest output: {out_path}")


def _selftest(tmpdir: str | None = None) -> None:
    """Run the self-test in a provided directory or a temporary one.

    Args:
        tmpdir: Optional directory; if None, a temporary directory is used.

    Returns:
        None
    """
    if tmpdir is None:
        with tempfile.TemporaryDirectory() as td:
            _run_selftest_in_dir(td)
    else:
        _run_selftest_in_dir(tmpdir)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for slicing HDF5 intermediate data.

    Parses command-line options and invokes `slice_hdf5()` or self-test.

    Args:
        argv: Optional argument vector; if None, uses `sys.argv[1:]`.

    Returns:
        Process exit code: 0 on success, non-zero on error.
    """
    parser = argparse.ArgumentParser(
        description="Copy HDF5 but keep all timestamps (rows) and downsample values (columns / compound value field)."
    )
    parser.add_argument("input", nargs="?", help="Path to input .hdf5 file")
    parser.add_argument("output", nargs="?", help="Path to output .hdf5 file")

    parser.add_argument("--slice-group", type=str, default="/result_data",
                        help="Only include datasets under this group path; empty string keeps everything.")
    parser.add_argument("--keep-only", nargs="+", default=None,
                        help="Dataset base names to keep under --slice-group; others are dropped.")
    parser.add_argument("--no-slice", action="store_true", default=False,
                        help="Do not downsample; copy selected datasets as-is.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output file if it exists")
    parser.add_argument("--quiet", action="store_true", help="Reduce logging / prints")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (used for --value-mode random)")

    parser.add_argument("--value-fraction", type=float, default=0.395,
                        help="Fraction of per-timestamp values to keep (columns / value-field axis).")
    parser.add_argument("--value-mode", choices=["head", "stride", "random"], default="stride",
                        help="How to pick values: head, stride (stratified), random.")
    parser.add_argument("--value-field", type=str, default="value",
                        help="Compound field name that holds the per-timestamp value array.")
    parser.add_argument("--value-axis", type=int, default=-1,
                        help="Axis inside the value array to downsample (default: last axis).")
    parser.add_argument("--block-rows", type=int, default=1024,
                        help="Row block size for streaming copy/slice.")

    parser.add_argument("--selftest", action="store_true", help="Run a local self-test")

    args = parser.parse_args(argv)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO if not args.quiet else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    if args.seed is not None:
        np.random.seed(args.seed)

    if args.selftest:
        _selftest()
        return 0

    if not args.input or not args.output:
        logger.error("input and output file paths required")
        return 2

    keep_only = set(args.keep_only) if args.keep_only else None
    verbose = not args.quiet

    try:
        slice_hdf5(
            input_path=args.input,
            output_path=args.output,
            slice_group=(args.slice_group if args.slice_group != "" else None),
            overwrite=args.overwrite,
            verbose=verbose,
            keep_only=keep_only,
            no_slice=args.no_slice,
            value_fraction=args.value_fraction,
            value_mode=args.value_mode,
            value_field=args.value_field,
            value_axis=args.value_axis,
            block_rows=args.block_rows,
        )
        return 0
    except Exception as e:
        logger.error(f"error: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main([
        "path_to_your_original_hd5",
        "path_to_output",
        "--overwrite",
        "--slice-group", "/result_data",
        "--keep-only",
            "DOPPLER_VELOCITY",
            "DS_AMPLITUDES",
            "MEAN_GAS_VOID_FRACTION_DIR",
            "PHASE_DIFF_DIFF",
            "VOLUMEFLOW_LIQUID",
            "V_DOPPLER",
        "--value-fraction", "1.0",
        "--value-mode", "stride",
        "--value-field", "value",
        "--value-axis", "-1",
    ]))
