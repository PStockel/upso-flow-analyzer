"""Unit tests for preprocess_reference ops using real functions and temporary files."""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pyarrow.parquet as pq
import pytest

from dagster import build_op_context
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    LoadRawReferencesConfig,
    TimeWindowConfig,
    WellFilterConfig,
)
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup
from flowanalyzer.preprocess_reference.ops.preprocessing import (
    align_time_reference_op,
    calculate_flow_op,
    filter_reference_op,
    load_raw_reference_op,
    save_reference_output_op,
    segment_reference_op,
    standardize_reference_op,
)

# ----------------------------- Real Resources with Temp Files ----------------------------- #


reference_file_name = "reference"


@pytest.fixture
def seed_reference_files(tmp_path) -> tuple[LocalDataStorage, dict]:
    """Create a temporary CSV containing time + phase volume columns for water/oil/gas.
    Returns storage and expected group names derived from config indices.
    """
    storage_path = tmp_path / "raw"
    storage_path.mkdir()
    # Minimal time series within default time window
    times = [
        "2025-07-01 00:00:00",
        "2025-07-01 00:10:00",
        "2025-07-01 00:20:00",
        "2025-07-01 00:30:00",
    ]
    df = pd.DataFrame(
        {
            "datetime": times,
            "water": [100.0, 110.0, 125.0, 140.0],  # cumulative volumes
            "oil": [50.0, 55.0, 60.0, 66.0],
            "gas": [10.0, 12.0, 15.0, 17.0],
        }
    )
    file_path = storage_path / (reference_file_name + ".csv")
    df.to_csv(file_path, index=False)
    storage = LocalDataStorage(base_path=str(storage_path))
    expected_groups = {"reference_water", "reference_oil", "reference_gas"}
    return storage, {"expected_groups": expected_groups, "raw_file": file_path}


@pytest.fixture
def output_storage(tmp_path) -> LocalDataStorage:
    out_path = tmp_path / "out"
    out_path.mkdir()
    return LocalDataStorage(base_path=str(out_path))


@pytest.fixture
def resources(seed_reference_files, output_storage):
    storage, _ = seed_reference_files
    return {"reference_storage": storage, "reference_output_storage": output_storage}


@pytest.fixture
def ctx(resources, monkeypatch):
    context = build_op_context(resources=resources)
    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "10_job_preprocess_reference_ops"),
        raising=False,
    )
    # Spy logger to ensure info statements executed
    info_spy = MagicMock()
    monkeypatch.setattr(context.log, "info", info_spy)
    context._info_spy = info_spy
    return context


@pytest.fixture
def align_cfg():
    return AlignTimeConfig(
        time_window=TimeWindowConfig(), compute_unix_timestamp=ComputeUnixTimestampConfig()
    )


@pytest.fixture
def well_filter_cfg():
    return WellFilterConfig()


@pytest.fixture
def output_cfg():
    return CleanedReferenceOutputConfig()


# ----------------------------- Tests Using Real Functions ----------------------------- #


def test_load_raw_reference_op(seed_reference_files, ctx):
    """Test loading raw reference data from CSV files."""
    groups_meta = seed_reference_files[1]
    raw = load_raw_reference_op(
        ctx, config=LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    assert set(raw.keys()) == groups_meta["expected_groups"]
    assert all(isinstance(g, ReferenceDataGroup) for g in raw.values())


def test_align_time_reference_op(seed_reference_files, ctx, align_cfg):
    """Test time alignment operation."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)

    assert isinstance(aligned, dict)
    for name, g in aligned.items():
        assert isinstance(g, ReferenceDataGroup)
        assert "time" in g.data.columns
        assert "unix_timestamp" in g.data.columns
        # unix timestamps should be int seconds
        assert pd.api.types.is_integer_dtype(g.data["unix_timestamp"])


def test_standardize_reference_op(seed_reference_files, ctx, align_cfg):
    """Test standardization operation."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    standardized = standardize_reference_op(ctx, aligned)

    assert isinstance(standardized, dict)
    for name, g in standardized.items():
        assert isinstance(g, ReferenceDataGroup)
        assert "volume" in g.data.columns  # renamed second column
        assert not g.data.empty


def test_filter_reference_op(seed_reference_files, ctx, align_cfg):
    """Test filtering operation."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    standardized = standardize_reference_op(ctx, aligned)
    filtered = filter_reference_op(ctx, standardized)

    assert isinstance(filtered, dict)
    for name, g in filtered.items():
        assert isinstance(g, ReferenceDataGroup)
        assert not g.data.empty


def test_calculate_flow_op(seed_reference_files, ctx, align_cfg):
    """Test flow calculation operation."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    standardized = standardize_reference_op(ctx, aligned)
    filtered = filter_reference_op(ctx, standardized)
    flow_calc = calculate_flow_op(ctx, filtered)

    assert isinstance(flow_calc, dict)
    for name, df in flow_calc.items():
        assert isinstance(df, pd.DataFrame)
        # flowrate might have fewer rows due to diff + interval validation
        if not df.empty:
            assert "flowrate" in df.columns


def test_segment_reference_op(seed_reference_files, ctx, align_cfg, well_filter_cfg):
    """Test segmentation operation."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    standardized = standardize_reference_op(ctx, aligned)
    filtered = filter_reference_op(ctx, standardized)
    flow_calc = calculate_flow_op(ctx, filtered)
    segmented = segment_reference_op(ctx, flow_calc, well_filter_cfg)

    assert isinstance(segmented, dict)
    for name, df in segmented.items():
        assert isinstance(df, pd.DataFrame)


def test_save_reference_output_op(
    seed_reference_files, ctx, align_cfg, well_filter_cfg, output_cfg, resources
):
    """Test saving processed reference data to storage."""
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    standardized = standardize_reference_op(ctx, aligned)
    filtered = filter_reference_op(ctx, standardized)
    flow_calc = calculate_flow_op(ctx, filtered)
    segmented = segment_reference_op(ctx, flow_calc, well_filter_cfg)
    save_reference_output_op(ctx, segmented, output_cfg)

    out_storage: LocalDataStorage = resources["reference_output_storage"]
    # Expect files under job_name/cleaned_reference
    cleaned_dir = (
        Path(out_storage.base_path) / "10_job_preprocess_reference_ops" / "cleaned_reference"
    )
    assert cleaned_dir.exists()
    written = list(cleaned_dir.glob("*.parquet"))
    assert len(written) >= 1

    table = pq.read_table(written[0])
    assert "time" in table.column_names


def test_complete_pipeline_chain(
    seed_reference_files, ctx, align_cfg, well_filter_cfg, output_cfg, resources
):
    """Test complete preprocessing pipeline from load to save."""
    # Step 1: Load
    raw = load_raw_reference_op(ctx, LoadRawReferencesConfig(filter_string=reference_file_name))
    assert len(raw) == 3  # water, oil, gas

    # Step 2: Align time
    aligned = align_time_reference_op(ctx, raw, align_cfg)
    for g in aligned.values():
        assert "unix_timestamp" in g.data.columns

    # Step 3: Standardize
    standardized = standardize_reference_op(ctx, aligned)
    for g in standardized.values():
        assert "volume" in g.data.columns

    # Step 4: Filter
    filtered = filter_reference_op(ctx, standardized)
    assert len(filtered) > 0

    # Step 5: Calculate flow
    flow_calc = calculate_flow_op(ctx, filtered)
    assert len(flow_calc) > 0

    # Step 6: Segment
    segmented = segment_reference_op(ctx, flow_calc, well_filter_cfg)
    assert len(segmented) > 0

    # Step 7: Save
    save_reference_output_op(ctx, segmented, output_cfg)

    # Verify output files exist
    out_storage: LocalDataStorage = resources["reference_output_storage"]
    cleaned_dir = (
        Path(out_storage.base_path) / "10_job_preprocess_reference_ops" / "cleaned_reference"
    )
    assert cleaned_dir.exists()
    written = list(cleaned_dir.glob("*.parquet"))
    assert len(written) >= 1


def test_load_raw_reference_op_no_files_raises(tmp_path, monkeypatch):
    """Verify that referencing an empty directory raises FileNotFoundError."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    resources_override = {
        "reference_storage": LocalDataStorage(base_path=str(empty_dir)),
        "reference_output_storage": LocalDataStorage(base_path=str(output_dir)),
    }
    context = build_op_context(resources=resources_override)
    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "10_job_preprocess_reference_ops"),
        raising=False,
    )
    with pytest.raises(FileNotFoundError):
        load_raw_reference_op(context, LoadRawReferencesConfig())
