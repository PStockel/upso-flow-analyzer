"""Unit tests for preprocess_reference ops using real functions and temporary files."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from flowanalyzer.reference.core.dataclasses import ReferenceDataGroup

from dagster import build_op_context
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.reference.configs import (
    AlignTimeConfig,
    CalculateFlowConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    FilterConfig,
    LoadRawReferencesConfig,
    StandardizeConfig,
    TimeWindowConfig,
    WellFilterConfig,
)
from flowanalyzer.reference.ops import preprocess_reference

# ----------------------------- Fixtures ----------------------------- #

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
    """Create temporary output storage."""
    out_path = tmp_path / "out"
    out_path.mkdir()
    return LocalDataStorage(base_path=str(out_path))


@pytest.fixture
def resources(seed_reference_files, output_storage):
    """Create resources dictionary for ops."""
    storage, _ = seed_reference_files
    return {"reference_storage": storage, "reference_output_storage": output_storage}


@pytest.fixture
def ctx(resources):
    """Create op execution context."""
    context = build_op_context(resources=resources)
    return context


@pytest.fixture
def align_cfg():
    """Create alignment configuration."""
    return AlignTimeConfig(
        time_window=TimeWindowConfig(), compute_unix_timestamp=ComputeUnixTimestampConfig()
    )


@pytest.fixture
def standardize_cfg():
    """Create standardization configuration."""
    return StandardizeConfig()


@pytest.fixture
def filter_cfg():
    """Create filter configuration."""
    return FilterConfig()


@pytest.fixture
def calculate_flow_cfg():
    """Create flow calculation configuration."""
    return CalculateFlowConfig()


@pytest.fixture
def well_filter_cfg():
    """Create well filter configuration."""
    return WellFilterConfig()


@pytest.fixture
def output_cfg():
    """Create output configuration."""
    return CleanedReferenceOutputConfig()


# ----------------------------- Tests ----------------------------- #


def test_load_raw_reference_op(seed_reference_files, ctx):
    """Test load_raw_reference_op loads data correctly."""
    groups_meta = seed_reference_files[1]
    raw = preprocess_reference.load_raw_reference_op(
        ctx, config=LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    assert set(raw.keys()) == groups_meta["expected_groups"]
    assert all(isinstance(g, ReferenceDataGroup) for g in raw.values())


def test_align_time_reference_op(seed_reference_files, ctx, align_cfg):
    """Test align_time_reference_op adds time and unix_timestamp columns."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)

    for g in aligned.values():
        assert "time" in g.data.columns
        assert "unix_timestamp" in g.data.columns
        # unix timestamps should be integer seconds
        assert pd.api.types.is_integer_dtype(g.data["unix_timestamp"])


def test_standardize_reference_op(seed_reference_files, ctx, align_cfg, standardize_cfg):
    """Test standardize_reference_op standardizes column names and units."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)
    standardized = preprocess_reference.standardize_reference_op(
        ctx, reference_time_aligned=aligned, config=standardize_cfg
    )

    for g in standardized.values():
        assert "volume" in g.data.columns  # renamed second column


def test_filter_reference_op(seed_reference_files, ctx, align_cfg, standardize_cfg, filter_cfg):
    """Test filter_reference_op filters data correctly."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)
    standardized = preprocess_reference.standardize_reference_op(
        ctx, reference_time_aligned=aligned, config=standardize_cfg
    )
    filtered = preprocess_reference.filter_reference_op(
        ctx, reference_standardized=standardized, config=filter_cfg
    )

    # Filtering may do nothing (default config); ensure shape > 0
    for name, g in filtered.items():
        assert not g.data.empty


def test_calculate_flow_op(
    seed_reference_files, ctx, align_cfg, standardize_cfg, filter_cfg, calculate_flow_cfg
):
    """Test calculate_flow_op calculates flow rates correctly."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)
    standardized = preprocess_reference.standardize_reference_op(
        ctx, reference_time_aligned=aligned, config=standardize_cfg
    )
    filtered = preprocess_reference.filter_reference_op(
        ctx, reference_standardized=standardized, config=filter_cfg
    )
    flow_calc = preprocess_reference.calculate_flow_op(
        ctx, reference_filtered=filtered, config=calculate_flow_cfg
    )

    for name, df in flow_calc.items():
        # flowrate might have fewer rows due to diff + interval validation
        if not df.empty:
            assert "flowrate" in df.columns


def test_segment_reference_op(
    seed_reference_files,
    ctx,
    align_cfg,
    standardize_cfg,
    filter_cfg,
    calculate_flow_cfg,
    well_filter_cfg,
):
    """Test segment_reference_op segments data correctly."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)
    standardized = preprocess_reference.standardize_reference_op(
        ctx, reference_time_aligned=aligned, config=standardize_cfg
    )
    filtered = preprocess_reference.filter_reference_op(
        ctx, reference_standardized=standardized, config=filter_cfg
    )
    flow_calc = preprocess_reference.calculate_flow_op(
        ctx, reference_filtered=filtered, config=calculate_flow_cfg
    )
    segmented = preprocess_reference.segment_reference_op(
        ctx, reference_flow_calculated=flow_calc, config=well_filter_cfg
    )

    assert isinstance(segmented, dict)
    # Should have at least some data
    assert len(segmented) > 0


def test_save_reference_output_op(
    seed_reference_files,
    ctx,
    align_cfg,
    standardize_cfg,
    filter_cfg,
    calculate_flow_cfg,
    well_filter_cfg,
    output_cfg,
    resources,
):
    """Test save_reference_output_op saves files correctly."""
    raw = preprocess_reference.load_raw_reference_op(
        ctx, LoadRawReferencesConfig(filter_string=reference_file_name)
    )
    aligned = preprocess_reference.align_time_reference_op(ctx, reference_raw=raw, config=align_cfg)
    standardized = preprocess_reference.standardize_reference_op(
        ctx, reference_time_aligned=aligned, config=standardize_cfg
    )
    filtered = preprocess_reference.filter_reference_op(
        ctx, reference_standardized=standardized, config=filter_cfg
    )
    flow_calc = preprocess_reference.calculate_flow_op(
        ctx, reference_filtered=filtered, config=calculate_flow_cfg
    )
    segmented = preprocess_reference.segment_reference_op(
        ctx, reference_flow_calculated=flow_calc, config=well_filter_cfg
    )
    preprocess_reference.save_reference_output_op(
        ctx, reference_segmented=segmented, config=output_cfg
    )

    out_storage: LocalDataStorage = resources["reference_output_storage"]
    # When invoking op directly (not through job), job_name is empty
    # so files are saved to base_path/cleaned_reference (not base_path/job_name/cleaned_reference)
    cleaned_dir = Path(out_storage.base_path) / "cleaned_reference"
    assert cleaned_dir.exists()
    written = list(cleaned_dir.glob("*.parquet"))
    assert len(written) >= 1

    # Verify file contents
    table = pq.read_table(written[0])
    assert "time" in table.column_names


def test_no_files_raises(resources, tmp_path):
    """Verify that referencing an empty directory raises FileNotFoundError."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    resources_override = dict(resources)
    resources_override["reference_storage"] = LocalDataStorage(base_path=str(empty_dir))
    context = build_op_context(resources=resources_override)

    with pytest.raises(FileNotFoundError):
        preprocess_reference.load_raw_reference_op(context, LoadRawReferencesConfig())
