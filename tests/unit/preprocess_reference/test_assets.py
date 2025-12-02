"""Unit tests for preprocess_reference assets using real functions and temporary files."""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from dagster import build_op_context

from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.preprocess_reference import assets
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    LoadRawReferencesConfig,
    TimeWindowConfig,
)
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup

# ----------------------------- Real Resources with Temp Files ----------------------------- #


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
    file_path = storage_path / "Foster_reference.csv"
    df.to_csv(file_path, index=False)
    storage = LocalDataStorage(base_path=str(storage_path))
    expected_groups = {"foster_reference_water", "foster_reference_oil", "foster_reference_gas"}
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
        property(lambda self: "10_job_preprocess_reference"),
        raising=False,
    )
    # Spy logger to ensure info statements executed (not strictly needed, but keeps parity)
    info_spy = MagicMock()
    monkeypatch.setattr(context.log, "info", info_spy)
    context._info_spy = info_spy
    return context


@pytest.fixture
def align_cfg():
    return AlignTimeConfig(
        time_window=TimeWindowConfig(), compute_unix_timestamp=ComputeUnixTimestampConfig()
    )


# ----------------------------- Tests Using Real Functions ----------------------------- #


def test_reference_raw_real(seed_reference_files, ctx):
    groups_meta = seed_reference_files[1]
    raw = assets.reference_raw(ctx, config=LoadRawReferencesConfig())
    assert set(raw.keys()) == groups_meta["expected_groups"]
    assert all(isinstance(g, ReferenceDataGroup) for g in raw.values())


def test_time_alignment_and_flow_chain(seed_reference_files, ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    for g in aligned.values():
        assert "time" in g.data.columns
        assert "unix_timestamp" in g.data.columns
        # unix timestamps should be ints seconds
        assert pd.api.types.is_integer_dtype(aligned[next(iter(aligned))].data["unix_timestamp"])

    standardized = assets.reference_standardized(ctx, aligned)
    for g in standardized.values():
        assert "volume" in g.data.columns  # renamed second column

    filtered = assets.reference_filtered(ctx, standardized)
    # Filtering may do nothing (default config); ensure shape > 0
    for name, g in filtered.items():
        assert not g.data.empty

    flow_calc = assets.reference_flow_calculated(ctx, filtered)
    for name, df in flow_calc.items():
        # flowrate might have fewer rows due to diff + interval validation
        if not df.empty:
            assert "flowrate" in df.columns

    grouped = assets.reference_grouped(ctx, flow_calc)
    # Default GroupConfig has no grouping -> returns original names
    assert set(grouped.keys()) == set(flow_calc.keys())


def test_reference_output_writes_files(seed_reference_files, ctx, align_cfg, resources):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    standardized = assets.reference_standardized(ctx, aligned)
    filtered = assets.reference_filtered(ctx, standardized)
    flow_calc = assets.reference_flow_calculated(ctx, filtered)
    grouped = assets.reference_grouped(ctx, flow_calc)
    assets.reference_output(ctx, grouped, CleanedReferenceOutputConfig())
    out_storage: LocalDataStorage = resources["reference_output_storage"]
    # Expect files under job_name/cleaned_reference
    cleaned_dir = Path(out_storage.base_path) / "10_job_preprocess_reference" / "cleaned_reference"
    assert cleaned_dir.exists()
    written = list(cleaned_dir.glob("*.parquet"))
    assert len(written) >= 1
    # Basic validation: parquet file can be read
    import pyarrow.parquet as pq  # type: ignore

    table = pq.read_table(written[0])
    assert "time" in table.column_names


def test_no_files_raises(resources, tmp_path, monkeypatch):
    """Verify that referencing an empty directory raises FileNotFoundError."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    resources_override = dict(resources)
    resources_override["reference_storage"] = LocalDataStorage(base_path=str(empty_dir))
    context = build_op_context(resources=resources_override)
    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "10_job_preprocess_reference"),
        raising=False,
    )
    with pytest.raises(FileNotFoundError):
        assets.reference_raw(context, LoadRawReferencesConfig())
