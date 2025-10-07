from unittest.mock import MagicMock

import pandas as pd
import pytest
from dagster import build_op_context

from flowanalyzer.preprocess_reference import assets
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    LoadRawReferencesConfig,
    TimeWindowConfig,
)
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup


# ----------------------------- Dummy Structures ----------------------------- #
class DummyGroup(ReferenceDataGroup):  # subclass to satisfy type check while keeping name
    pass


class DummyStorage:
    def __init__(self, base_path: str):
        self.base_path = base_path


# ----------------------------- Shared Fixtures ----------------------------- #
@pytest.fixture
def resources(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    out_dir.mkdir()
    return {
        "reference_storage": DummyStorage(base_path=str(raw_dir)),
        "reference_output_storage": DummyStorage(base_path=str(out_dir)),
    }


@pytest.fixture
def ctx(resources, monkeypatch):
    context = build_op_context(resources=resources)
    # Provide job_name property expected by output asset
    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "unit_test_job"),
        raising=False,
    )
    # Spy logger
    info_spy = MagicMock()
    monkeypatch.setattr(context.log, "info", info_spy)
    context._log_info_spy = info_spy
    return context


@pytest.fixture
def sample_raw_groups():
    return {
        "alpha": ReferenceDataGroup(
            pd.DataFrame({"time": [1, 2, 3], "volume": [10.0, 25.0, 55.0]}), unit="bbl"
        ),
        "beta": ReferenceDataGroup(
            pd.DataFrame({"time": [2, 4, 6], "volume": [5.0, 15.0, 27.0]}), unit="bbl"
        ),
    }


# ----------------------------- Auto Monkeypatch ---------------------------- #
@pytest.fixture(autouse=True)
def patch_asset_dependencies(monkeypatch, sample_raw_groups):
    """Patch lower-level functions so assets operate on lightweight dummy groups.
    This isolates asset glue logic without depending on real IO/processing.
    """

    # load_raw_reference_files returns our dummy groups
    monkeypatch.setattr(
        assets,
        "load_raw_reference_files",
        lambda reference_storage, config, logger: sample_raw_groups,
    )

    # align_time_reference_data: add unix_timestamp column simple transformation
    def _align(reference_group: ReferenceDataGroup, align_time_config, logger):
        df = reference_group.data.copy()
        df["unix_timestamp"] = df["time"] * 600  # synthetic seconds spacing
        return ReferenceDataGroup(df, reference_group.unit)

    monkeypatch.setattr(assets, "align_time_reference_data", _align)

    # standardize_reference_data: lowercase columns
    def _standardize(reference_group: ReferenceDataGroup, standardize_config, logger):
        df = reference_group.data.copy()
        df.columns = [c.lower() for c in df.columns]
        return ReferenceDataGroup(df, reference_group.unit)

    monkeypatch.setattr(assets, "standardize_reference_data", _standardize)

    # filter_reference_data: keep every second row
    def _filter(reference_group: ReferenceDataGroup, filter_config, logger):
        df = reference_group.data.iloc[::2].reset_index(drop=True)
        return ReferenceDataGroup(df, reference_group.unit)

    monkeypatch.setattr(assets, "filter_reference_data", _filter)

    # calculate_flow: diff volume/time to hourly flowrate
    def _calc(reference_group: ReferenceDataGroup, calculate_flow_config, logger):
        df = reference_group.data.copy()
        if df.shape[0] > 1:
            dt = df["time"].diff()
            dv = df["volume"].diff()
            df["flowrate"] = (dv / dt) * 3600
            df = df.iloc[1:].reset_index(drop=True)  # drop first NA diff
        return df  # Asset expects plain DataFrame now

    monkeypatch.setattr(assets, "calculate_flow", _calc)

    # group_reference_data: create single grouped dataset per input
    def _group(reference_data, grouping_config, prefix, logger):
        return {f"{prefix}_group": reference_data}

    monkeypatch.setattr(assets, "group_reference_data", _group)

    # save_reference_data spy
    save_calls = {}

    def _save(data_storage, reference_data_dict, file_extension, logger, job_name):
        save_calls["called"] = True
        save_calls["count"] = len(reference_data_dict)
        save_calls["job_name"] = job_name

    monkeypatch.setattr(assets, "save_reference_data", _save)

    yield save_calls


# ----------------------------- Tests: Asset Chain -------------------------- #


def test_reference_raw(ctx):
    out = assets.reference_raw(ctx, config=LoadRawReferencesConfig())
    assert set(out.keys()) == {"alpha", "beta"}
    assert all(isinstance(g, ReferenceDataGroup) for g in out.values())


@pytest.fixture
def align_cfg():
    return AlignTimeConfig(
        time_window=TimeWindowConfig(),
        compute_unix_timestamp=ComputeUnixTimestampConfig(),
    )


def test_reference_time_aligned(ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    for g in aligned.values():
        assert "unix_timestamp" in g.data.columns


def test_reference_standardized(ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    standardized = assets.reference_standardized(ctx, aligned)
    for g in standardized.values():
        assert all(c == c.lower() for c in g.data.columns)


def test_reference_filtered(ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    std = assets.reference_standardized(ctx, aligned)
    filtered = assets.reference_filtered(ctx, std)
    for name, g in filtered.items():
        assert g.data.shape[0] <= std[name].data.shape[0]


def test_reference_flow_calculated(ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    std = assets.reference_standardized(ctx, aligned)
    filtered = assets.reference_filtered(ctx, std)
    flow = assets.reference_flow_calculated(ctx, filtered)
    assert set(flow.keys()) == set(filtered.keys())
    for df in flow.values():
        if not df.empty:
            assert "flowrate" in df.columns


def test_reference_grouped(ctx, align_cfg):
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    std = assets.reference_standardized(ctx, aligned)
    filtered = assets.reference_filtered(ctx, std)
    flow = assets.reference_flow_calculated(ctx, filtered)
    grouped = assets.reference_grouped(ctx, flow)
    assert all(k.endswith("_group") for k in grouped)


def test_reference_output(ctx, patch_asset_dependencies, align_cfg):
    # Reconstruct chain minimal for output
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    std = assets.reference_standardized(ctx, aligned)
    filtered = assets.reference_filtered(ctx, std)
    flow = assets.reference_flow_calculated(ctx, filtered)
    grouped = assets.reference_grouped(ctx, flow)

    save_calls = patch_asset_dependencies  # from fixture yield
    assets.reference_output(ctx, grouped, CleanedReferenceOutputConfig())
    # Validate save was invoked
    assert save_calls.get("called") is True
    assert save_calls.get("count") == len(grouped)
    assert save_calls.get("job_name") == "unit_test_job"


def test_empty_pipeline_handles_no_data(ctx, monkeypatch, align_cfg):
    monkeypatch.setattr(
        assets,
        "load_raw_reference_files",
        lambda reference_storage, config, logger: {},
    )
    raw = assets.reference_raw(ctx, LoadRawReferencesConfig())
    assert raw == {}
    aligned = assets.reference_time_aligned(ctx, raw, align_cfg)
    assert aligned == {}
    std = assets.reference_standardized(ctx, aligned)
    assert std == {}
    filt = assets.reference_filtered(ctx, std)
    assert filt == {}
    flow = assets.reference_flow_calculated(ctx, filt)
    assert flow == {}
    grouped = assets.reference_grouped(ctx, flow)
    assert grouped == {}
    # output should still not error
    assets.reference_output(ctx, grouped, CleanedReferenceOutputConfig())
