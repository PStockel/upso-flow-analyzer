"""Unit tests for fingerprint inference assets."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from dagster import build_op_context

import flowanalyzer.fingerprint.assets_inference as fp_assets_inference
from flowanalyzer.data.configs import (
    CleaningConfig,
    LoadMeasurementsConfig,
    SamplingConfig,
)
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig, ModelConfig
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from tests.unit.fingerprint.helper_classes import DummyModel, MockBscan

# ---------------- Fixtures ---------------- #


@pytest.fixture(scope="session")
def job_yaml():
    yaml_path = (
        Path(__file__).resolve().parents[3]
        / "configs"
        / "jobs"
        / "fingerprint"
        / "01_job_fingerprint_inference.yaml"
    )
    with yaml_path.open("r") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def yaml_fp_model_config(job_yaml):
    cfg_dict = job_yaml["ops"]["fp_model"]["config"]
    return ModelConfig(**cfg_dict)


@pytest.fixture(scope="session")
def yaml_fp_fingerprints_config(job_yaml):
    cfg_dict = job_yaml["ops"]["fp_fingerprints"]["config"]
    return FingerprintProcessingConfig(**cfg_dict)


@pytest.fixture(scope="session")
def yaml_fp_set_configuration_config(job_yaml):
    set_config_dict = job_yaml["resources"]["set_configuration"]["config"]
    return set_config_dict["save_as_sensor_config"]


@pytest.fixture
def yaml_fp_output_storage_config(job_yaml):
    cfg_dict = job_yaml["resources"]["output_storage"]["config"]
    return cfg_dict


@pytest.fixture
def ctx(  # noqa: PLR0913
    monkeypatch,
    tmp_input_storage,
    tmp_output_storage,
    tmp_mlflow,
    yaml_fp_set_configuration_config,
    yaml_fp_output_storage_config,
):
    context = build_op_context(
        resources={
            "mlflow_resource": tmp_mlflow,
            "output_storage": tmp_output_storage,
            "input_storage": tmp_input_storage,
            "set_configuration": yaml_fp_set_configuration_config,
        },
    )

    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "01_job_fingerprint_inference"),
        raising=False,
    )

    fake_run = SimpleNamespace(
        run_id="f1234abc-099e-4abf-8ad9-b675e37df7ab",
        job_name="01_job_fingerprint_inference",
        tags={"dagster_job_name": "01_job_fingerprint_inference"},
        run_config={
            "resources": {
                "output_storage": {"config": yaml_fp_output_storage_config},
            },
        },
    )
    monkeypatch.setattr(
        type(context),
        "dagster_run",
        property(lambda self: fake_run),
        raising=False,
    )
    return context


# ---------------- Tests ---------------- #


def test_fingerprint_inference_success(
    ctx,
    yaml_fp_fingerprints_config,
    mock_sensor_files,
    monkeypatch,
):
    """Test full fingerprint inference asset chain with dummy model and mock sensor files."""
    bscan_list = [MockBscan(timestamp=float(i), source_file=mock_sensor_files[0]) for i in range(2)]

    mocks = {}
    # check_batch_size_for_file returns small batch size
    mocks["check_batch_size_for_file"] = MagicMock(return_value=2)
    monkeypatch.setattr(
        fp_assets_inference, "check_batch_size_for_file", mocks["check_batch_size_for_file"]
    )
    # load bscans returns mock bscans
    mocks["load_bscans_from_file_list"] = MagicMock(return_value=bscan_list)
    monkeypatch.setattr(
        fp_assets_inference, "load_bscans_from_file_list", mocks["load_bscans_from_file_list"]
    )
    # cleaning/sampling/normalization pass through unchanged
    mocks["clean_emat_sensor_data"] = MagicMock(
        side_effect=lambda **kw: kw.get("bscans", bscan_list)
    )
    monkeypatch.setattr(
        fp_assets_inference, "clean_emat_sensor_data", mocks["clean_emat_sensor_data"]
    )
    mocks["sample_emat_sensor_data"] = MagicMock(
        side_effect=lambda **kw: kw.get("bscans", bscan_list)
    )
    monkeypatch.setattr(
        fp_assets_inference, "sample_emat_sensor_data", mocks["sample_emat_sensor_data"]
    )
    mocks["normalize_emat_sensor_data"] = MagicMock(side_effect=lambda bscans, **_: bscans)
    monkeypatch.setattr(
        fp_assets_inference, "normalize_emat_sensor_data", mocks["normalize_emat_sensor_data"]
    )
    # No postprocessing step in current pipeline
    # save and update timestamps
    mocks["save_embeddings_to_hdf5"] = MagicMock(return_value=None)
    monkeypatch.setattr(
        fp_assets_inference, "save_embeddings_to_hdf5", mocks["save_embeddings_to_hdf5"]
    )
    mocks["update_processed_timestamps"] = MagicMock(return_value=None)
    monkeypatch.setattr(
        fp_assets_inference, "update_processed_timestamps", mocks["update_processed_timestamps"]
    )

    # Patch the symbol used inside assets_inference to ensure monkeypatch applies
    monkeypatch.setattr(
        fp_assets_inference,
        "load_config_from_run",
        lambda config_class, **_: (
            LoadMeasurementsConfig(measurements_to_load=["04F_04F_00"])  # expects list[str]
            if config_class is LoadMeasurementsConfig
            else CleaningConfig(interpolate=True)
            if config_class is CleaningConfig
            else SamplingConfig(num_of_partitions=1)
        ),
    )

    monkeypatch.setattr(
        fp_assets_inference,
        "load_parameters_from_run",
        lambda parameters_class, **_: BscanNormalizationParams(metric="max"),
    )

    ctx_log_call = MagicMock()
    ctx_warning_call = MagicMock()
    monkeypatch.setattr(ctx.log, "info", ctx_log_call)
    monkeypatch.setattr(ctx.log, "warning", ctx_warning_call)

    fp_assets_inference.fp_fingerprints(
        ctx,
        sensor_files=mock_sensor_files,
        fp_model=DummyModel(run_id=ctx.resources.mlflow_resource.mlflow_run_id),
        config=yaml_fp_fingerprints_config,
    )

    # Expected call patterns:
    # - batch size is checked once per run
    # - most processing steps are invoked once per sensor file
    # - embeddings are saved once per sensor file plus one additional time
    expected_check_batch_size_calls = 1
    expected_per_sensor_file_calls = len(mock_sensor_files)
    batch_size = mocks["check_batch_size_for_file"].return_value
    expected_batch_calls = (expected_per_sensor_file_calls + batch_size - 1) // batch_size
    expected_save_embeddings_calls = expected_per_sensor_file_calls
    min_expected_log_calls = 3

    assert mocks["check_batch_size_for_file"].call_count == expected_check_batch_size_calls
    assert mocks["load_bscans_from_file_list"].call_count == expected_batch_calls
    assert mocks["clean_emat_sensor_data"].call_count == expected_batch_calls
    assert mocks["sample_emat_sensor_data"].call_count == expected_batch_calls
    assert mocks["normalize_emat_sensor_data"].call_count == expected_batch_calls
    assert mocks["update_processed_timestamps"].call_count == expected_batch_calls
    assert mocks["save_embeddings_to_hdf5"].call_count == expected_save_embeddings_calls
    assert ctx_log_call.call_count >= min_expected_log_calls
    assert ctx_warning_call.call_count == 0
