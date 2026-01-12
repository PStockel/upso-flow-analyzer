"""Unit tests for fingerprint fitting assets using real functions and temporary files."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pytest
import yaml
from dagster import build_op_context

import flowanalyzer.fingerprint.assets as fp_assets
import flowanalyzer.fingerprint.assets_fitting as fp_fitting_assets
from flowanalyzer.automation import decorators
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig, ModelConfig, ModelLoggingConfig
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from tests.unit.fingerprint.helper_classes import DummyModel

# ---------------- Fixtures ---------------- #


@pytest.fixture(scope="session")
def job_yaml():
    yaml_path = (
        Path(__file__).resolve().parents[3]
        / "configs"
        / "jobs"
        / "fingerprint"
        / "00_job_fingerprint_fitting.yaml"
    )
    with yaml_path.open("r") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def yaml_fp_model_config(job_yaml):
    cfg_dict = job_yaml["ops"]["fp_model"]["config"]
    return ModelConfig(**cfg_dict)


@pytest.fixture(scope="session")
def yaml_fp_set_configuration_config(job_yaml):
    set_config_dict = job_yaml["resources"]["set_configuration"]["config"]
    return set_config_dict["save_as_sensor_config"]


@pytest.fixture
def yaml_fp_preprocessing_config(job_yaml):
    cfg_dict = job_yaml["resources"]["fp_preprocessing_config"]["config"]
    return FPPreprocessingConfig(**cfg_dict)


@pytest.fixture
def yaml_fp_input_storage_config(job_yaml):
    cfg_dict = job_yaml["resources"]["emat_input_storage"]["config"]
    return cfg_dict


@pytest.fixture
def yaml_fp_output_storage_config(job_yaml):
    cfg_dict = job_yaml["resources"]["output_storage"]["config"]
    return cfg_dict


@pytest.fixture
def ctx(  # noqa: PLR0913
    monkeypatch,
    tmp_input_storage,
    tmp_mlflow,
    tmp_output_storage,
    yaml_fp_preprocessing_config,
    yaml_fp_input_storage_config,
    yaml_fp_output_storage_config,
    yaml_fp_set_configuration_config,
):
    context = build_op_context(
        resources={
            "mlflow_resource": tmp_mlflow,
            "output_storage": tmp_output_storage,
            "emat_input_storage": tmp_input_storage,
            "set_configuration": yaml_fp_set_configuration_config,
            "fp_preprocessing_config": yaml_fp_preprocessing_config,
        },
    )

    monkeypatch.setattr(
        type(context),
        "job_name",
        property(lambda self: "00_job_fingerprint_fitting"),
        raising=False,
    )

    fake_run = SimpleNamespace(
        run_id="f1234abc-099e-4abf-8ad9-b675e37df7ab",
        job_name="00_job_fingerprint_fitting",
        tags={"dagster_job_name": "00_job_fingerprint_fitting"},
        run_config={
            "resources": {
                "output_storage": {"config": yaml_fp_output_storage_config},
                "emat_input_storage": {"config": yaml_fp_input_storage_config},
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


def test_fingerprint_fitting_success(
    ctx,
    mock_sensor_files,
    yaml_fp_model_config,
    monkeypatch,
):
    """Test full fingerprint fitting asset chain with dummy model and mock sensor files."""
    # Test fp_model asset
    # Ensure the dummy model uses a real mlflow run id so load_config_from_run works
    monkeypatch.setattr(
        fp_assets,
        "get_model_from_class",
        lambda **_: DummyModel(
            name="m",
            run_id=ctx.resources.mlflow_resource.mlflow_run_id,
            version=1,
        ),
    )
    model = fp_assets.fp_model(ctx, yaml_fp_model_config)
    assert isinstance(model, DummyModel)
    assert model.version == 1

    # Patch decorators to no-ops to avoid side effects during testing
    monkeypatch.setattr(
        decorators,
        "with_mlflow_config_saving",
        lambda fn: fn,
        raising=False,
    )
    monkeypatch.setattr(
        decorators,
        "with_mlflow_parameter_saving",
        lambda fn: fn,
        raising=False,
    )
    importlib.reload(fp_fitting_assets)

    # Test fp_save_fitting_config asset
    result_save_fitting_config = list(
        fp_fitting_assets.fp_save_fitting_configs(
            ctx,
            fp_model=model,
        )
    )
    assert len(result_save_fitting_config) == 3
    fp_bscan_loading_config = result_save_fitting_config[0].value
    fp_bscan_cleaning_config = result_save_fitting_config[1].value
    fp_bscan_sampling_config = result_save_fitting_config[2].value
    assert isinstance(fp_bscan_loading_config, LoadMeasurementsConfig)
    assert isinstance(fp_bscan_cleaning_config, CleaningConfig)
    assert isinstance(fp_bscan_sampling_config, SamplingConfig)

    # Test fp_normalization_parameters asset (returns single Output)
    result_fit_normalization = fp_fitting_assets.fp_normalization_parameters(
        ctx,
        sensor_files=mock_sensor_files,
        fp_bscan_loading_config=fp_bscan_loading_config,
        fp_bscan_cleaning_config=fp_bscan_cleaning_config,
        fp_bscan_sampling_config=fp_bscan_sampling_config,
        fp_model=model,
    )
    fp_normalization_parameters = result_fit_normalization.value
    assert isinstance(fp_normalization_parameters, BscanNormalizationParams)

    # Test fp_model_logged asset
    monkeypatch.setattr(model, "log_model", MagicMock())
    mlflow_functions = [
        "set_tags",
        "set_tag",
        "log_params",
        "set_experiment_tags",
        "log_dict",
        "log_input",
        "log_table",
    ]
    mlflow_mocks = {}
    for fn_name in mlflow_functions:
        mock_fn = MagicMock(name=fn_name)
        mlflow_mocks[fn_name] = mock_fn
        monkeypatch.setattr(mlflow, fn_name, mock_fn)

    fp_fitting_assets.fp_model_logged(
        ctx,
        sensor_files=mock_sensor_files,
        fp_model=model,
        config=ModelLoggingConfig(),
    )

    model.log_model.assert_called_once()
    assert mlflow_mocks["set_tags"].called
    mlflow_mocks["log_params"].assert_called_once()
    mlflow_mocks["set_experiment_tags"].assert_called_once()
    mlflow_mocks["log_dict"].assert_called_once()
    mlflow_mocks["log_input"].assert_called_once()
    mlflow_mocks["log_table"].assert_called_once()

    # Validate content of set_tags: must include core run metadata
    tags_arg = mlflow_mocks["set_tags"].call_args[0][0]
    for required_key in [
        "code_version",
        "dagster_run_id",
        "dagster_job_name",
        "sensor_id",
        "experiment_id",
    ]:
        assert required_key in tags_arg

    # Validate specific set_tag entries for model identity
    # Expected values based on DummyModel class and default job config
    expected_model_type = "fp"
    expected_model_class = "fp-ematresnet"
    expected_model_name = "fp-ematresnet-Ptn0006-LCU_Foster_Separator_801"

    mlflow_mocks["set_tag"].assert_any_call("model_type", expected_model_type)
    mlflow_mocks["set_tag"].assert_any_call("model_class", expected_model_class)
    mlflow_mocks["set_tag"].assert_any_call("model_name", expected_model_name)


def test_fingerprint_model_logs_error_when_none(ctx, monkeypatch):
    """Expect Dagster type check failure when asset returns None; assert error log invoked."""
    err_spy = MagicMock()
    monkeypatch.setattr(ctx.log, "error", err_spy)
    monkeypatch.setattr(fp_assets, "get_model_from_class", lambda **_: None)
    fp_assets.fp_model(
        ctx, config=ModelConfig(model_class="X", registered_model_name="Y", version=2)
    )
    err_spy.assert_called_once()
