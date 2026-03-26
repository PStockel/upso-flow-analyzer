import pytest
import yaml

from dagster import validate_run_config
from flowanalyzer.definitions import defs as all_dagster_defs
from flowanalyzer.utils.filenames import Jobnames


# --- Helper function to load YAML config ---
def no_timestamp_constructor(loader, node):
    return loader.construct_scalar(node)


# needed to not fail on timestamp parsing in yaml
yaml.SafeLoader.add_constructor("tag:yaml.org,2002:timestamp", no_timestamp_constructor)


@pytest.mark.parametrize(
    "dagster_job, config_path",
    [
        # Dataset
        (Jobnames.dataset_generation, "configs/jobs/backbone/50_job_dataset_generation.yaml"),
        # Backbone
        (Jobnames.backbone_training, "configs/jobs/backbone/51_job_backbone_training.yaml"),
        (
            Jobnames.register_pretrained_backbone,
            "configs/jobs/backbone/52_job_register_pretrained_backbone.yaml",
        ),
        # FP
        (Jobnames.fingerprint_fitting, "configs/jobs/fingerprint/00_job_fingerprint_fitting.yaml"),
        (
            Jobnames.fingerprint_inference,
            "configs/jobs/fingerprint/01_job_fingerprint_inference.yaml",
        ),
        # AC
        (
            Jobnames.autocalibration_train,
            "configs/jobs/autocalibration/20_job_autocalibration_train.yaml",
        ),
        (
            Jobnames.autocalibration_test,
            "configs/jobs/autocalibration/21_job_autocalibration_test.yaml",
        ),
        (
            Jobnames.autocalibration_inference,
            "configs/jobs/autocalibration/22_job_autocalibration_inference.yaml",
        ),
        # Reference
        (
            Jobnames.preprocess_process_data,
            "configs/jobs/reference/10_job_preprocess_process_data.yaml",
        ),
        (
            Jobnames.preprocess_welltest,
            "configs/jobs/reference/11_job_preprocess_welltest.yaml",
        ),
        (
            Jobnames.generate_welltest,
            "configs/jobs/reference/12_job_generate_welltest_from_process_data.yaml",
        ),
        # Flowregime
        (Jobnames.datahandler_emulation, "configs/jobs/features/60_job_datahandler_emulation.yaml"),
        (
            Jobnames.flowfeature_fitting,
            "configs/jobs/flowregime/61_job_flowfeature_fitting.yaml",
        ),
        (
            Jobnames.flowfeature_inference,
            "configs/jobs/flowregime/62_job_flowfeature_inference.yaml",
        ),
        # Emlichheim
        (
            Jobnames.emlichheim_fitting,
            "configs/jobs/emlichheim/70_job_exp_emlichheim_fitting.yaml",
        ),
        (
            Jobnames.emlichheim_inference,
            "configs/jobs/emlichheim/71_job_exp_emlichheim_inference.yaml",
        ),
    ],
)
def test_job_config_validation(dagster_job: str, config_path: str):
    """
    Loads a job configuration from a YAML file and validates it against the provided Dagster job
    definition.
    """
    with open(config_path, encoding="utf-8") as config_file:
        run_config = yaml.safe_load(config_file)

    job_def = all_dagster_defs.resolve_job_def(dagster_job)
    validation_result = validate_run_config(job_def=job_def, run_config=run_config)

    assert isinstance(validation_result, dict)
