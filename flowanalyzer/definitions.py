"""Job definitions for the flowanalyzer"""

from dagster import Definitions
from flowanalyzer.autocalibration.jobs import (
    job_autocalibration_inference,
    job_autocalibration_test,
    job_autocalibration_train,
)
from flowanalyzer.automation.sensors import (
    autocalibration_inference_sensor,
    emlichheim_inference_sensor,
    fingerprint_inference_sensor,
    flowfeature_inference_sensor,
    preprocess_field_process_data_sensor,
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.backbone.jobs import (
    job_backbone_training,
    job_register_pretrained_backbone,
)
from flowanalyzer.datasets.configs import DatasetPipelineConfig
from flowanalyzer.datasets.jobs import job_generate_dataset
from flowanalyzer.emlichheim.jobs import job_emlichheim_fitting, job_emlichheim_inference
from flowanalyzer.export.jobs import job_fp_model_export_onnx
from flowanalyzer.features.jobs import job_datahandler_emulation
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig
from flowanalyzer.fingerprint.jobs import (
    job_fingerprint_fitting,
    job_fingerprint_inference,
)
from flowanalyzer.flowregime.jobs import (
    job_flowfeature_fitting,
    job_flowfeature_inference,
)
from flowanalyzer.reference.jobs import (
    job_preprocess_field_process_data,
    job_preprocess_welltest,
)
from flowanalyzer.resources import (
    MlflowTrackingWithRunName,
    camera_storage,
    configuration_storage,
    datahandler_input_storage,
    dataset_storage,
    emat_input_storage,
    empty_processed,
    export_storage,
    mpfloop_storage,
    output_delta_lake_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
    set_configuration,
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_generate_dataset,
        job_backbone_training,
        job_fingerprint_fitting,
        job_fingerprint_inference,
        job_preprocess_field_process_data,
        job_preprocess_welltest,
        job_autocalibration_train,
        job_autocalibration_inference,
        job_autocalibration_test,
        job_register_pretrained_backbone,
        job_emlichheim_fitting,
        job_emlichheim_inference,
        job_datahandler_emulation,
        job_flowfeature_fitting,
        job_flowfeature_inference,
        job_fp_model_export_onnx,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        "emat_input_storage": emat_input_storage,
        "datahandler_input_storage": datahandler_input_storage,
        "output_storage": output_storage,
        "output_storage_delta_lake": output_delta_lake_storage,
        "reference_storage": reference_storage,
        "reference_output_storage": reference_output_storage,
        "dataset_storage": dataset_storage,
        "mpfloop_storage": mpfloop_storage,
        "camera_storage": camera_storage,
        "set_configuration": set_configuration,
        "empty_processed": empty_processed,
        "configuration_storage": configuration_storage,
        "dataset_pipeline_config": DatasetPipelineConfig(),
        "fp_preprocessing_config": FPPreprocessingConfig(),
        "mlflow_resource": MlflowTrackingWithRunName(),
        "export_storage": export_storage,
    }


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
        fingerprint_inference_sensor,
        flowfeature_inference_sensor,
        autocalibration_inference_sensor,
        emlichheim_inference_sensor,
        preprocess_field_process_data_sensor,
    ]


defs = Definitions(
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
