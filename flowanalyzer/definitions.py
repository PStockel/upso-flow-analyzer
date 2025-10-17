"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

from flowanalyzer.autocalibration.assets import (
    autocalibration_model,
    embeddings_aggregated_with_reference,
    embeddings_normalized,
    embeddings_per_phase,
    embeddings_preprocessed,
    embeddings_preprocessed_train,
    evaluation_results,
    flow_estimations,
    flowdata_aggregated_with_reference,
    loaded_autocalibration_model,
    logged_autocalibration_model,
    normalization_train,
)
from flowanalyzer.backbone.assets import (
    backbone_datasets_metadata,
    backbone_test_files,
    backbone_train_files,
    backbone_val_files,
    evaluated_backbone_model,
    logged_backbone_model,
    logged_pretrained_resnet,
    pretrained_resnet,
    trained_backbone_model,
)
from flowanalyzer.backbone.configs import DatasetPipelineConfig
from flowanalyzer.data.assets import (
    embeddings_loaded,
    load_emat_sensor_files,
    references_loaded,
)
from flowanalyzer.datasets.assets import (
    dataset_normalization_parameters,
    dataset_preprocessed,
    dataset_sensor_files,
    test_references,
)
from flowanalyzer.fingerprint.assets import (
    emat_sensor_data_cleaned,
    emat_sensor_data_normalization_train,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    emat_sensor_embeddings,
    emat_sensor_embeddings_postprocessed,
    emat_sensor_embeddings_train,
    fingerprint_model,
    fingerprint_postprocessing_parameters,
    logged_fingerprint_model,
)
from flowanalyzer.fingerprint.sensors import (
    fingerprint_sensor,
    fingerprint_update_sensor,
)
from flowanalyzer.monitoring.assets import saved_sensor_configuration
from flowanalyzer.monitoring.sensors.jobhistory import (
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_flow_calculated,
    reference_grouped,
    reference_output,
    reference_raw,
    reference_standardized,
    reference_time_aligned,
)
from flowanalyzer.resources import (
    MlflowTrackingWithRunName,
    configuration_storage,
    dataset_storage,
    empty_processed,
    input_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
    set_configuration,
)
from flowanalyzer.utils.filenames import Jobnames

job_generate_dataset = define_asset_job(
    name=Jobnames.dataset_generation,
    selection=AssetSelection.groups(
        "dataset_generation",
    ),
    description="Job to generate datasets for backbone training.",
)

job_pretrained_resnet_backbone = define_asset_job(
    name=Jobnames.pretrained_resnet_backbone,
    selection=AssetSelection.groups(
        "resnet_backbone",
    ),
    description="Job to log the pretrained ResNet backbone.",
)


job_backbone_training = define_asset_job(
    name=Jobnames.backbone_training,
    selection=AssetSelection.groups(
        "backbone_training",
    ),
    description="Job to train the backbone model.",
    tags={
        "dagster-k8s/config": {
            "pod_spec_config": {
                "automount_service_account_token": True,
                "nodeSelector": {"sku": "Standard_NV24s_v3"},
                "tolerations": [
                    {
                        "key": "sku",
                        "operator": "Equal",
                        "value": "Standard_NV24s_v3",
                        "effect": "NoSchedule",
                    }
                ],
            },
            "container_config": {
                "resources": {
                    "requests": {"memory": "32Gi", "cpu": "4"},
                    "limits": {
                        "memory": "100Gi",
                        "cpu": "24",
                        "nvidia.com/gpu": "1",
                    },
                }
            },
        }
    },
)

job_fingerprint_fitting = define_asset_job(
    name=Jobnames.fingerprint_fitting,
    selection=AssetSelection.groups(
        "scheduling",
        "load_emat_data",
        "fingerprint",
        "fingerprint_fitting",
    ),
    description="Job to fit the parameters of the fingerprint pipeline to the sensor.",
)


job_fingerprint_inference = define_asset_job(
    name=Jobnames.fingerprint_inference,
    selection=AssetSelection.groups(
        "scheduling",
        "job_history",
        "load_emat_data",
        "fingerprint",
        "fingerprint_inference",
    ),
    description="Job to calculate fingerprints from EMAT sensor input data.",
)


job_autocalibration_train = define_asset_job(
    name=Jobnames.autocalibration_train,
    selection=AssetSelection.groups("load_embeddings", "load_references", "autocalibration_train"),
    description="Job to train autocalibration.",
)


job_autocalibration_test = define_asset_job(
    name=Jobnames.autocalibration_test,
    selection=AssetSelection.groups(
        "job_history",
        "load_embeddings",
        "load_references",
        "autocalibration",
        "autocalibration_eval",
    ),
    description="Job to test autocalibration.",
)


job_autocalibration_inference = define_asset_job(
    name=Jobnames.autocalibration_inference,
    selection=AssetSelection.groups("load_embeddings", "autocalibration"),
    description="Job to estimate flows from fingerprints.",
)


job_preprocess_reference = define_asset_job(
    name=Jobnames.preprocess_reference,
    selection=AssetSelection.groups("Preprocessing_Reference"),
    description="Job to preprocess reference data.",
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_generate_dataset,
        job_backbone_training,
        job_fingerprint_fitting,
        job_fingerprint_inference,
        job_preprocess_reference,
        job_autocalibration_train,
        job_autocalibration_inference,
        job_autocalibration_test,
        job_pretrained_resnet_backbone,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        "input_storage": input_storage,
        "output_storage": output_storage,
        "reference_storage": reference_storage,
        "reference_output_storage": reference_output_storage,
        "dataset_storage": dataset_storage,
        "set_configuration": set_configuration,
        "empty_processed": empty_processed,
        "configuration_storage": configuration_storage,
        "dataset_pipeline_config": DatasetPipelineConfig(),
        "mlflow_resource": MlflowTrackingWithRunName(),
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        dataset_sensor_files,
        backbone_test_files,
        backbone_val_files,
        backbone_train_files,
        backbone_datasets_metadata,
        dataset_normalization_parameters,
        dataset_preprocessed,
        test_references,
        trained_backbone_model,
        evaluated_backbone_model,
        logged_backbone_model,
        logged_pretrained_resnet,
        pretrained_resnet,
        saved_sensor_configuration,
        load_emat_sensor_files,
        fingerprint_model,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        emat_sensor_data_normalization_train,
        emat_sensor_embeddings,
        emat_sensor_embeddings_train,
        emat_sensor_embeddings_postprocessed,
        fingerprint_postprocessing_parameters,
        logged_fingerprint_model,
        embeddings_loaded,
        references_loaded,
        embeddings_aggregated_with_reference,
        flowdata_aggregated_with_reference,
        loaded_autocalibration_model,
        embeddings_per_phase,
        embeddings_preprocessed,
        embeddings_preprocessed_train,
        embeddings_normalized,
        normalization_train,
        autocalibration_model,
        logged_autocalibration_model,
        flow_estimations,
        evaluation_results,
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_flow_calculated,
        reference_grouped,
        reference_output,
        reference_time_aligned,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
        fingerprint_sensor,
        fingerprint_update_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
