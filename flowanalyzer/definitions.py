"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

from flowanalyzer.autocalibration.assets import ac_embedding_references, ac_load_embeddings
from flowanalyzer.autocalibration.assets_eval import (
    ac_aggegate_flowdata_with_reference,
    ac_evaluation_results,
)
from flowanalyzer.autocalibration.assets_inference import (
    ac_embedding_outliers,
    ac_embeddings_normalized,
    ac_embeddings_preprocessed,
    ac_flow_estimations,
    ac_loaded_model,
)
from flowanalyzer.autocalibration.assets_train import (
    ac_aggregate_embeddings_with_reference,
    ac_embedding_references_filtered,
    ac_logged_model,
    ac_model,
    ac_outlier_detection_model,
    ac_preprocess_embeddings_train,
    ac_train_normalization,
)
from flowanalyzer.automation.assets import sensor_configuration
from flowanalyzer.automation.sensors import (
    autocalibration_inference_sensor,
    fingerprint_inference_sensor,
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.backbone.assets import (
    backbone_datasets_metadata,
    backbone_evaluated_model,
    backbone_logged_model,
    backbone_test_files,
    backbone_train_files,
    backbone_trained_model,
    backbone_val_files,
)
from flowanalyzer.backbone.configs import DatasetPipelineConfig
from flowanalyzer.data.assets import get_sensor_files
from flowanalyzer.datasets.assets import (
    dataset_normalization_parameters,
    dataset_preprocessed,
    dataset_test_references,
)
from flowanalyzer.features.assets import human_generated_features
from flowanalyzer.fingerprint.assets import (
    fb_sample_bscans,
    fp_clean_bscans,
    fp_embeddings_train,
    fp_load_bscans,
    fp_model,
    fp_model_logged,
    fp_normalize_bscans_train,
    fp_postprocessing_parameters,
)
from flowanalyzer.fingerprint.assets_inference import fp_fingerprints
from flowanalyzer.model.assets_pretrained import pretrained_resnet, pretrained_vit
from flowanalyzer.preprocess_gaslift.assets import gaslift_output, gaslift_raw, gaslift_time_aligned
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

# DATASET GENERATION
job_generate_dataset = define_asset_job(
    name=Jobnames.dataset_generation,
    selection=[
        get_sensor_files,
        dataset_preprocessed,
        dataset_normalization_parameters,
        dataset_test_references,
    ],
    description="Job to generate datasets for backbone training.",
)

# BACKBONE
job_pretrained_resnet_backbone = define_asset_job(
    name=Jobnames.register_resnet_backbone,
    selection=[pretrained_resnet],
    description="Job to log the pretrained ResNet backbone.",
)

job_pretrained_vit_backbone = define_asset_job(
    name=Jobnames.register_vit_backbone,
    selection=[pretrained_vit],
    description="Job to log the pretrained ViT backbone.",
)

job_backbone_training = define_asset_job(
    name=Jobnames.backbone_training,
    selection=[
        backbone_datasets_metadata,
        backbone_val_files,
        backbone_train_files,
        backbone_test_files,
        backbone_trained_model,
        backbone_evaluated_model,
        backbone_logged_model,
    ],
    description="Job to train the backbone model.",
)

# FINGERPRINT
job_fingerprint_fitting = define_asset_job(
    name=Jobnames.fingerprint_fitting,
    selection=[
        get_sensor_files,
        fp_load_bscans,
        fp_clean_bscans,
        fb_sample_bscans,
        fp_normalize_bscans_train,
        fp_embeddings_train,
        fp_postprocessing_parameters,
        fp_model,
        fp_model_logged,
    ],
    description="Job to fit the parameters of the fingerprint pipeline to the sensor.",
)

job_fingerprint_inference = define_asset_job(
    name=Jobnames.fingerprint_inference,
    selection=[
        sensor_configuration,
        get_sensor_files,
        fp_model,
        fp_fingerprints,
    ],
    description="Job to calculate fingerprints from EMAT sensor input data.",
)

# AUTOCALIBRATION
job_autocalibration_train = define_asset_job(
    name=Jobnames.autocalibration_train,
    selection=[
        ac_load_embeddings,
        ac_embedding_references,
        ac_embedding_references_filtered,
        ac_train_normalization,
        ac_outlier_detection_model,
        ac_aggregate_embeddings_with_reference,
        ac_preprocess_embeddings_train,
        ac_model,
        ac_logged_model,
    ],
    description="Job to train autocalibration.",
)

job_autocalibration_test = define_asset_job(
    name=Jobnames.autocalibration_test,
    selection=[
        ac_load_embeddings,
        ac_embedding_references,
        ac_loaded_model,
        ac_embeddings_normalized,
        ac_embedding_outliers,
        ac_embeddings_preprocessed,
        ac_flow_estimations,
        ac_evaluation_results,
        ac_aggegate_flowdata_with_reference,
    ],
    description="Job to test autocalibration.",
)

job_autocalibration_inference = define_asset_job(
    name=Jobnames.autocalibration_inference,
    selection=[
        sensor_configuration,
        ac_load_embeddings,
        ac_loaded_model,
        ac_embeddings_normalized,
        ac_embedding_outliers,
        ac_embeddings_preprocessed,
        ac_flow_estimations,
    ],
    description="Job to estimate flows from fingerprints.",
)

# REFERENCE
job_preprocess_reference = define_asset_job(
    name=Jobnames.preprocess_reference,
    selection=AssetSelection.groups("Preprocessing_Reference"),
    description="Job to preprocess reference data.",
)


# GASLIFT
job_preprocess_gaslift = define_asset_job(
    name=Jobnames.preprocess_gaslift,
    selection=AssetSelection.groups("Preprocessing_Gaslift"),
    description="Job to preprocess gaslift reference data.",
)


# FEATURE EXTRACTION
job_feature_extraction = define_asset_job(
    name=Jobnames.feature_extraction,
    selection=[get_sensor_files, human_generated_features],
    description="Job to extract features from the data.",
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_generate_dataset,
        job_backbone_training,
        job_fingerprint_fitting,
        job_fingerprint_inference,
        job_preprocess_reference,
        job_preprocess_gaslift,
        job_autocalibration_train,
        job_autocalibration_inference,
        job_autocalibration_test,
        job_pretrained_resnet_backbone,
        job_pretrained_vit_backbone,
        job_feature_extraction,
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
        # REFERENCE ASSETS
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_flow_calculated,
        reference_grouped,
        reference_output,
        reference_time_aligned,
        # GASLIFT ASSETS
        gaslift_raw,
        gaslift_output,
        gaslift_time_aligned,
        # DATASET ASSETS
        dataset_normalization_parameters,
        dataset_preprocessed,
        dataset_test_references,
        # BACKBONE ASSETS
        backbone_test_files,
        backbone_val_files,
        backbone_train_files,
        backbone_datasets_metadata,
        backbone_trained_model,
        backbone_evaluated_model,
        backbone_logged_model,
        # FINGERPRINT ASSETS
        fp_load_bscans,
        fp_model,
        fp_clean_bscans,
        fb_sample_bscans,
        fp_normalize_bscans_train,
        fp_embeddings_train,
        fp_postprocessing_parameters,
        fp_model_logged,
        fp_fingerprints,
        # AUTOCALIBRATION ASSETS
        ac_load_embeddings,
        ac_embedding_references,
        ac_aggregate_embeddings_with_reference,
        ac_aggegate_flowdata_with_reference,
        ac_loaded_model,
        ac_embeddings_preprocessed,
        ac_preprocess_embeddings_train,
        ac_embeddings_normalized,
        ac_train_normalization,
        ac_model,
        ac_logged_model,
        ac_flow_estimations,
        ac_embedding_outliers,
        ac_outlier_detection_model,
        ac_evaluation_results,
        ac_embedding_references_filtered,
        # OTHER ASSETS
        human_generated_features,
        sensor_configuration,
        get_sensor_files,
        pretrained_resnet,
        pretrained_vit,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
        fingerprint_inference_sensor,
        autocalibration_inference_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
