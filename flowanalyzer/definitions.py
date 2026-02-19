"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job
from flowanalyzer.autocalibration.assets import (
    ac_embedding_files,
    ac_embedding_references,
    ac_embeddings_loaded,
    ac_load_embeddings_train,
)
from flowanalyzer.autocalibration.assets_eval import (
    ac_aggregate_flowdata_with_reference,
    ac_evaluation_results,
)
from flowanalyzer.autocalibration.assets_inference import (
    ac_embedding_outliers,
    ac_embeddings_aggregation,
    ac_embeddings_normalized,
    ac_embeddings_preprocessed,
    ac_embeddings_temperature_corrected,
    ac_flow_estimations,
    ac_load_model,
)
from flowanalyzer.autocalibration.assets_train import (
    ac_aggregate_embeddings_with_reference,
    ac_aggregation_parameters,
    ac_embedding_normalization_parameters,
    ac_embedding_references_filtered,
    ac_embeddings_normalized_train,
    ac_embeddings_preprocessed_train,
    ac_embeddings_temperature_corrected_train,
    ac_flow_normalization_parameters,
    ac_model,
    ac_outlier_detection_model,
    ac_preprocessing,
    ac_references_normalized_train,
    ac_temperature_correction_model,
)
from flowanalyzer.automation.assets import sensor_configuration
from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions
from flowanalyzer.automation.sensors import (
    autocalibration_inference_sensor,
    emlichheim_inference_sensor,
    fingerprint_inference_sensor,
    flowfeature_inference_sensor,
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.backbone.assets import (
    backbone_evaluated_model,
    backbone_get_datasets_metadata,
    backbone_logged_model,
    backbone_test_files,
    backbone_train_files,
    backbone_trained_model,
    backbone_val_files,
)
from flowanalyzer.data.assets import get_sensor_files
from flowanalyzer.datasets.assets import (
    dataset_normalization_parameters,
    dataset_preprocessed,
    dataset_test_references,
)
from flowanalyzer.datasets.configs import DatasetPipelineConfig
from flowanalyzer.emlichheim.assets import (
    em_doppler_signals_processed,
    em_logged_noise_cleaning_model,
    em_noise_cleaning_model,
)
from flowanalyzer.export.assets_decoder import (
    ox_decoder,
    ox_decoder_benchmark,
    ox_reconstructed_bscans,
)
from flowanalyzer.export.assets_encoder import (
    ox_embeddings,
    ox_embeddings_validation,
    ox_encoder,
    ox_encoder_benchmark,
)
from flowanalyzer.export.assets_preparation import (
    ox_bscans_channeled,
    ox_export_dir,
    ox_model_parameters,
    ox_model_routines,
    ox_prepare_export,
)
from flowanalyzer.features.assets import datahandler_features
from flowanalyzer.fingerprint.assets import (
    fp_model,
)
from flowanalyzer.fingerprint.assets_fitting import (
    fp_model_logged,
    fp_normalization_parameters,
    fp_save_fitting_configs,
)
from flowanalyzer.fingerprint.assets_inference import fp_fingerprints
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig
from flowanalyzer.flowregime.assets import (
    fr_datahandler_files,
    fr_direct_signals_loaded,
    fr_model,
)
from flowanalyzer.flowregime.assets_fitting import fr_logged_model, fr_trained_model
from flowanalyzer.flowregime.assets_inference import fr_flowfeature
from flowanalyzer.model.assets_pretrained import pretrained_backbone
from flowanalyzer.preprocess_gaslift.assets import gaslift_output, gaslift_raw, gaslift_time_aligned
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_flow_calculated,
    reference_output,
    reference_raw,
    reference_segmented,
    reference_standardized,
    reference_time_aligned,
)
from flowanalyzer.resources import (
    MlflowTrackingWithRunName,
    configuration_storage,
    datahandler_input_storage,
    dataset_storage,
    emat_input_storage,
    empty_processed,
    export_storage,
    output_delta_lake_storage,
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
job_pretrained_backbone = define_asset_job(
    name=Jobnames.register_pretrained_backbone,
    selection=[pretrained_backbone],
    description="Job to log a pretrained backbone model.",
)


job_backbone_training = define_asset_job(
    name=Jobnames.backbone_training,
    selection=[
        backbone_get_datasets_metadata,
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
        fp_save_fitting_configs,
        fp_normalization_parameters,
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
        ac_embedding_files,
        ac_load_embeddings_train,
        ac_embedding_references,
        ac_embedding_references_filtered,
        ac_aggregation_parameters,
        ac_embedding_normalization_parameters,
        ac_flow_normalization_parameters,
        ac_references_normalized_train,
        ac_embeddings_normalized_train,
        ac_aggregate_embeddings_with_reference,
        ac_preprocessing,
        ac_embeddings_preprocessed_train,
        ac_temperature_correction_model,
        ac_embeddings_temperature_corrected_train,
        ac_outlier_detection_model,
        ac_model,
    ],
    description="Job to train autocalibration.",
)

job_autocalibration_test = define_asset_job(
    name=Jobnames.autocalibration_test,
    selection=[
        ac_embedding_files,
        ac_embeddings_loaded,
        ac_embedding_references,
        ac_embedding_references_filtered,
        ac_load_model,
        ac_embeddings_aggregation,
        ac_embeddings_normalized,
        ac_embedding_outliers,
        ac_embeddings_preprocessed,
        ac_embeddings_temperature_corrected,
        ac_flow_estimations,
        ac_evaluation_results,
        ac_aggregate_flowdata_with_reference,
    ],
    description="Job to test autocalibration.",
)

job_autocalibration_inference = define_asset_job(
    name=Jobnames.autocalibration_inference,
    selection=[
        sensor_configuration,
        ac_embedding_files,
        ac_embeddings_loaded,
        ac_load_model,
        ac_embeddings_aggregation,
        ac_embeddings_normalized,
        ac_embedding_outliers,
        ac_embeddings_preprocessed,
        ac_embeddings_temperature_corrected,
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
job_datahandler_emulation = define_asset_job(
    name=Jobnames.datahandler_emulation,
    selection=[get_sensor_files, datahandler_features],
    description="Job to emulate hu-apps datahandler to extract features.",
)


# FLOWREGIME ESTIMATION
job_feature_fitting = define_asset_job(
    name=Jobnames.flowfeature_fitting,
    selection=[
        fr_datahandler_files,
        fr_direct_signals_loaded,
        fr_model,
        fr_trained_model,
        fr_logged_model,
    ],
    partitions_def=flowfeature_sensor_partitions,
    description="Job to fit flow features from datahandler results.",
)

job_feature_inference = define_asset_job(
    name=Jobnames.flowfeature_inference,
    selection=[
        sensor_configuration,
        fr_datahandler_files,
        fr_direct_signals_loaded,
        fr_model,
        fr_flowfeature,
    ],
    partitions_def=flowfeature_sensor_partitions,
    description="Job to estimate flow features from datahandler results.",
)


# EMLICHHEIM DOPPLER EXTRACTION
job_emlichheim_fitting = define_asset_job(
    name=Jobnames.emlichheim_fitting,
    selection=[
        get_sensor_files,
        em_logged_noise_cleaning_model,
    ],
    description="Job to fit transfer function for emlichheim doppler extraction.",
)

job_emlichheim_inference = define_asset_job(
    name=Jobnames.emlichheim_inference,
    selection=[
        sensor_configuration,
        get_sensor_files,
        em_doppler_signals_processed,
        em_noise_cleaning_model,
    ],
    description="Job to extract features from the data.",
)

# MODEL EXPORT TO ONNX
job_fp_model_export_onnx = define_asset_job(
    name=Jobnames.fp_model_onnx_export,
    selection=[
        get_sensor_files,
        fp_model,
        ox_export_dir,
        ox_model_parameters,
        ox_model_routines,
        ox_bscans_channeled,
        ox_prepare_export,
        ox_encoder,
        ox_decoder,
        ox_encoder_benchmark,
        ox_decoder_benchmark,
        ox_embeddings,
        ox_reconstructed_bscans,
        ox_embeddings_validation,
    ],
    description="Job to export a registered fingerprint model to ONNX format.",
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
        job_pretrained_backbone,
        job_emlichheim_fitting,
        job_emlichheim_inference,
        job_datahandler_emulation,
        job_fp_model_export_onnx,
        job_feature_fitting,
        job_feature_inference,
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
        "set_configuration": set_configuration,
        "empty_processed": empty_processed,
        "configuration_storage": configuration_storage,
        "dataset_pipeline_config": DatasetPipelineConfig(),
        "fp_preprocessing_config": FPPreprocessingConfig(),
        "mlflow_resource": MlflowTrackingWithRunName(),
        "export_storage": export_storage,
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        # REFERENCE ASSETS
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_flow_calculated,
        reference_segmented,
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
        backbone_get_datasets_metadata,
        backbone_trained_model,
        backbone_evaluated_model,
        backbone_logged_model,
        pretrained_backbone,
        # FINGERPRINT ASSETS
        fp_model,
        fp_save_fitting_configs,
        fp_normalization_parameters,
        fp_model_logged,
        fp_fingerprints,
        # AUTOCALIBRATION ASSETS
        ac_embedding_files,
        ac_embeddings_loaded,
        ac_load_embeddings_train,
        ac_embedding_references,
        ac_embedding_references_filtered,
        ac_references_normalized_train,
        ac_aggregate_embeddings_with_reference,
        ac_aggregate_flowdata_with_reference,
        ac_embeddings_aggregation,
        ac_aggregation_parameters,
        ac_load_model,
        ac_preprocessing,
        ac_embeddings_preprocessed,
        ac_embeddings_preprocessed_train,
        ac_embeddings_normalized,
        ac_embedding_normalization_parameters,
        ac_embeddings_normalized_train,
        ac_flow_normalization_parameters,
        ac_model,
        ac_flow_estimations,
        ac_embedding_outliers,
        ac_outlier_detection_model,
        ac_evaluation_results,
        ac_temperature_correction_model,
        ac_embeddings_temperature_corrected,
        ac_embeddings_temperature_corrected_train,
        # FLOWREGIME ASSETS
        fr_datahandler_files,
        fr_model,
        fr_direct_signals_loaded,
        fr_trained_model,
        fr_logged_model,
        fr_flowfeature,
        # DATAHANDLER ASSETS
        datahandler_features,
        # FP to ONNX export
        ox_export_dir,
        ox_model_parameters,
        ox_model_routines,
        ox_bscans_channeled,
        ox_prepare_export,
        ox_encoder,
        ox_decoder,
        ox_encoder_benchmark,
        ox_decoder_benchmark,
        ox_embeddings,
        ox_reconstructed_bscans,
        ox_embeddings_validation,
        # OTHER ASSETS
        sensor_configuration,
        get_sensor_files,
        pretrained_backbone,
        # Ehmlichheim Assets
        em_doppler_signals_processed,
        em_noise_cleaning_model,
        em_logged_noise_cleaning_model,
    ]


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
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
