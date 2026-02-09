"""Job definitions for autocalibration pipeline.

This module contains op-based job definitions for autocalibration training and inference.
Includes jobs for training models, running inference on new data, and evaluating model performance.
"""

from dagster import job

from flowanalyzer.autocalibration.ops.inference import (
    collect_embedding_files_op as collect_embedding_files_inference_op,
    correct_temperature_inference_op,
    detect_outliers_inference_op,
    estimate_flows_inference_op,
    load_autocalibration_models_op,
    load_embeddings_op as load_embeddings_inference_op,
    normalize_embeddings_inference_op,
    preprocess_embeddings_inference_op,
)
from flowanalyzer.autocalibration.ops.training import (
    aggregate_embeddings_with_references_op,
    apply_preprocessing_op,
    apply_temperature_correction_op,
    collect_embedding_files_op,
    filter_embedding_references_op,
    fit_embedding_normalization_op,
    fit_flow_normalization_op,
    fit_outlier_detection_op,
    fit_preprocessing_op,
    fit_temperature_correction_op,
    load_embeddings_op,
    load_embedding_references_op,
    normalize_embeddings_op,
    normalize_references_op,
    train_autocalibration_model_op,
)
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)


@job
def job_autocalibration_train_ops():
    """Train autocalibration model for flow estimation.

    This job orchestrates the complete autocalibration training pipeline:

    Stage 1 - Data Loading:
    1. Collects embedding files from storage
    2. Loads embeddings with optional temperature and feature data
    3. Loads reference data for the embedding time range

    Stage 2 - Data Filtering & Normalization:
    4. Filters reference data to remove outliers
    5. Fits and applies embedding normalization
    6. Fits and applies flow reference normalization
    7. Aggregates embeddings and references by time windows

    Stage 3 - Preprocessing (PCA/Whitening):
    8. Fits preprocessing parameters (Gram-Schmidt or CrossCorr)
    9. Applies preprocessing to aggregated embeddings

    Stage 4 - Correction Models:
    10. Fits temperature correction model (if enabled)
    11. Applies temperature correction to embeddings
    12. Fits outlier detection model (if enabled)

    Stage 5 - Final Model:
    13. Trains the final autocalibration model

    The job supports multiple flow phases and various optional corrections
    (temperature, outlier detection, preprocessing).
    """
    # Stage 1: Data Loading
    embedding_files = collect_embedding_files_op()
    embeddings_and_dict = load_embeddings_op(embedding_files)
    embeddings_loaded = embeddings_and_dict.embeddings
    embedding_model_dict = embeddings_and_dict.embedding_model_dict
    embedding_references = load_embedding_references_op(embedding_files)

    # Stage 2: Data Filtering & Normalization
    filtered_references = filter_embedding_references_op(embedding_references)
    embedding_normalization_params = fit_embedding_normalization_op(embeddings_loaded)
    flow_normalization_params = fit_flow_normalization_op(filtered_references)

    normalized_embeddings = normalize_embeddings_op(
        embeddings_loaded,
        embedding_normalization_params,
    )
    normalized_references = normalize_references_op(
        filtered_references,
        flow_normalization_params,
    )

    aggregated_result = aggregate_embeddings_with_references_op(
        normalized_embeddings,
        filtered_references,
    )
    aggregated_embeddings = aggregated_result.aggregated_embeddings
    aggregated_references = aggregated_result.aggregated_references

    # Stage 3: Preprocessing
    preprocessing_result = fit_preprocessing_op(
        aggregated_embeddings,
        aggregated_references,
    )
    preprocessing_config = preprocessing_result.preprocessing_config
    preprocessing_params = preprocessing_result.preprocessing_parameters
    preprocessed_embeddings = apply_preprocessing_op(
        aggregated_embeddings,
        preprocessing_params,
    )

    # Stage 4: Correction Models
    temperature_correction_model = fit_temperature_correction_op(preprocessed_embeddings)
    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings,
        temperature_correction_model,
    )
    fit_outlier_detection_op(normalized_embeddings)

    # Stage 5: Final Model
    train_autocalibration_model_op(
        temperature_corrected_embeddings,
        normalized_references,
        embedding_model_dict,
    )


@job
def job_autocalibration_inference_ops():
    """Apply trained autocalibration model to estimate flows from sensor embeddings.

    This is a sensor-triggered job that loads new embedding data and applies a
    previously trained autocalibration model to estimate flow rates. The job is
    triggered by the fingerprint inference job that generates embeddings for new
    sensor data.

    Pipeline stages:

    Stage 1 - Sensor Configuration & Setup:
    1. Save/empty configuration for sensor triggering
    2. Collect embedding files generated by fingerprint inference
    3. Load embeddings using configuration from model training

    Stage 2 - Model Loading:
    4. Load trained autocalibration model and all associated parameters:
       - Embedding normalization parameters
       - Flow normalization parameters
       - Preprocessing parameters (Gram-Schmidt or CrossCorr)
       - Temperature correction model (optional)
       - Outlier detection model (optional)

    Stage 3 - Data Processing:
    5. Normalize embeddings using training parameters
    6. Detect outliers in embeddings using trained model
    7. Apply preprocessing transformation to embeddings
    8. Apply temperature correction to preprocessed embeddings

    Stage 4 - Flow Estimation:
    9. Estimate flow rates using the autocalibration model
    10. Denormalize flows to actual flow values
    11. Save results and update processed file tracking

    The job supports concurrent execution with different sensor configurations
    (multi-sensor support) without race conditions due to op-based architecture.

    Sensor Triggered: YES
    Concurrent Execution: Supported for multiple sensors/experiments
    """
    # Stage 1: Sensor Configuration & Setup
    empty_processed_files_op()
    save_sensor_configuration_op()
    embedding_files = collect_embedding_files_inference_op()
    embeddings, embedding_model_dict = load_embeddings_inference_op(embedding_files)

    # Stage 2: Model Loading
    (
        autocalibration_model,
        embedding_loading_config,
        embedding_normalization_params,
        flow_normalization_params,
        preprocessing_config,
        preprocessing_params,
        temperature_correction_model,
        outlier_detection_model,
    ) = load_autocalibration_models_op()

    # Stage 3: Data Processing
    normalized_embeddings = normalize_embeddings_inference_op(
        embeddings,
        embedding_normalization_params,
    )
    embedding_outliers = detect_outliers_inference_op(
        normalized_embeddings,
        outlier_detection_model,
    )
    preprocessed_embeddings = preprocess_embeddings_inference_op(
        normalized_embeddings,
        preprocessing_params,
        autocalibration_model,
    )
    temperature_corrected_embeddings = correct_temperature_inference_op(
        preprocessed_embeddings,
        temperature_correction_model,
    )

    # Stage 4: Flow Estimation
    estimate_flows_inference_op(
        embedding_files,
        temperature_corrected_embeddings,
        embedding_outliers,
        autocalibration_model,
        flow_normalization_params,
    )
