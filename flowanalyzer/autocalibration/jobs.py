"""Job definitions for autocalibration pipeline.

This module contains op-based job definitions for autocalibration training and inference.
Includes jobs for training models, running inference on new data, and evaluating model performance.
"""

from dagster import job
from flowanalyzer.autocalibration.ops.inference import (
    aggregate_embeddings_inference_op,
    collect_embedding_files_op,
    detect_outliers_op,
    estimate_flows_inference_op,
    load_aggregation_parameters_op,
    load_autocalibration_models_op,
    load_embeddings_op,
    preprocess_embeddings_inference_op,
)
from flowanalyzer.autocalibration.ops.testing import (
    aggregate_flowdata_with_reference_op,
    evaluate_autocalibration_op,
)
from flowanalyzer.autocalibration.ops.training import (
    aggregate_embeddings_with_references_op,
    apply_preprocessing_op,
    apply_temperature_correction_op,
    evaluate_trained_model_op,
    filter_embedding_references_op,
    fit_aggregation_parameters_op,
    fit_embedding_normalization_op,
    fit_flow_normalization_op,
    fit_outlier_detection_op,
    fit_preprocessing_op,
    fit_temperature_correction_op,
    load_embeddings_train_op,
    load_references_with_embedding_files_op,
    normalize_embeddings_op,
    normalize_references_op,
    train_autocalibration_model_op,
)
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.autocalibration_train,
    description="Job to train autocalibration model for flow estimation",
)
def job_autocalibration_train():
    """Train autocalibration model for flow estimation"""
    embedding_files = collect_embedding_files_op()

    # Load references and filter embedding files based on reference data availability
    embedding_references, filtered_embedding_files = load_references_with_embedding_files_op(
        embedding_files=embedding_files
    )

    # Load embeddings using the filtered embedding files
    embeddings_loaded, embedding_model_dict, _ = load_embeddings_train_op(
        embedding_files=filtered_embedding_files
    )

    filtered_references = filter_embedding_references_op(embedding_references=embedding_references)
    embedding_normalization_params = fit_embedding_normalization_op(
        embeddings_loaded=embeddings_loaded
    )

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings_loaded,
        embedding_normalization_params=embedding_normalization_params,
    )

    aggregation_parameters = fit_aggregation_parameters_op(
        normalized_embeddings=normalized_embeddings,
    )

    aggregated_normalized_embeddings, aggregated_references = (
        aggregate_embeddings_with_references_op(
            normalized_embeddings=normalized_embeddings,
            filtered_references=filtered_references,
            aggregation_parameters=aggregation_parameters,
        )
    )

    _, preprocessing_parameters = fit_preprocessing_op(
        aggregated_embeddings=aggregated_normalized_embeddings,
        aggregated_references=aggregated_references,
        embedding_model_dict=embedding_model_dict,
    )

    preprocessed_embeddings = apply_preprocessing_op(
        aggregated_embeddings=aggregated_normalized_embeddings,
        preprocessing_parameters=preprocessing_parameters,
    )

    flow_normalization_params = fit_flow_normalization_op(flow_references=aggregated_references)

    aggregated_normalized_references = normalize_references_op(
        flow_references=aggregated_references,
        flow_normalization_parameters=flow_normalization_params,
    )

    temperature_correction_model = fit_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings
    )
    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )
    fit_outlier_detection_op(normalized_embeddings=normalized_embeddings)

    model = train_autocalibration_model_op(
        embeddings=temperature_corrected_embeddings,
        normalized_references=aggregated_normalized_references,
        embedding_model_dict=embedding_model_dict,
    )

    evaluate_trained_model_op(
        embeddings=temperature_corrected_embeddings,
        normalized_references=aggregated_normalized_references,
        autocalibration_model=model,
        flow_normalization_params=flow_normalization_params,
    )


@job(
    name=Jobnames.autocalibration_inference,
    description="Job to estimate flows from fingerprints.",
)
def job_autocalibration_inference():
    """Apply trained autocalibration model to estimate flows from sensor embeddings.

    This is a sensor-triggered job that loads new embedding data and applies a
    previously trained autocalibration model to estimate flow rates. The job is
    triggered by the fingerprint inference job that generates embeddings for new
    sensor data.
    """
    empty_processed_files_op()
    save_sensor_configuration_op()
    embedding_files = collect_embedding_files_op()

    (
        autocalibration_model,
        embedding_normalization_config,
        embedding_normalization_params,
        flow_normalization_params,
        _,
        preprocessing_params,
        temperature_correction_model,
        outlier_detection_model,
    ) = load_autocalibration_models_op()

    embeddings, _ = load_embeddings_op(
        embedding_files=embedding_files, embedding_loading_config=embedding_normalization_config
    )

    # Load aggregation parameters from trained model
    aggregation_parameters = load_aggregation_parameters_op(
        autocalibration_model=autocalibration_model,
    )

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings,
        embedding_normalization_params=embedding_normalization_params,
    )

    # Aggregate embeddings using parameters from training
    aggregated_embeddings, aggregation_config = aggregate_embeddings_inference_op(
        normalized_embeddings=normalized_embeddings,
        aggregation_parameters=aggregation_parameters,
    )

    embedding_outliers = detect_outliers_op(
        normalized_embeddings=normalized_embeddings,
        outlier_detection_model=outlier_detection_model,
    )

    # Use aggregated embeddings for preprocessing
    preprocessed_embeddings = preprocess_embeddings_inference_op(
        aggregated_embeddings=aggregated_embeddings,
        preprocessing_params=preprocessing_params,
        autocalibration_model=autocalibration_model,
    )

    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    # Pass aggregation config for aggregation-aware file output
    estimate_flows_inference_op(
        embedding_files=embedding_files,
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        embedding_outliers=embedding_outliers,
        autocalibration_model=autocalibration_model,
        flow_normalization_params=flow_normalization_params,
        aggregation_config=aggregation_config,
    )


@job(name=Jobnames.autocalibration_test, description="Job to test autocalibration.")
def job_autocalibration_test() -> None:
    """Test autocalibration model performance against reference data.

    This job evaluates a trained autocalibration model by:
    1. Loading embeddings and reference flow data
    2. Filtering references based on preprocessing config
    3. Processing embeddings through the full pipeline
    4. Estimating flows using the trained model
    5. Aggregating estimations to match reference timestamps
    6. Evaluating performance with train/test split
    """
    embedding_files = collect_embedding_files_op()

    # Load references and filter embedding files based on reference data availability
    embedding_references, filtered_embedding_files = load_references_with_embedding_files_op(
        embedding_files=embedding_files
    )

    (
        autocalibration_model,
        embedding_loading_config,
        embedding_normalization_params,
        flow_normalization_params,
        _,
        preprocessing_params,
        temperature_correction_model,
        outlier_detection_model,
    ) = load_autocalibration_models_op()

    # Load embeddings using the filtered embedding files
    embeddings, _ = load_embeddings_op(
        embedding_files=filtered_embedding_files, embedding_loading_config=embedding_loading_config
    )

    # Filter references (same filtering as training job)
    filtered_references = filter_embedding_references_op(embedding_references=embedding_references)

    # Load aggregation parameters from trained model
    aggregation_parameters = load_aggregation_parameters_op(
        autocalibration_model=autocalibration_model,
    )

    embeddings_normalized = normalize_embeddings_op(
        embeddings=embeddings,
        embedding_normalization_params=embedding_normalization_params,
    )

    # Aggregate embeddings using parameters from training
    aggregated_embeddings, aggregation_config = aggregate_embeddings_inference_op(
        normalized_embeddings=embeddings_normalized,
        aggregation_parameters=aggregation_parameters,
    )

    embedding_outliers = detect_outliers_op(
        normalized_embeddings=embeddings_normalized,
        outlier_detection_model=outlier_detection_model,
    )

    # Use aggregated embeddings for preprocessing
    embeddings_preprocessed = preprocess_embeddings_inference_op(
        aggregated_embeddings=aggregated_embeddings,
        preprocessing_params=preprocessing_params,
        autocalibration_model=autocalibration_model,
    )

    embeddings_temperature_corrected = apply_temperature_correction_op(
        preprocessed_embeddings=embeddings_preprocessed,
        temperature_correction_model=temperature_correction_model,
    )

    # Pass aggregation config for flow estimation
    flow_estimations = estimate_flows_inference_op(
        embedding_files=embedding_files,
        temperature_corrected_embeddings=embeddings_temperature_corrected,
        embedding_outliers=embedding_outliers,
        autocalibration_model=autocalibration_model,
        flow_normalization_params=flow_normalization_params,
        aggregation_config=aggregation_config,
    )

    # Aggregate flow estimations with filtered references for evaluation
    evaluation_flows, evaluation_references = aggregate_flowdata_with_reference_op(
        flow_estimations=flow_estimations,
        embedding_references=filtered_references,
        autocalibration_model=autocalibration_model,
    )

    evaluate_autocalibration_op(
        evaluation_flows=evaluation_flows,
        evaluation_references=evaluation_references,
        autocalibration_model=autocalibration_model,
    )
