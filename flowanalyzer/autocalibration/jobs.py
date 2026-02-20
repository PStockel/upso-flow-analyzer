"""Job definitions for autocalibration pipeline.

This module contains op-based job definitions for autocalibration training and inference.
Includes jobs for training models, running inference on new data, and evaluating model performance.
"""

from dagster import job
from flowanalyzer.autocalibration.ops.inference import (
    collect_embedding_files_op,
    detect_outliers_op,
    estimate_flows_inference_op,
    load_autocalibration_models_op,
    preprocess_embeddings_inference_op,
)
from flowanalyzer.autocalibration.ops.training import (
    aggregate_embeddings_with_references_op,
    apply_preprocessing_op,
    apply_temperature_correction_op,
    filter_embedding_references_op,
    fit_embedding_normalization_op,
    fit_flow_normalization_op,
    fit_outlier_detection_op,
    fit_preprocessing_op,
    fit_temperature_correction_op,
    load_embedding_references_op,
    load_embeddings_op,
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
    name=Jobnames.autocalibration_train_ops,
    description="Job to train autocalibration model for flow estimation",
)
def job_autocalibration_train_ops():
    """Train autocalibration model for flow estimation"""
    embedding_files = collect_embedding_files_op()
    embeddings_loaded, embedding_model_dict = load_embeddings_op(embedding_files=embedding_files)
    embedding_references = load_embedding_references_op(embedding_files=embedding_files)

    filtered_references = filter_embedding_references_op(embedding_references=embedding_references)
    embedding_normalization_params = fit_embedding_normalization_op(
        embeddings_loaded=embeddings_loaded
    )

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings_loaded,
        embedding_normalization_params=embedding_normalization_params,
    )

    aggregated_normalized_embeddings, aggregated_references, _ = (
        aggregate_embeddings_with_references_op(
            normalized_embeddings=normalized_embeddings,
            filtered_references=filtered_references,
        )
    )

    _, preprocessing_parameters = fit_preprocessing_op(
        aggregated_embeddings=aggregated_normalized_embeddings,
        aggregated_references=aggregated_references,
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

    train_autocalibration_model_op(
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        normalized_references=aggregated_normalized_references,
        embedding_model_dict=embedding_model_dict,
    )


@job(name=Jobnames.autocalibration_inference_ops)
def job_autocalibration_inference_ops():
    """Apply trained autocalibration model to estimate flows from sensor embeddings.

    This is a sensor-triggered job that loads new embedding data and applies a
    previously trained autocalibration model to estimate flow rates. The job is
    triggered by the fingerprint inference job that generates embeddings for new
    sensor data.
    """
    empty_processed_files_op()
    save_sensor_configuration_op()
    embedding_files = collect_embedding_files_op()
    embeddings, _ = load_embeddings_op(embedding_files=embedding_files)

    (
        autocalibration_model,
        _,
        embedding_normalization_params,
        flow_normalization_params,
        _,
        preprocessing_params,
        temperature_correction_model,
        outlier_detection_model,
    ) = load_autocalibration_models_op()

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings,
        embedding_normalization_params=embedding_normalization_params,
    )
    embedding_outliers = detect_outliers_op(
        normalized_embeddings=normalized_embeddings,
        outlier_detection_model=outlier_detection_model,
    )
    preprocessed_embeddings = preprocess_embeddings_inference_op(
        normalized_embeddings=normalized_embeddings,
        preprocessing_params=preprocessing_params,
        autocalibration_model=autocalibration_model,
    )
    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    estimate_flows_inference_op(
        embedding_files=embedding_files,
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        embedding_outliers=embedding_outliers,
        autocalibration_model=autocalibration_model,
        flow_normalization_params=flow_normalization_params,
    )
