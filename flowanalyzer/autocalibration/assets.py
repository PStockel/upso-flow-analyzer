"""Assets for preprocessing EMAT sensor data and reference data."""

from os.path import join

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.config import (
    AggregationConfig,
    AutoCalibrationConfig,
    FilesConfig,
    PreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_data,
    aggregate_test_data,
    aggregate_training_data,
)
from flowanalyzer.autocalibration.ops.autocalibration import (
    AutoCalibrationModel,
    evaluate_estimations,
    predict_flow_rate,
    save_evaluation_results,
)
from flowanalyzer.autocalibration.ops.normalization import (
    NormalizationParameters,
    denormalize_flows,
    normalize_embeddings,
    normalize_flows,
)
from flowanalyzer.autocalibration.ops.preprocessing import (
    PreprocessingParameters,
    preprocess_embeddings,
)
from flowanalyzer.data.file import collect_files
from flowanalyzer.data.flowdata.flowdata import FlowData, save_flow_estimations
from flowanalyzer.data.flowdata.reference import (
    load_cleaned_reference_from_file,
)
from flowanalyzer.data.sensordata.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


@asset(group_name="load_embeddings")
def embedding_files(
    context: AssetExecutionContext,
    config: FilesConfig,
):
    """Asset to collect sensor files."""
    if config.use_full_embeddings:
        embedding_dir = join(get_data_path(), Dirnames.embedding)
    else:
        embedding_dir = join(get_data_path(), Dirnames.embedding_postprocessed)
    context.log.info(f"Loading embeddings from {embedding_dir} ")

    embedding_files = collect_files(
        data_path=embedding_dir,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.config_type,
        file_extension=config.file_pattern,
        logger=context.log,
    )
    return embedding_files


@asset(group_name="load_embeddings")
def embeddings_loaded(context: AssetExecutionContext, embedding_files):
    """Asset to load embeddings from files."""
    embeddings = []
    for embedding_file in embedding_files:
        embeddings.extend(load_embeddings_from_file(embedding_file))

    # reshape embedding data to 1D array
    for embedding in embeddings:
        embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)
    return embeddings


@asset(group_name="load_references")
def references_loaded(context: AssetExecutionContext, embeddings_loaded, config: FilesConfig):
    """Asset to load reference data for training the autocalibration."""

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    phase_reference = load_cleaned_reference_from_file(
        config.reference_file_pattern, start_time, stop_time
    )
    return phase_reference


@multi_asset(
    group_name="autocalibration_train",
    outs={"embeddings_aggregated_train": AssetOut(), "references_aggregated_train": AssetOut()},
)
def training_data_aggregated(
    context: AssetExecutionContext, embeddings_loaded, references_loaded, config: AggregationConfig
):
    """Asset to aggregate the embeddings and according to the reference data timestamps."""

    embeddings_aggregated_train, references_aggregated_train = aggregate_training_data(
        embeddings_loaded, references_loaded, config
    )

    yield Output(embeddings_aggregated_train, output_name="embeddings_aggregated_train")
    yield Output(references_aggregated_train, output_name="references_aggregated_train")


@asset(group_name="autocalibration")
def embeddings_aggregated(
    context: AssetExecutionContext, embeddings_loaded, config: AggregationConfig
):
    """Asset to aggregate the embeddings in inference."""
    embeddings_aggregated = aggregate_data(embeddings_loaded, config)

    return embeddings_aggregated


@asset(group_name="autocalibration_train")
def embeddings_preprocessed_train(
    context: AssetExecutionContext,
    embeddings_aggregated_train,
    references_aggregated_train,
    config: PreprocessingConfig,
):
    """Asset to fit the preprocessing parameters."""

    if not config.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        return embeddings_aggregated_train
    else:
        preprocessing_parameters = PreprocessingParameters()
        for phase, embeddings in embeddings_aggregated_train.items():
            preprocessing_parameters.fit(
                phase, embeddings, references_aggregated_train[phase], config
            )
        preprocessing_parameters.save(logger=context.log)

        preprocessed_embeddings = {}
        for phase, embeddings in embeddings_aggregated_train.items():
            # Apply preprocessing logic here
            preprocessed_embeddings[phase] = []
            for embedding in embeddings:
                preprocessed_embeddings[phase].append(
                    preprocess_embeddings(phase, embedding, preprocessing_parameters)
                )
        return preprocessed_embeddings


@asset(group_name="autocalibration")
def embeddings_preprocessed(
    context: AssetExecutionContext,
    embeddings_aggregated: dict[str, list[Embedding]],
    config: PreprocessingConfig,
):
    """Asset to preprocess embeddings."""

    if not config.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        return embeddings_aggregated
    else:
        preprocessing_parameters = PreprocessingParameters.load(logger=context.log)

        preprocessed_embeddings = {}
        for phase, embeddings in embeddings_aggregated.items():
            # Apply preprocessing logic here
            preprocessed_embeddings[phase] = []
            for embedding in embeddings:
                preprocessed_embeddings[phase].append(
                    preprocess_embeddings(phase, embedding, preprocessing_parameters)
                )
        return preprocessed_embeddings


@multi_asset(
    group_name="autocalibration_train",
    outs={"embeddings_normalized_train": AssetOut(), "references_normalized_train": AssetOut()},
)
def normalization_train(
    context: AssetExecutionContext,
    embeddings_preprocessed_train: dict[str, list[Embedding]],
    references_aggregated_train: dict[str, FlowData],
):
    """Asset to fit normalization parameters for reference daat and embeddings."""

    normalization_parameters = NormalizationParameters()
    for phase, embeddings in embeddings_preprocessed_train.items():
        # Apply normalization logic here
        embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])
        reference_array = references_aggregated_train[phase].flowrates
        normalization_parameters.fit(phase, embeddings_array, reference_array)
    normalization_parameters.save(logger=context.log)

    references_normalized_train = {}
    embeddings_normalized_train = {}
    for phase, embeddings in embeddings_preprocessed_train.items():
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        embedding_array = normalize_embeddings(phase, embedding_array, normalization_parameters)

        reference_array = references_aggregated_train[phase].flowrates
        reference_array = normalize_flows(phase, reference_array, normalization_parameters)

        embeddings_normalized_train[phase] = [
            Embedding(timestamp=embedding.timestamp, embedding_data=embedding_array[idx])
            for idx, embedding in enumerate(embeddings)
        ]

        references_normalized_train[phase] = FlowData(
            timestamps=references_aggregated_train[phase].timestamps, flowrates=reference_array
        )

    yield Output(embeddings_normalized_train, output_name="embeddings_normalized_train")
    yield Output(references_normalized_train, output_name="references_normalized_train")


@asset(group_name="autocalibration")
def embeddings_normalized(context: AssetExecutionContext, embeddings_preprocessed):
    """Asset to normalize embeddings."""

    normalization_parameters = NormalizationParameters.load(logger=context.log)

    normalized_embeddings = {}
    for phase, embeddings in embeddings_preprocessed.items():
        normalized_embeddings[phase] = []

        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])

        embedding_array = normalize_embeddings(phase, embedding_array, normalization_parameters)

        normalized_embeddings[phase] = [
            Embedding(timestamp=embedding.timestamp, embedding_data=embedding_array[idx])
            for idx, embedding in enumerate(embeddings)
        ]

    return normalized_embeddings


@asset(group_name="autocalibration_eval")
def references_normalized(context: AssetExecutionContext, references_aggregated):
    """Asset to normalized references."""

    normalization_parameters = NormalizationParameters.load(logger=context.log)

    normalized_references = {}
    for phase, references in references_aggregated.items():
        normalized_references[phase] = []

        reference_array = references.flowrates

        reference_array = normalize_flows(phase, reference_array, normalization_parameters)

        normalized_references[phase] = FlowData(
            timestamps=references.timestamps, flowrates=reference_array
        )

    return normalized_references


@asset(group_name="autocalibration_train")
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_normalized_train,
    references_normalized_train,
    config: AutoCalibrationConfig,
):
    """Asset to train the autocalibration model."""

    autocalibration_model = AutoCalibrationModel()

    for phase in references_normalized_train.keys():
        autocalibration_model.fit(
            phase, embeddings_normalized_train[phase], references_normalized_train[phase], config
        )
    autocalibration_model.save(logger=context.log)

    return autocalibration_model


@asset(group_name="autocalibration")
def flow_estimations(context: AssetExecutionContext, embeddings_normalized):
    """Asset to estimate flows from embeddings using the autocalibration model."""

    autocalibration_model = AutoCalibrationModel.load(logger=context.log)
    normalization_parameters = NormalizationParameters.load(logger=context.log)

    estimations = {}
    for phase, embeddings in embeddings_normalized.items():
        timestamps = np.array([embedding.timestamp for embedding in embeddings])
        predicted_flow_rates = []
        for embedding in embeddings:
            estimation = predict_flow_rate(phase, embedding, autocalibration_model)
            estimation = denormalize_flows(phase, estimation, normalization_parameters)
            predicted_flow_rates.append(estimation)

        estimations[phase] = FlowData(timestamps=timestamps, flowrates=predicted_flow_rates)

        save_flow_estimations(estimations[phase], phase)
    return estimations


@multi_asset(
    group_name="autocalibration_eval",
    outs={"flow_estimations_aggregated": AssetOut(), "references_aggregated": AssetOut()},
)
def eval_data_aggregated(
    context: AssetExecutionContext,
    flow_estimations,
    references_loaded,
    config: AggregationConfig,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    flow_estimations_aggregated, references_aggregated = aggregate_test_data(
        flow_estimations, references_loaded, config
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")


@asset(group_name="autocalibration_eval")
def evaluation_results(
    context: AssetExecutionContext, flow_estimations_aggregated, references_aggregated
):
    """Asset to evaluate estimation results."""

    evaluation_results = evaluate_estimations(flow_estimations_aggregated, references_aggregated)
    save_evaluation_results(evaluation_results, logger=context.log)

    return evaluation_results
