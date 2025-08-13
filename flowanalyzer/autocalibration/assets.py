"""Assets for preprocessing EMAT sensor data and reference data."""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.config import (
    AggregationConfig,
    AutoCalibrationConfig,
    FilesConfig,
    FlowEstimationConfig,
    NormalizationConfig,
    PreprocessingConfig,
    ReferenceFilesConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_embeddings,
    aggregate_test_data,
    aggregate_training_data,
)
from flowanalyzer.autocalibration.ops.autocalibration import (
    AutoCalibrationModel,
    evaluate_estimations,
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
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.data.separator.flowdata import FlowData
from flowanalyzer.data.separator.reference import (
    load_cleaned_reference_from_file,
)
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="load_embeddings",
    outs={
        "embedding_files": AssetOut(),
        "embeddings_loaded": AssetOut(),
    },
)
def embedding_files(
    context: AssetExecutionContext,
    config: FilesConfig,
):
    """Asset to collect sensor files."""
    data_storage = context.resources.output_storage
    sub_directory = Path(
        *[
            Jobnames.inference,
            Dirnames.embedding if config.use_full_embeddings else Dirnames.embedding_postprocessed,
        ]
    )
    context.log.info(f"Loading embeddings from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_embedding_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        config_type=config.config_type,
        file_extension=config.file_extension,
        logger=context.log,
    )
    embeddings = []
    for embedding_file in collected_embedding_files:
        embeddings.extend(
            load_embeddings_from_file(data_storage=data_storage, embedding_file=embedding_file)
        )

    context.log.info(
        f"Loaded {len(embeddings)} Embeddings from {len(collected_embedding_files)} files in "
        f"{Path(*[data_storage.base_path, sub_directory])!s} "
    )

    # reshape embedding data to 1D array
    for embedding in embeddings:
        embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)
    yield Output(collected_embedding_files, output_name="embedding_files")
    yield Output(embeddings, output_name="embeddings_loaded")


@asset(required_resource_keys={"reference_output_storage"}, group_name="load_references")
def references_loaded(
    context: AssetExecutionContext, embeddings_loaded: list[Embedding], config: ReferenceFilesConfig
) -> dict[str, FlowData]:
    """Asset to load reference data for training the autocalibration."""

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    sub_directory = Path(*[Jobnames.preprocess_reference, Dirnames.reference_cleaned])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=context.resources.reference_storage,
        sub_directory=sub_directory,
        file_pattern=config.reference_file_pattern,
        file_extension=config.file_extension,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[context.resources.reference_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.reference_file_pattern}."
    )
    return phase_reference


@multi_asset(
    group_name="autocalibration_train",
    outs={"embeddings_aggregated_train": AssetOut(), "references_aggregated_train": AssetOut()},
)
def training_data_aggregated(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    references_loaded,
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings and according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_loaded)} embeddings and "
        f" {len(references_loaded)} reference data items."
    )

    embeddings_aggregated_train, references_aggregated_train = aggregate_training_data(
        embeddings_loaded, references_loaded, config
    )

    yield Output(embeddings_aggregated_train, output_name="embeddings_aggregated_train")
    yield Output(references_aggregated_train, output_name="references_aggregated_train")


@asset(group_name="autocalibration")
def embeddings_aggregated(
    context: AssetExecutionContext, embeddings_loaded: list[Embedding], config: AggregationConfig
):
    """Asset to aggregate the embeddings in inference."""
    embeddings_aggregated = aggregate_embeddings(
        embeddings=embeddings_loaded,
        separator_sampling_time=config.separator_sampling_time,
        combine_to_liquid=config.combine_to_liquid,
    )

    context.log.info(
        f"Aggregated {len(embeddings_loaded)} embeddings into "
        f"{len(embeddings_aggregated.keys())} phases "
        f"(f'{[key for key in embeddings_aggregated.keys()]}')."
    )
    return embeddings_aggregated


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_train")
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
        preprocessing_parameters = PreprocessingParameters.load(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )
        if config.reset_parameters:
            preprocessing_parameters.reset(
                data_storage=context.resources.output_storage,
                subdir=context.job_name,
                logger=context.log,
            )
        for phase, embeddings in embeddings_aggregated_train.items():
            preprocessing_parameters.update(
                phase=phase,
                embeddings=embeddings,
                flow_data=references_aggregated_train[phase],
                number_of_selected_features=config.number_of_selected_features,
            )
        preprocessing_parameters.save(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )

        preprocessed_embeddings = {}
        for phase, embeddings in embeddings_aggregated_train.items():
            # Apply preprocessing logic here
            preprocessed_embeddings[phase] = []
            for embedding in embeddings:
                preprocessed_embeddings[phase].append(
                    preprocess_embeddings(phase, embedding, preprocessing_parameters)
                )
        return preprocessed_embeddings


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration")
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
        preprocessing_parameters = PreprocessingParameters.load(
            data_storage=context.resources.output_storage,
            subdir=Jobnames.autocalibration_train,
            logger=context.log,
        )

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
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
    outs={"embeddings_normalized_train": AssetOut(), "references_normalized_train": AssetOut()},
)
def normalization_train(
    context: AssetExecutionContext,
    embeddings_preprocessed_train: dict[str, list[Embedding]],
    references_aggregated_train: dict[str, FlowData],
    config: NormalizationConfig,
):
    """Asset to fit normalization parameters for reference daat and embeddings."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    if config.reset_parameters:
        normalization_parameters.reset(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )

    for phase, embeddings in embeddings_preprocessed_train.items():
        embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])
        reference_array = references_aggregated_train[phase].flowrates
        normalization_parameters.update(phase, embeddings_array, reference_array)
    normalization_parameters.save(
        data_storage=context.resources.output_storage, subdir=context.job_name, logger=context.log
    )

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
            phase_name=phase,
            timestamps=references_aggregated_train[phase].timestamps,
            flowrates=reference_array,
        )

    yield Output(embeddings_normalized_train, output_name="embeddings_normalized_train")
    yield Output(references_normalized_train, output_name="references_normalized_train")


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration")
def embeddings_normalized(
    context: AssetExecutionContext, embeddings_preprocessed: dict[str, list[Embedding]]
) -> dict[str, list[Embedding]]:
    """Asset to normalize embeddings."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.autocalibration_train,
        logger=context.log,
    )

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


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_eval")
def references_normalized(context: AssetExecutionContext, references_aggregated):
    """Asset to normalized references."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.autocalibration_train,
        logger=context.log,
    )

    normalized_references = {}
    for phase, references in references_aggregated.items():
        normalized_references[phase] = []

        reference_array = references.flowrates

        reference_array = normalize_flows(
            phase=phase,
            flow_data=reference_array,
            normalization_parameters=normalization_parameters,
        )

        normalized_references[phase] = FlowData(
            phase_name=phase, timestamps=references.timestamps, flowrates=reference_array
        )

    return normalized_references


@asset(required_resource_keys={"model_storage"}, group_name="autocalibration_train")
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_normalized_train,
    references_normalized_train,
    config: AutoCalibrationConfig,
):
    """Asset to train the autocalibration model."""

    autocalibration_model = AutoCalibrationModel(
        model_storage=context.resources.model_storage,
        model_id=config.model_id,
    )

    for phase in references_normalized_train.keys():
        autocalibration_model.fit(
            phase=phase,
            embeddings=embeddings_normalized_train[phase],
            reference=references_normalized_train[phase],
            bayes_alpha_1=config.bayes_alpha_1,
            bayes_alpha_2=config.bayes_alpha_2,
            logger=context.log,
        )
    autocalibration_model.save(logger=context.log)

    return autocalibration_model


@asset(required_resource_keys={"output_storage", "model_storage"}, group_name="autocalibration")
def flow_estimations(
    context: AssetExecutionContext,
    embeddings_normalized: dict[str, list[Embedding]],
    config: FlowEstimationConfig,
) -> dict[str, FlowData]:
    """Asset to estimate flows from embeddings using the autocalibration model."""

    autocalibration_model = AutoCalibrationModel(
        model_storage=context.resources.model_storage,
        model_id=config.autocalibration_model_id,
    )
    autocalibration_model.load(logger=context.log)
    normalization_parameters = NormalizationParameters.load(
        context.resources.output_storage, subdir=Jobnames.autocalibration_train, logger=context.log
    )

    estimations = {}
    for phase, embeddings in embeddings_normalized.items():
        timestamps = []
        predicted_flow_rates = []
        for embedding in embeddings:
            estimation = autocalibration_model.predict_flow_rate(phase, embedding)
            estimation = denormalize_flows(phase, estimation, normalization_parameters)
            predicted_flow_rates.append(estimation)
            timestamps.append(embedding.timestamp)

        timestamps = np.array(timestamps)
        predicted_flow_rates = np.array(predicted_flow_rates).squeeze()

        estimations[phase] = FlowData(
            phase_name=phase, timestamps=timestamps, flowrates=predicted_flow_rates
        )

        estimations[phase].save(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )
    return estimations


@multi_asset(
    group_name="autocalibration_eval",
    outs={"flow_estimations_aggregated": AssetOut(), "references_aggregated": AssetOut()},
)
def eval_data_aggregated(
    context: AssetExecutionContext,
    flow_estimations: dict[str, FlowData],
    references_loaded: dict[str, FlowData],
    config: AggregationConfig,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    flow_estimations_aggregated, references_aggregated = aggregate_test_data(
        estimations=flow_estimations,
        reference=references_loaded,
        combine_to_liquid=config.combine_to_liquid,
        separator_sampling_time=config.separator_sampling_time,
    )
    context.log.info(
        f"Aggregated {len(flow_estimations)} flow estimations and "
        f"{len(references_loaded)} reference data items."
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_eval")
def evaluation_results(
    context: AssetExecutionContext,
    flow_estimations_aggregated: dict[str, FlowData],
    references_aggregated: dict[str, FlowData],
):
    """Asset to evaluate estimation results."""

    evaluated_estimations = evaluate_estimations(
        estimations=flow_estimations_aggregated, references=references_aggregated
    )
    save_evaluation_results(
        evaluation_results=evaluated_estimations,
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    return evaluated_estimations
