"""Assets for preprocessing EMAT sensor data and reference data."""

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import (
    AggregationConfig,
    AutoCalibrationConfig,
    FlowEstimationConfig,
    NormalizationConfig,
    PreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_test_data,
    aggregate_training_data,
    distribute_embeddings_to_phases,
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
from flowanalyzer.data.flowdata.flowdata import FlowData, save_flowdata_to_hdf5
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.utils.filenames import Jobnames


@multi_asset(
    group_name="autocalibration_train",
    outs={"embeddings_aggregated_train": AssetOut(), "references_aggregated_train": AssetOut()},
)
def training_data_aggregated(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    references_loaded: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings and according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_loaded)} embeddings and "
        f" {len(references_loaded)} reference data items."
    )

    embeddings_aggregated_train, references_aggregated_train = aggregate_training_data(
        embeddings=embeddings_loaded,
        reference_flowdata=references_loaded,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=config.aligned_timestamps_between_phases,
        combine_to_liquid=config.combine_to_liquid,
    )

    yield Output(embeddings_aggregated_train, output_name="embeddings_aggregated_train")
    yield Output(references_aggregated_train, output_name="references_aggregated_train")


@asset(group_name="autocalibration")
def embeddings_per_phase(
    context: AssetExecutionContext, embeddings_loaded: list[Embedding], config: AggregationConfig
) -> dict[str, list[Embedding]]:
    """Asset to aggregate the embeddings in inference."""
    embeddings_per_phase = distribute_embeddings_to_phases(
        embeddings=embeddings_loaded,
        combine_to_liquid=config.combine_to_liquid,
    )

    context.log.info(
        f"Aggregated {len(embeddings_loaded)} embeddings into "
        f"{len(embeddings_per_phase.keys())} phases "
        f"(f'{[key for key in embeddings_per_phase.keys()]}')."
    )
    context.log.info(f"embedding shape: {embeddings_loaded[0].embedding_data.shape}")
    context.log.info(
        f"Distributed embedding shape: {embeddings_per_phase['gas'][0].embedding_data.shape}"
    )
    return embeddings_per_phase


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_train")
def embeddings_preprocessed_train(
    context: AssetExecutionContext,
    embeddings_aggregated_train: dict[str, list[Embedding]],
    references_aggregated_train: dict[str, list[FlowData]],
    config: PreprocessingConfig,
) -> dict[str, list[Embedding]]:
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
                flow_data_list=references_aggregated_train[phase],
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
    embeddings_per_phase: dict[str, list[Embedding]],
    config: PreprocessingConfig,
) -> dict[str, list[Embedding]]:
    """Asset to preprocess embeddings."""

    if not config.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        return embeddings_per_phase
    else:
        preprocessing_parameters = PreprocessingParameters.load(
            data_storage=context.resources.output_storage,
            subdir=Jobnames.autocalibration_train,
            logger=context.log,
        )

        preprocessed_embeddings = {}
        for phase, embeddings in embeddings_per_phase.items():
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
    references_aggregated_train: dict[str, list[FlowData]],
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
        reference_array = np.array(
            [flow_data.flowrate for flow_data in references_aggregated_train[phase]]
        )
        normalization_parameters.update(phase, embeddings_array, reference_array)
    normalization_parameters.save(
        data_storage=context.resources.output_storage, subdir=context.job_name, logger=context.log
    )

    references_normalized_train = {}
    embeddings_normalized_train = {}
    for phase, embeddings in embeddings_preprocessed_train.items():
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        embedding_array = normalize_embeddings(phase, embedding_array, normalization_parameters)

        reference_array = np.array(
            [flow_data.flowrate for flow_data in references_aggregated_train[phase]]
        )
        reference_array = normalize_flows(phase, reference_array, normalization_parameters)

        embeddings_normalized_train[phase] = [
            Embedding(timestamp=embedding.timestamp, embedding_data=embedding_array[idx])
            for idx, embedding in enumerate(embeddings)
        ]

        references_normalized_train[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=references_aggregated_train[phase][idx].timestamp,
                flowrate=reference_array[idx],
            )
            for idx in range(len(reference_array))
        ]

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
            Embedding(
                timestamp=embedding.timestamp,
                embedding_data=embedding_array[idx],
                source_file=embedding.source_file,
            )
            for idx, embedding in enumerate(embeddings)
        ]

    return normalized_embeddings


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_eval")
def references_normalized(
    context: AssetExecutionContext, references_aggregated: dict[str, list[FlowData]]
) -> dict[str, list[FlowData]]:
    """Asset to normalized references."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.autocalibration_train,
        logger=context.log,
    )

    normalized_references = {}
    for phase, references in references_aggregated.items():
        normalized_references[phase] = []

        reference_array = np.array([flow_data.flowrate for flow_data in references])

        reference_array = normalize_flows(
            phase=phase,
            flow_data=reference_array,
            normalization_parameters=normalization_parameters,
        )

        normalized_references[phase] = [
            FlowData(
                phase_name=phase, timestamp=references[idx].timestamp, flowrate=reference_array[idx]
            )
            for idx in range(len(reference_array))
        ]

    return normalized_references


@asset(required_resource_keys={"model_storage"}, group_name="autocalibration_train")
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_normalized_train: dict[str, list[Embedding]],
    references_normalized_train: dict[str, list[FlowData]],
    config: AutoCalibrationConfig,
) -> AutoCalibrationModel:
    """Asset to train the autocalibration model."""

    autocalibration_model = AutoCalibrationModel(
        model_storage=context.resources.model_storage,
        model_id=config.model_id,
    )

    for phase, phase_reference in references_normalized_train.items():
        autocalibration_model.fit(
            phase=phase,
            embeddings=embeddings_normalized_train[phase],
            flowdata_reference=phase_reference,
            bayes_alpha_1=config.bayes_alpha_1,
            bayes_alpha_2=config.bayes_alpha_2,
            logger=context.log,
        )
    autocalibration_model.save(logger=context.log)

    return autocalibration_model


@asset(required_resource_keys={"output_storage", "model_storage"}, group_name="autocalibration")
def flow_estimations(
    context: AssetExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    embeddings_normalized: dict[str, list[Embedding]],
    config: FlowEstimationConfig,
) -> dict[str, list[FlowData]]:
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
        estimations[phase] = []

        context.log.info(f"Filename (path): {embeddings[0].source_file.filepath.name}")
        context.log.info(f"Filename: {embeddings[0].source_file.filename}")

        for embedding in embeddings:
            estimation = autocalibration_model.predict_flowrate(phase, embedding)
            estimation = denormalize_flows(phase, estimation, normalization_parameters)
            estimations[phase].append(
                FlowData(
                    phase_name=phase,
                    timestamp=embedding.timestamp,
                    flowrate=estimation,
                    source_file=embedding.source_file,
                )
            )
            context.log.info(f"Flow estimation for {embedding.source_file.filename} completed.")

    for embedding_file in embedding_files:
        flowdata_in_file = {}
        for phase, phase_estimations in estimations.items():
            flowdata_in_file[phase] = [
                flowdata
                for flowdata in phase_estimations
                if flowdata.source_file.filename == embedding_file.filename
            ]
        save_flowdata_to_hdf5(
            data_storage=context.resources.output_storage,
            multiphase_flowdata=estimations,
            filename=embedding_file.filename,
            logger=context.log,
            run_id=context.run_id,
            job_name=context.job_name,
        )

    return estimations


@asset(
    required_resource_keys={"output_storage", "model_storage"}, group_name="autocalibration_eval"
)
def flow_estimations_eval(
    context: AssetExecutionContext,
    embeddings_normalized: dict[str, list[Embedding]],
    config: FlowEstimationConfig,
) -> dict[str, list[FlowData]]:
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
        estimations[phase] = []
        for embedding in embeddings:
            estimation = autocalibration_model.predict_flowrate(phase, embedding)
            estimation = denormalize_flows(phase, estimation, normalization_parameters)
            estimations[phase].append(
                FlowData(phase_name=phase, timestamp=embedding.timestamp, flowrate=estimation)
            )

    return estimations


@multi_asset(
    group_name="autocalibration_eval",
    outs={"flow_estimations_aggregated": AssetOut(), "references_aggregated": AssetOut()},
)
def eval_data_aggregated(
    context: AssetExecutionContext,
    flow_estimations_eval: dict[str, list[FlowData]],
    references_loaded: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    flow_estimations_aggregated, references_aggregated = aggregate_test_data(
        estimations=flow_estimations_eval,
        reference_flowdata=references_loaded,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=config.aligned_timestamps_between_phases,
        combine_to_liquid=config.combine_to_liquid,
    )
    context.log.info(
        f"Aggregated {len(flow_estimations_eval)} flow estimations and "
        f"{len(references_loaded)} reference data items."
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_eval")
def evaluation_results(
    context: AssetExecutionContext,
    flow_estimations_aggregated: dict[str, list[FlowData]],
    references_aggregated: dict[str, list[FlowData]],
):
    """Asset to evaluate estimation results."""

    evaluated_estimations = evaluate_estimations(
        flowdata_estimations=flow_estimations_aggregated, flowdata_references=references_aggregated
    )
    save_evaluation_results(
        evaluation_results=evaluated_estimations,
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    return evaluated_estimations
