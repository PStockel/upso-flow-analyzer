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
from flowanalyzer.autocalibration.ops.evaluation import (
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
from flowanalyzer.data.flow.flowdata import FlowData, save_flowdata_to_hdf5
from flowanalyzer.data.ops.aggregation import distribute_embeddings_to_phases
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames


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
    embeddings_aggregated_with_reference: dict[str, list[Embedding]],
    references_aggregated_with_reference: dict[str, list[FlowData]],
    config: PreprocessingConfig,
) -> dict[str, list[Embedding]]:
    """Asset to fit the preprocessing parameters."""

    if not config.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        return embeddings_aggregated_with_reference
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
        for phase, embeddings in embeddings_aggregated_with_reference.items():
            preprocessing_parameters.update(
                phase=phase,
                embeddings=embeddings,
                flow_data_list=references_aggregated_with_reference[phase],
                number_of_selected_features=config.number_of_selected_features,
                logger=context.log,
            )
        preprocessing_parameters.save(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )

        preprocessed_embeddings = {}
        for phase, embeddings in embeddings_aggregated_with_reference.items():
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
    references_aggregated_with_reference: dict[str, list[FlowData]],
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
            [flow_data.flowrate for flow_data in references_aggregated_with_reference[phase]]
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
            [flow_data.flowrate for flow_data in references_aggregated_with_reference[phase]]
        )
        reference_array = normalize_flows(phase, reference_array, normalization_parameters)

        embeddings_normalized_train[phase] = [
            Embedding(timestamp=embedding.timestamp, embedding_data=embedding_array[idx])
            for idx, embedding in enumerate(embeddings)
        ]

        references_normalized_train[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=references_aggregated_with_reference[phase][idx].timestamp,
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


@asset(
    required_resource_keys={"mlflow_resource", "output_storage"}, group_name="autocalibration_train"
)
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_normalized_train: dict[str, list[Embedding]],
    references_normalized_train: dict[str, list[FlowData]],
    config: AutoCalibrationConfig,
) -> AbstractAutoCalibrationModel:
    """Asset to train the autocalibration model."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.autocalibration_train,
        logger=context.log,
    )

    preprocessing_parameters = PreprocessingParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.autocalibration_train,
        logger=context.log,
    )
    # TODO: PoC parameters are handled and logged in autocalibration model. Pipeline has to be
    # adjusted accordingly
    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        mlflow_resource=context.resources.mlflow_resource,
        model_name=config.model_name,
        model_class=config.model_class,
        model_id=config.model_id,
        version=config.version,
        **config.model_params,
        combine_to_liquid=context.run_config["ops"]["data_aggregated_with_reference"]["config"][
            "combine_to_liquid"
        ],
        preprocessing=preprocessing_parameters,
        normalization=normalization_parameters,
    )

    autocalibration_model.fit(
        mlflow_resource=context.resources.mlflow_resource,
        embeddings=embeddings_normalized_train,
        flowdata_reference=references_normalized_train,
        tags=get_tags(context),
    )

    return autocalibration_model


@asset(required_resource_keys={"output_storage", "mlflow_resource"}, group_name="autocalibration")
def flow_estimations(
    context: AssetExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    embeddings_normalized: dict[str, list[Embedding]],
    config: FlowEstimationConfig,
) -> dict[str, list[FlowData]]:
    """Asset to estimate flows from embeddings using the autocalibration model."""

    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        mlflow_resource=context.resources.mlflow_resource,
        model_name=config.model_name,
        model_class=config.model_class,
        model_id=config.model_id,
        version=config.version,
        **config.model_params,
    )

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
                FlowData(
                    phase_name=phase,
                    timestamp=embedding.timestamp,
                    flowrate=estimation,
                    source_file=embedding.source_file,
                )
            )

    if context.job_name == Jobnames.autocalibration_inference:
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
                multiphase_flowdata=flowdata_in_file,
                filename=embedding_file.filename,
                logger=context.log,
                run_id=context.run_id,
                job_name=context.job_name,
            )

    return estimations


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
        flowdata_estimations=flow_estimations_aggregated,
        flowdata_references=references_aggregated,
        evaluation_results=evaluated_estimations,
        data_storage=context.resources.output_storage,
        jobname=context.job_name,
        logger=context.log,
    )

    return evaluated_estimations
