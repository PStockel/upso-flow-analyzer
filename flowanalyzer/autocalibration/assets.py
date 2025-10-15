"""Assets for preprocessing EMAT sensor data and reference data."""

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import (
    AggregationConfig,
    AutoCalibrationConfig,
    EvaluationConfig,
    LoadModelConfig,
    PreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_embeddings_to_reference,
    aggregate_flowdata_to_reference,
    distribute_embeddings_to_phases,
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
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration")
def loaded_autocalibration_model(
    context: AssetExecutionContext, embeddings_config_dict: dict, config: LoadModelConfig
) -> AbstractAutoCalibrationModel:
    """Asset to create embeddings from sampled EMAT sensor data."""

    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        model_name=config.registered_model_name,
        model_class=config.model_class,
        run_id=config.run_id,
        version=config.version,
        alias=config.alias,
        logger=context.log,
    )

    if (
        embeddings_config_dict["use_full_embeddings"]
        != autocalibration_model.embeddings_config["use_full_embeddings"]
    ):
        if autocalibration_model.embeddings_config["use_full_embeddings"]:
            context.log.error("The model was trained with full embeddings.")
        else:
            context.log.error("The model was trained with postprocessed embeddings.")

    return autocalibration_model


@multi_asset(
    group_name="autocalibration_train",
    outs={
        "embeddings_aggregated_with_reference": AssetOut(),
        "references_aggregated_with_reference": AssetOut(),
        "aggregation_dict": AssetOut(),
    },
)
def embeddings_aggregated_with_reference(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    references_loaded: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_loaded)} embeddings and "
        f" {len(references_loaded)} reference data items."
    )

    if config.combine_to_liquid:
        aligned_timestamps = True
        context.log.info(" For combining to liquid phase, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    embeddings_aggregated_with_reference, references_aggregated_with_reference = (
        aggregate_embeddings_to_reference(
            embeddings=embeddings_loaded,
            reference_flowdata=references_loaded,
            separator_sampling_time=config.separator_sampling_time,
            aligned_timestamps_between_phases=aligned_timestamps,
            combine_to_liquid=config.combine_to_liquid,
        )
    )

    config_dict = config.model_dump()
    config_dict["aligned_timestamps_between_phases"] = aligned_timestamps

    yield Output(
        embeddings_aggregated_with_reference, output_name="embeddings_aggregated_with_reference"
    )
    yield Output(
        references_aggregated_with_reference, output_name="references_aggregated_with_reference"
    )
    yield Output(config_dict, output_name="aggregation_dict")


@multi_asset(
    group_name="autocalibration_eval",
    outs={"flow_estimations_aggregated": AssetOut(), "references_aggregated": AssetOut()},
)
def flowdata_aggregated_with_reference(
    context: AssetExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    references_loaded: dict[str, list[FlowData]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    if loaded_autocalibration_model.aggregation:
        aggregation_dict = loaded_autocalibration_model.aggregation
    else:
        error_msg = (
            "Flow data could not be aggregated, as no aggregation dictionary found in "
            "autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

    flow_estimations_aggregated, references_aggregated = aggregate_flowdata_to_reference(
        estimations=flow_estimations,
        reference_flowdata=references_loaded,
        separator_sampling_time=aggregation_dict["separator_sampling_time"],
        aligned_timestamps_between_phases=aggregation_dict["aligned_timestamps_between_phases"],
        combine_to_liquid=aggregation_dict["combine_to_liquid"],
    )
    context.log.info(
        f"Aggregated {len(flow_estimations)} flow estimations and "
        f"{len(references_loaded)} reference data items."
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")


@asset(group_name="autocalibration")
def embeddings_per_phase(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[Embedding]]:
    """Asset to aggregate the embeddings in inference."""

    if loaded_autocalibration_model.aggregation:
        aggregation_dict = loaded_autocalibration_model.aggregation
    else:
        error_msg = (
            "Embeddings could not be aggregated, as no aggregation dictionary found in "
            "autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

    embeddings_per_phase = distribute_embeddings_to_phases(
        embeddings=embeddings_loaded,
        combine_to_liquid=aggregation_dict["combine_to_liquid"],
    )

    context.log.info(
        f"Aggregated {len(embeddings_loaded)} embeddings into "
        f"{len(embeddings_per_phase.keys())} phases "
        f"(f'{[key for key in embeddings_per_phase.keys()]}')."
    )

    return embeddings_per_phase


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
    outs={
        "embeddings_preprocessed_train": AssetOut(),
        "autocalibration_preprocessing_parameters": AssetOut(),
    },
)
def embeddings_preprocessed_train(
    context: AssetExecutionContext,
    embeddings_aggregated_with_reference: dict[str, list[Embedding]],
    references_aggregated_with_reference: dict[str, list[FlowData]],
    config: PreprocessingConfig,
):
    """Asset to fit the preprocessing parameters."""
    preprocessing_parameters = PreprocessingParameters(
        apply_preprocessing=config.apply_preprocessing
    )

    preprocessed_embeddings = {}
    if not preprocessing_parameters.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        preprocessed_embeddings = embeddings_aggregated_with_reference

    else:
        context.log.info("Applying preprocessing to embeddings.")
        for phase, embeddings in embeddings_aggregated_with_reference.items():
            # Fit preprocessing parameters
            preprocessing_parameters.update(
                phase=phase,
                embeddings=embeddings,
                flow_data_list=references_aggregated_with_reference[phase],
                number_of_selected_features=config.number_of_selected_features,
                logger=context.log,
            )

        for phase, embeddings in embeddings_aggregated_with_reference.items():
            # Create preprocessed embeddings
            preprocessed_embeddings[phase] = []
            for embedding in embeddings:
                preprocessed_embeddings[phase].append(
                    preprocess_embeddings(phase, embedding, preprocessing_parameters)
                )
    yield Output(preprocessed_embeddings, output_name="embeddings_preprocessed_train")
    yield Output(preprocessing_parameters, output_name="autocalibration_preprocessing_parameters")


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration")
def embeddings_preprocessed(
    context: AssetExecutionContext,
    embeddings_per_phase: dict[str, list[Embedding]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[Embedding]]:
    """Asset to preprocess embeddings."""

    if loaded_autocalibration_model.preprocessing_parameters:
        preprocessing_parameters = loaded_autocalibration_model.preprocessing_parameters
    else:
        error_msg = (
            "Embeddings could not be preprocessed, as no preprocessing parameters were "
            "found in the autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

    if not preprocessing_parameters.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        return embeddings_per_phase
    else:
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
    outs={
        "embeddings_normalized_train": AssetOut(),
        "references_normalized_train": AssetOut(),
        "autocalibration_normalization_parameters": AssetOut(),
    },
)
def normalization_train(
    context: AssetExecutionContext,
    embeddings_preprocessed_train: dict[str, list[Embedding]],
    references_aggregated_with_reference: dict[str, list[FlowData]],
):
    """Asset to fit normalization parameters for reference data and embeddings."""

    normalization_parameters = NormalizationParameters()

    for phase, embeddings in embeddings_preprocessed_train.items():
        embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])
        reference_array = np.array(
            [flow_data.flowrate for flow_data in references_aggregated_with_reference[phase]]
        )
        normalization_parameters.update(phase, embeddings_array, reference_array)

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
    yield Output(normalization_parameters, output_name="autocalibration_normalization_parameters")


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration")
def embeddings_normalized(
    context: AssetExecutionContext,
    embeddings_preprocessed: dict[str, list[Embedding]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[Embedding]]:
    """Asset to normalize embeddings."""

    if loaded_autocalibration_model.normalization_parameters:
        normalization_parameters = loaded_autocalibration_model.normalization_parameters
    else:
        error_msg = (
            "Data could not be normalized, as no normalization parameters were "
            "found in the autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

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
    context: AssetExecutionContext,
    references_aggregated: dict[str, list[FlowData]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[FlowData]]:
    """Asset to normalized references."""

    if loaded_autocalibration_model.normalization_parameters:
        normalization_parameters = loaded_autocalibration_model.normalization_parameters
    else:
        error_msg = (
            "Data could not be normalized, as no normalization parameters were "
            "found in the autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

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


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_train")
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_normalized_train: dict[str, list[Embedding]],
    references_normalized_train: dict[str, list[FlowData]],
    aggregation_dict: dict,
    config: AutoCalibrationConfig,
) -> AbstractAutoCalibrationModel:
    """Asset to train the autocalibration model."""

    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        model_name=config.model_name,
        model_class=config.model_class,
        aggregation=aggregation_dict,
        **config.model_params,
    )

    autocalibration_model.fit(
        embeddings=embeddings_normalized_train,
        flowdata_reference=references_normalized_train,
        tags=get_tags(context),
    )

    return autocalibration_model


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_train")
def logged_autocalibration_model(
    context: AssetExecutionContext,
    autocalibration_preprocessing_parameters: PreprocessingParameters,
    autocalibration_normalization_parameters: NormalizationParameters,
    autocalibration_model: AbstractAutoCalibrationModel,
    embeddings_config_dict: dict,
):
    """Asset to log the autocalibration model to mlflow."""

    autocalibration_model.normalization_parameters = autocalibration_normalization_parameters
    autocalibration_model.preprocessing_parameters = autocalibration_preprocessing_parameters
    autocalibration_model.embeddings_config = embeddings_config_dict

    run_id = context.resources.mlflow_resource.mlflow_run_id

    log_abstract_model(
        model=autocalibration_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)


@asset(required_resource_keys={"output_storage", "mlflow_resource"}, group_name="autocalibration")
def flow_estimations(
    context: AssetExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    embeddings_normalized: dict[str, list[Embedding]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[FlowData]]:
    """Asset to estimate flows from embeddings using the autocalibration model."""

    normalization_parameters = loaded_autocalibration_model.normalization_parameters

    estimations = {}
    for phase, embeddings in embeddings_normalized.items():
        estimations[phase] = []

        for embedding in embeddings:
            estimation = loaded_autocalibration_model.predict_flowrate(phase, embedding)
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


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"}, group_name="autocalibration_eval"
)
def evaluation_results(
    context: AssetExecutionContext,
    flow_estimations_aggregated: dict[str, list[FlowData]],
    references_aggregated: dict[str, list[FlowData]],
    loaded_autocalibration_model: AbstractAutoCalibrationModel,
    config: EvaluationConfig,
):
    """Asset to evaluate estimation results."""

    evaluated_estimations = evaluate_estimations(
        flowdata_estimations=flow_estimations_aggregated,
        flowdata_references=references_aggregated,
        model_run_id=loaded_autocalibration_model.run_id,
        dagster_run_id=context.run_id,
        train_test_separation_date=config.train_test_separation_date,
        logger=context.log,
    )

    save_evaluation_results(
        flowdata_estimations=flow_estimations_aggregated,
        flowdata_references=references_aggregated,
        evaluation_results=evaluated_estimations,
        data_storage=context.resources.output_storage,
        jobname=context.job_name,
        logger=context.log,
    )
