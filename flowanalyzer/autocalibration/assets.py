"""Assets for preprocessing EMAT sensor data and reference data."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import (
    AggregationConfig,
    AggregationTestConfig,
    AutoCalibrationConfig,
    EvaluationConfig,
    LoadModelConfig,
    NormalizationConfig,
    OutlierDetectionConfig,
    PreprocessingConfig,
    ReferencePreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_embeddings_to_reference,
    aggregate_flowdata_to_reference,
    get_phase_list,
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
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetection
from flowanalyzer.autocalibration.ops.preprocessing import (
    PreprocessingParameters,
    preprocess_embeddings,
)
from flowanalyzer.autocalibration.ops.reference_filtering import filter_reference
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.flow.flowdata import FlowData, save_flowdata_to_files
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run,
    log_eval_run_to_model,
    log_model_to_eval_run,
)
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"}, group_name="autocalibration"
)
def loaded_autocalibration_model(
    context: AssetExecutionContext,
    embeddings_config_dict: dict,
    config: LoadModelConfig,
) -> Output[AbstractAutoCalibrationModel | None]:
    """Asset to create embeddings from sampled EMAT sensor data."""
    if context.resources.set_configuration:
        autocalibration_model: None = None
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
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
                error_msg = "The model was trained with full embeddings."
                context.log.error(error_msg)
                raise AttributeError(error_msg)
            else:
                error_msg = "The model was trained with postprocessed embeddings."
                context.log.error(error_msg)
                raise AttributeError(error_msg)

        if (
            embeddings_config_dict["use_features"]
            != autocalibration_model.embeddings_config["use_features"]
        ):
            if autocalibration_model.embeddings_config["use_features"]:
                error_msg = "The model was trained with embeddings extended with features."
                context.log.error(error_msg)
                raise AttributeError(error_msg)
            else:
                error_msg = "The model was trained without embeddings extended with features."
                context.log.error(error_msg)
                raise AttributeError(error_msg)
    return Output(autocalibration_model, metadata=metadata)


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_train")
def references_prefiltered(
    context: AssetExecutionContext,
    references_loaded: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Asset to prefilter reference data."""

    prefiltered_references = {}
    if not config.apply_preprocessing:
        context.log.info("Reference Prefiltering is disabled. Returning original reference data.")
        prefiltered_references = references_loaded

    else:
        context.log.info("Applying prefiltering to reference data.")
        for phase, flowdata_list in references_loaded.items():
            prefiltered_references[phase] = filter_reference(
                flowdata_list=flowdata_list,
                max_time_diff=config.max_time_diff,
                window_size=config.median_filter_window_size,
            )

    return prefiltered_references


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
    embeddings_loaded: list[Embedding],
    references_prefiltered: dict[str, list[FlowData]],
    config: NormalizationConfig,
):
    """Asset to fit normalization parameters for reference data and embeddings."""

    normalization_parameters = NormalizationParameters(
        use_robust_scaler=config.use_robust_scaler,
        noise_clip_factor=config.noise_clip_factor,
    )

    normalization_parameters.update(
        embeddings=embeddings_loaded,
        flowdata_for_phases=references_prefiltered,
    )

    embeddings_normalized_train = normalize_embeddings(
        embeddings=embeddings_loaded,
        normalization_parameters=normalization_parameters,
    )
    references_normalized_train = normalize_flows(
        flowdata_for_phases=references_prefiltered,
        normalization_parameters=normalization_parameters,
    )

    yield Output(embeddings_normalized_train, output_name="embeddings_normalized_train")
    yield Output(references_normalized_train, output_name="references_normalized_train")
    yield Output(normalization_parameters, output_name="autocalibration_normalization_parameters")


@asset(required_resource_keys={"output_storage", "set_configuration"}, group_name="autocalibration")
def embeddings_normalized(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    loaded_autocalibration_model: AbstractAutoCalibrationModel | None,
) -> Output[list[Embedding]]:
    """Asset to normalize embeddings."""
    if context.resources.set_configuration:
        embeddings_loaded = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        if loaded_autocalibration_model.normalization_parameters:
            normalization_parameters = loaded_autocalibration_model.normalization_parameters
        else:
            error_msg = (
                "Data could not be normalized, as no normalization parameters were "
                "found in the autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)

        embeddings_loaded = normalize_embeddings(
            embeddings=embeddings_loaded,
            normalization_parameters=normalization_parameters,
        )

    return Output(embeddings_loaded, metadata=metadata)


@asset(
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
)
def outlier_detection_model(
    context: AssetExecutionContext,
    embeddings_normalized_train: list[Embedding],
    config: OutlierDetectionConfig,
):
    """Asset to fit the outlier detection model."""
    outlier_detection_model = OutlierDetection(n_neighbors=config.n_neighbors)
    outlier_detection_model.fit(embeddings=embeddings_normalized_train, logger=context.log)

    return outlier_detection_model


@asset(required_resource_keys={"output_storage", "set_configuration"}, group_name="autocalibration")
def outlier_detections(
    context: AssetExecutionContext,
    embeddings_normalized: list[Embedding],
    loaded_autocalibration_model: AbstractAutoCalibrationModel | None,
) -> Output[list[float]]:
    """Asset to detect embeddings that were not represented in the training set."""
    if context.resources.set_configuration:
        detected_outliers = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        if loaded_autocalibration_model.outlier_detection_model is not None:
            detected_outliers = (
                loaded_autocalibration_model.outlier_detection_model.detect_outliers(
                    embeddings=embeddings_normalized,
                    logger=context.log,
                )
            )

        else:
            error_msg = (
                "Embeddings could not be processed as no outlier detection model was "
                "found in the autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)

    return Output(detected_outliers, metadata=metadata)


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
    embeddings_normalized_train: list[Embedding],
    references_normalized_train: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_normalized_train)} embeddings and "
        f" {len(references_normalized_train)} reference data items.",
    )

    if config.combine_to_liquid:
        aligned_timestamps = True
        context.log.info(" For combining to liquid phase, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    embeddings_aggregated_with_reference, references_aggregated_with_reference = (
        aggregate_embeddings_to_reference(
            embeddings=embeddings_normalized_train,
            reference_flowdata=references_normalized_train,
            separator_sampling_time=config.separator_sampling_time,
            aligned_timestamps_between_phases=aligned_timestamps,
            combine_to_liquid=config.combine_to_liquid,
        )
    )

    config_dict = config.model_dump()
    config_dict["aligned_timestamps_between_phases"] = aligned_timestamps

    yield Output(
        embeddings_aggregated_with_reference,
        output_name="embeddings_aggregated_with_reference",
    )
    yield Output(
        references_aggregated_with_reference,
        output_name="references_aggregated_with_reference",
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
    config: AggregationTestConfig,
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

    if aggregation_dict["combine_to_liquid"]:
        aligned_timestamps = True
        context.log.info(" For combining to liquid phase, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    flow_estimations_aggregated, references_aggregated = aggregate_flowdata_to_reference(
        estimations=flow_estimations,
        reference_flowdata=references_loaded,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=aligned_timestamps,
        combine_to_liquid=aggregation_dict["combine_to_liquid"],
    )
    context.log.info(
        f"Aggregated {len(flow_estimations)} flow estimations and "
        f"{len(references_loaded)} reference data items.",
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")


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
        apply_preprocessing=config.apply_preprocessing,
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
                    preprocess_embeddings(
                        phase=phase,
                        embedding=embedding,
                        preprocessing_parameters=preprocessing_parameters,
                    ),
                )
    yield Output(preprocessed_embeddings, output_name="embeddings_preprocessed_train")
    yield Output(preprocessing_parameters, output_name="autocalibration_preprocessing_parameters")


@asset(required_resource_keys={"output_storage", "set_configuration"}, group_name="autocalibration")
def embeddings_preprocessed(
    context: AssetExecutionContext,
    embeddings_normalized: list[Embedding],
    loaded_autocalibration_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[Embedding]]]:
    """Asset to preprocess embeddings."""
    if context.resources.set_configuration:
        preprocessed_embeddings = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        if loaded_autocalibration_model.aggregation:
            aggregation_dict = loaded_autocalibration_model.aggregation
        else:
            error_msg = (
                "Embeddings could not be aggregated, as no aggregation dictionary found in "
                "autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)

        if loaded_autocalibration_model.preprocessing_parameters:
            preprocessing_parameters = loaded_autocalibration_model.preprocessing_parameters
        else:
            error_msg = (
                "Embeddings could not be preprocessed, as no preprocessing parameters were "
                "found in the autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)

        phases = get_phase_list(aggregation_dict["combine_to_liquid"])
        if not preprocessing_parameters.apply_preprocessing:
            context.log.info("Preprocessing is disabled. Returning original embeddings.")
            preprocessed_embeddings = {phase: embeddings_normalized.copy() for phase in phases}
        else:
            preprocessed_embeddings = {}
            for phase in phases:
                preprocessed_embeddings[phase] = []
                for embedding in embeddings_normalized:
                    preprocessed_embeddings[phase].append(
                        preprocess_embeddings(phase, embedding, preprocessing_parameters)
                    )
    return Output(preprocessed_embeddings, metadata=metadata)


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_train")
def autocalibration_model(
    context: AssetExecutionContext,
    embeddings_preprocessed_train: dict[str, list[Embedding]],
    references_aggregated_with_reference: dict[str, list[FlowData]],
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
        embeddings=embeddings_preprocessed_train,
        flowdata_reference=references_aggregated_with_reference,
        tags=get_tags(context),
    )

    return autocalibration_model


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_train")
def logged_autocalibration_model(  # noqa PLR0913
    context: AssetExecutionContext,
    autocalibration_preprocessing_parameters: PreprocessingParameters,
    autocalibration_normalization_parameters: NormalizationParameters,
    outlier_detection_model: OutlierDetection,
    autocalibration_model: AbstractAutoCalibrationModel,
    embeddings_config_dict: dict,
):
    """Asset to log the autocalibration model to mlflow."""

    autocalibration_model.normalization_parameters = autocalibration_normalization_parameters
    autocalibration_model.preprocessing_parameters = autocalibration_preprocessing_parameters
    autocalibration_model.outlier_detection_model = outlier_detection_model
    autocalibration_model.embeddings_config = embeddings_config_dict

    run_id = context.resources.mlflow_resource.mlflow_run_id

    log_abstract_model(
        model=autocalibration_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)


@asset(
    required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"},
    group_name="autocalibration",
)
def flow_estimations(
    context: AssetExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    embeddings_preprocessed: dict[str, list[Embedding]],
    outlier_detections: list[float],
    loaded_autocalibration_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[FlowData]]]:
    """Asset to estimate flows from embeddings using the autocalibration model."""
    if context.resources.set_configuration:
        estimations = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        normalization_parameters = loaded_autocalibration_model.normalization_parameters

        estimations = {}
        for phase, embeddings in embeddings_preprocessed.items():
            estimations[phase] = []

            for idx, embedding in enumerate(embeddings):
                normalized_estimated_flowrate = loaded_autocalibration_model.predict_flowrate(
                    phase=phase,
                    embedding=embedding,
                )
                estimated_flowrate = denormalize_flows(
                    phase=phase,
                    flow=normalized_estimated_flowrate,
                    normalization_parameters=normalization_parameters,
                )
                estimations[phase].append(
                    FlowData(
                        phase_name=phase,
                        timestamp=embedding.timestamp,
                        flowrate=estimated_flowrate,
                        source_file=embedding.source_file,
                        outlier_score=outlier_detections[idx],
                    ),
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
                save_flowdata_to_files(
                    data_storage=context.resources.output_storage,
                    multiphase_flowdata=flowdata_in_file,
                    filename=embedding_file.filename,
                    logger=context.log,
                    job_name=context.job_name,
                )
            log_model_to_eval_run(model_run_id=loaded_autocalibration_model.run_id)

        update_processed_timestamps(
            files=embedding_files,
            output_storage=context.resources.output_storage,
            job_name=context.job_name,
            logger=context.log,
        )

    return Output(estimations, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_eval",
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
    log_dagster_run(context=context)

    log_model_to_eval_run(model_run_id=loaded_autocalibration_model.run_id)
    log_eval_run_to_model(model_run_id=loaded_autocalibration_model.run_id)
