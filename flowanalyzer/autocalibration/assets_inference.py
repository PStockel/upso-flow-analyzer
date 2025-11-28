"""Module for Autocalibration inference assets (used in inference and test pipeline)"""

from dagster import AssetExecutionContext, Output, asset

from flowanalyzer.autocalibration.configs import LoadModelConfig
from flowanalyzer.autocalibration.ops.normalization_embedding import (
    EmbeddingNormalizationParameters,
    normalize_embeddings,
)
from flowanalyzer.autocalibration.ops.normalization_flow import (
    FlowNormalizationParameters,
    denormalize_flows,
)
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.ops.preprocessing import (
    EmbeddingPreprocessionParameters,
    preprocess_embeddings,
)
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.configs import LoadEmbeddingsConfig
from flowanalyzer.data.flow.flowdata import FlowData, save_flowdata_to_files
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="autocalibration_model",
)
def ac_loaded_model(
    context: AssetExecutionContext,
    ac_embedding_loading_config: LoadEmbeddingsConfig,
    ac_embedding_model_dict: dict,
    config: LoadModelConfig,
) -> Output[AbstractAutoCalibrationModel | None]:
    """Asset to load the autocalibration model."""
    if context.resources.set_configuration:
        autocalibration_model: None = None
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
            logger=context.log,
        )

        model_loading_config = load_config_from_run(
            run_id=autocalibration_model.run_id,
            config_class=LoadEmbeddingsConfig,
            subdir="",
            logger=context.log,
        )

        if (
            ac_embedding_loading_config.use_full_embeddings
            != model_loading_config.use_full_embeddings
        ):
            if model_loading_config.use_full_embeddings:
                error_msg = (
                    "Configurations mismatch: The model was trained with full embeddings,"
                    " but using postprocessed embeddings is configured for loading."
                )
                context.log.error(error_msg)
                raise AttributeError(error_msg)
            else:
                error_msg = (
                    "Configurations mismatch: The model was trained with postprocessed "
                    "embeddings, but using full embeddings is configured for loading."
                )
                context.log.error(error_msg)
                raise AttributeError(error_msg)

        if ac_embedding_loading_config.use_features != model_loading_config.use_features:
            if model_loading_config.use_features:
                error_msg = (
                    "Configurations mismatch: The model was trained with embeddings "
                    "extended with features, but using embeddings without features is "
                    "configured for loading."
                )
                context.log.error(error_msg)
                raise AttributeError(error_msg)
            else:
                error_msg = (
                    "Configurations mismatch: The model was trained with embeddings "
                    "without features, but using embeddings extended with features is "
                    "configured for loading."
                )
                context.log.error(error_msg)
                raise AttributeError(error_msg)
        if (
            ac_embedding_model_dict["run_id"]
            != autocalibration_model.embedding_model_config["embedding_model_run_id"]
        ):
            error_msg = (
                "The embedding model used to generate the embeddings does not match the "
                "embedding model stored in the autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)
    return Output(autocalibration_model, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
)
def ac_embeddings_normalized(
    context: AssetExecutionContext,
    ac_embeddings_loaded: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[list[Embedding]]:
    """Asset to normalize embeddings."""
    if context.resources.set_configuration:
        ac_embeddings_loaded = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        normalization_parameters = load_parameters_from_run(
            parameters_class=EmbeddingNormalizationParameters,
            run_id=ac_loaded_model.run_id,
            subdir="",
            logger=context.log,
        )

        ac_embeddings_loaded = normalize_embeddings(
            embeddings=ac_embeddings_loaded,
            normalization_parameters=normalization_parameters,
        )

    return Output(ac_embeddings_loaded, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
)
def ac_embedding_outliers(
    context: AssetExecutionContext,
    ac_embeddings_normalized: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[list[float]]:
    """Asset to detect embeddings that were not represented in the training set."""
    if context.resources.set_configuration:
        detected_outliers = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        try:
            model_outlier_detection_factor: OutlierDetectionModel = load_parameters_from_run(
                parameters_class=OutlierDetectionModel,
                run_id=ac_loaded_model.run_id,
                subdir="",
                logger=context.log,
            )

        except FileNotFoundError:
            context.log.info("Outlier detection is disabled. Returning zero outlier scores.")
            model_outlier_detection_factor: None = None

        if model_outlier_detection_factor is None:
            detected_outliers = [0.0 for _ in ac_embeddings_normalized]
        else:
            detected_outliers = model_outlier_detection_factor.detect_outliers(
                embeddings=ac_embeddings_normalized,
                logger=context.log,
            )
    return Output(detected_outliers, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
)
def ac_embeddings_preprocessed(
    context: AssetExecutionContext,
    ac_embeddings_normalized: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[Embedding]]]:
    """Asset to preprocess embeddings."""
    if context.resources.set_configuration:
        preprocessed_embeddings = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        try:
            model_preprocessing_parameters: EmbeddingPreprocessionParameters = (
                load_parameters_from_run(
                    parameters_class=EmbeddingPreprocessionParameters,
                    run_id=ac_loaded_model.run_id,
                    subdir="",
                    logger=context.log,
                )
            )
        except FileNotFoundError:
            context.log.info("Preprocessing is disabled. Returning original embeddings.")
            model_preprocessing_parameters: None = None

        preprocessed_embeddings = {phase: [] for phase in ac_loaded_model.flow_phases}
        for phase in preprocessed_embeddings.keys():
            if model_preprocessing_parameters is None:
                preprocessed_embeddings[phase] = ac_embeddings_normalized.copy()
                continue
            for embedding in ac_embeddings_normalized:
                preprocessed_embeddings[phase].append(
                    preprocess_embeddings(phase, embedding, model_preprocessing_parameters),
                )
    return Output(preprocessed_embeddings, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"},
    group_name="flows",
)
def ac_flow_estimations(
    context: AssetExecutionContext,
    ac_embedding_files: list[EmatSensorDataFile],
    ac_embeddings_preprocessed: dict[str, list[Embedding]],
    ac_embedding_outliers: list[float],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[FlowData]]]:
    """Asset to estimate flows from embeddings using the autocalibration model."""
    if context.resources.set_configuration:
        estimations = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        flow_normalization_parameters: FlowNormalizationParameters = load_parameters_from_run(
            parameters_class=FlowNormalizationParameters,
            run_id=ac_loaded_model.run_id,
            subdir="",
            logger=context.log,
        )

        estimations = {}
        for phase, embeddings in ac_embeddings_preprocessed.items():
            estimations[phase] = []

            for idx, embedding in enumerate(embeddings):
                normalized_estimated_flowrate = ac_loaded_model.predict_flowrate(
                    phase=phase,
                    embedding=embedding,
                )
                estimated_flowrate = denormalize_flows(
                    phase=phase,
                    flow=normalized_estimated_flowrate,
                    normalization_parameters=flow_normalization_parameters,
                )
                estimations[phase].append(
                    FlowData(
                        phase_name=phase,
                        timestamp=embedding.timestamp,
                        flowrate=estimated_flowrate,
                        source_file=embedding.source_file,
                        outlier_score=ac_embedding_outliers[idx],
                    ),
                )

        if context.job_name == Jobnames.autocalibration_inference:
            for embedding_file in ac_embedding_files:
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

        update_processed_timestamps(
            files=ac_embedding_files,
            output_storage=context.resources.output_storage,
            job_name=context.job_name,
            logger=context.log,
        )

    return Output(estimations, metadata=metadata)
