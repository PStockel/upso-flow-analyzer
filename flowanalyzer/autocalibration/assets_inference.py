"""Module for Autocalibration inference assets (used in inference and test pipeline)"""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset
from flowanalyzer.autocalibration.configs import (
    AcPreprocessingConfig,
    InferenceAggregationConfig,
    LoadEmbeddingsConfig,
    LoadModelConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import AggregationParams
from flowanalyzer.autocalibration.ops.normalization_embedding import EmbeddingNormalizationParams
from flowanalyzer.autocalibration.ops.normalization_flow import (
    FlowNormalizationParams,
)
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.ops.preprocessing.crosscorr import CrossCorrPreprocessing
from flowanalyzer.autocalibration.ops.preprocessing.gramschmidt import GramSchmidtPreprocessing
from flowanalyzer.autocalibration.ops.temperature_correction import (
    TemperatureCorrectionModel,
)
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.flow.flowdata import FlowData, save_flowdata_to_files
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@multi_asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="autocalibration_model",
    outs={
        "ac_loaded_model": AssetOut(),
        "ac_embedding_loading_config_loaded": AssetOut(),
    },
)
def ac_load_model(
    context: AssetExecutionContext,
    config: LoadModelConfig,
):
    """Asset to load the autocalibration model."""
    if context.resources.set_configuration:
        autocalibration_model: None = None
        model_loading_config = LoadEmbeddingsConfig()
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

    yield Output(autocalibration_model, output_name="ac_loaded_model", metadata=metadata)
    yield Output(
        model_loading_config, output_name="ac_embedding_loading_config_loaded", metadata=metadata
    )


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
            parameters_class=EmbeddingNormalizationParams,
            run_id=ac_loaded_model.run_id,
            subdir="",
            logger=context.log,
        )

        ac_embeddings_loaded = normalization_parameters.apply(
            data=ac_embeddings_loaded, logger=context.log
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
            outlier_detection_model: OutlierDetectionModel = load_parameters_from_run(
                parameters_class=OutlierDetectionModel,
                run_id=ac_loaded_model.run_id,
                subdir="",
                logger=context.log,
            )

        except FileNotFoundError:
            context.log.info("Outlier detection is disabled. Returning zero outlier scores.")
            outlier_detection_model: None = None

        if outlier_detection_model is None:
            detected_outliers = [0.0 for _ in ac_embeddings_normalized]
        else:
            detected_outliers = outlier_detection_model.apply(
                data=ac_embeddings_normalized,
                logger=context.log,
            )
    return Output(detected_outliers, metadata=metadata)


@multi_asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
    outs={"ac_embeddings_aggregated": AssetOut(), "ac_inference_aggregation_config": AssetOut()},
)
def ac_embeddings_aggregation(
    context: AssetExecutionContext,
    ac_embeddings_normalized: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
    config: InferenceAggregationConfig,
):
    """Asset to aggregate embeddings."""
    if context.resources.set_configuration:
        ac_embeddings_normalized = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        aggregation_parameters: AggregationParams = load_parameters_from_run(
            parameters_class=AggregationParams,
            run_id=ac_loaded_model.run_id,
            subdir="",
            logger=context.log,
        )
        ac_embeddings_normalized = aggregation_parameters.apply(
            data=ac_embeddings_normalized,
            apply_aggregation=config.apply_aggregation,
            aggregation_time=config.aggregation_time,
            logger=context.log,
        )

    yield Output(
        ac_embeddings_normalized, output_name="ac_embeddings_aggregated", metadata=metadata
    )
    yield Output(config, output_name="ac_inference_aggregation_config", metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
)
def ac_embeddings_preprocessed(
    context: AssetExecutionContext,
    ac_embeddings_aggregated: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[Embedding]]]:
    """Asset to extract the embedding dimensions most relevant for flow estimation."""
    if context.resources.set_configuration:
        preprocessed_embeddings = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None

        preprocessing_config: AcPreprocessingConfig = load_config_from_run(
            run_id=ac_loaded_model.run_id,
            config_class=AcPreprocessingConfig,
            subdir="",
            logger=context.log,
        )
        preprocessing_cls = (
            GramSchmidtPreprocessing
            if preprocessing_config.add_gramschmidt_orthogonalization
            else CrossCorrPreprocessing
        )
        try:
            model_preprocessing_parameters = load_parameters_from_run(
                parameters_class=preprocessing_cls,
                run_id=ac_loaded_model.run_id,
                subdir="",
                logger=context.log,
            )
        except FileNotFoundError:
            context.log.info("Preprocessing is disabled. Returning original embeddings.")
            model_preprocessing_parameters: None = None

        preprocessed_embeddings = {
            phase: ac_embeddings_aggregated.copy() for phase in ac_loaded_model.flow_phases
        }
        if model_preprocessing_parameters is not None:
            preprocessed_embeddings = model_preprocessing_parameters.apply(
                data=preprocessed_embeddings, logger=context.log
            )
    return Output(preprocessed_embeddings, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
)
def ac_embeddings_temperature_corrected(
    context: AssetExecutionContext,
    ac_embeddings_preprocessed: dict[str, list[Embedding]],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
) -> Output[dict[str, list[Embedding]]]:
    """Asset to correct embeddings for temperature effects."""
    if context.resources.set_configuration:
        temperature_corrected_embeddings = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        try:
            temperature_correction_model: TemperatureCorrectionModel = load_parameters_from_run(
                parameters_class=TemperatureCorrectionModel,
                run_id=ac_loaded_model.run_id,
                subdir="",
                logger=context.log,
            )
        except FileNotFoundError:
            context.log.info("Temperature correction is disabled. Returning original embeddings.")
            temperature_correction_model: None = None

        if temperature_correction_model is None:
            temperature_corrected_embeddings = ac_embeddings_preprocessed
        else:
            temperature_corrected_embeddings = temperature_correction_model.apply(
                data=ac_embeddings_preprocessed,
                logger=context.log,
            )

    return Output(temperature_corrected_embeddings, metadata=metadata)


@asset(
    required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"},
    group_name="flows",
)
def ac_flow_estimations(
    context: AssetExecutionContext,
    ac_embedding_files: list[EmatSensorDataFile],
    ac_embeddings_temperature_corrected: dict[str, list[Embedding]],
    ac_embedding_outliers: list[float],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
    ac_inference_aggregation_config: InferenceAggregationConfig,
) -> Output[dict[str, list[FlowData]]]:
    """Asset to estimate flows from embeddings using the autocalibration model."""
    if context.resources.set_configuration:
        estimations = {}
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        flow_normalization_parameters: FlowNormalizationParams = load_parameters_from_run(
            parameters_class=FlowNormalizationParams,
            run_id=ac_loaded_model.run_id,
            subdir="",
            logger=context.log,
        )

        estimations = {}

        estimations = ac_loaded_model.predict_flowrates(
            embeddings=ac_embeddings_temperature_corrected
        )
        estimations = flow_normalization_parameters.apply_denormalization(
            flowdata=estimations,
            logger=context.log,
        )
        for phase, phase_estimations in estimations.items():
            for idx, flow in enumerate(phase_estimations):
                flow.outlier_score = ac_embedding_outliers[idx]

        if context.job_name == Jobnames.autocalibration_inference:
            if ac_inference_aggregation_config.apply_aggregation:
                first_phase = next(iter(estimations.keys()))
                output_embedding_files = [
                    embedding.source_file
                    for embedding in ac_embeddings_temperature_corrected[first_phase]
                ]
            else:
                output_embedding_files = ac_embedding_files

            for embedding_file in output_embedding_files:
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
