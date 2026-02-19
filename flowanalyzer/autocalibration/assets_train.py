"""Module for AutoCalibration training assets (used in train pipeline)."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset
from flowanalyzer.autocalibration.configs import (
    AcModelConfig,
    AcPreprocessingConfig,
    AcTemperatureCorrectionConfig,
    AggregationConfig,
    EmbeddingNormalizationConfig,
    FlowNormalizationConfig,
    OutlierDetectionConfig,
    ReferencePreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import AggregationParams
from flowanalyzer.autocalibration.ops.evaluation import log_evaluation_figures
from flowanalyzer.autocalibration.ops.logging import log_feature_indices
from flowanalyzer.autocalibration.ops.normalization_embedding import EmbeddingNormalizationParams
from flowanalyzer.autocalibration.ops.normalization_flow import FlowNormalizationParams
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.ops.preprocessing.crosscorr import CrossCorrPreprocessing
from flowanalyzer.autocalibration.ops.preprocessing.gramschmidt import (
    GramSchmidtPreprocessing,
)
from flowanalyzer.autocalibration.ops.reference_filtering import filter_reference
from flowanalyzer.autocalibration.ops.temperature_correction import (
    TemperatureCorrectionModel,
)
from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.constants import MAX_EMBEDDING_DIMENSION
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.registry import add_description_to_run
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.mlflowutils import get_measurement_names_from_embedding_model_run_id


@asset(required_resource_keys={"output_storage"}, group_name="references")
def ac_embedding_references_filtered(
    context: AssetExecutionContext,
    ac_embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Asset to prefilter reference data."""

    prefiltered_references = {}

    context.log.info("Applying prefiltering to reference data.")
    for phase, flowdata_list in ac_embedding_references.items():
        prefiltered_references[phase] = filter_reference(
            flowdata_list=flowdata_list,
            apply_outlier_removal=config.apply_outlier_removal,
            max_time_diff=config.max_time_diff,
            mad_outlier_threshold=config.mad_outlier_threshold,
            apply_moving_average=config.apply_moving_average,
            filter_window_duration=config.filter_window_duration,
            logger=context.log,
        )

    return prefiltered_references


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_embedding_normalization_parameters(
    context: AssetExecutionContext,
    ac_embeddings_loaded_train: list[Embedding],
    config: EmbeddingNormalizationConfig,
):
    """Asset to fit normalization parameters for embeddings."""

    embedding_normalization_parameters = EmbeddingNormalizationParams(
        scale_metric=config.scale_metric,
        relative_noise_floor=config.relative_noise_floor,
    )
    embedding_normalization_parameters.update(
        data=ac_embeddings_loaded_train,
        logger=context.log,
    )

    return Output(embedding_normalization_parameters)


@asset(
    group_name="autocalibration_train",
)
def ac_embeddings_normalized_train(
    context: AssetExecutionContext,
    ac_embeddings_loaded_train: list[Embedding],
    ac_embedding_normalization_parameters: EmbeddingNormalizationParams,
):
    """Asset to normalize embeddings for training."""

    embeddings_normalized_train = ac_embedding_normalization_parameters.apply(
        data=ac_embeddings_loaded_train, logger=context.log
    )

    return embeddings_normalized_train


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_outlier_detection_model(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    config: OutlierDetectionConfig,
):  # -> OutlierDetectionModel | None (commented out because of dagster Output typing)
    """Asset to fit the outlier detection model."""

    if not config.apply_outlier_detection:
        context.log.info("Outlier detection is disabled. Returning None.")
        outlier_detection_model = None
    else:
        outlier_detection_model = OutlierDetectionModel(n_neighbors=config.n_neighbors)
        outlier_detection_model.fit(data=ac_embeddings_normalized_train, logger=context.log)
    return Output(outlier_detection_model)


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_aggregation_parameters(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    config: AggregationConfig,
):
    """Asset to fit aggregation parameters ."""

    run_config = get_run_config(context)
    one_model_for_all = run_config["ops"]["ac_model"]["config"].get("one_model_for_all", True)

    if config.combine_to_liquid or one_model_for_all:
        aligned_timestamps = True
        context.log.info(
            " For combining to liquid phase or using only one model for all phases, "
            "timestamps have to be aligned."
        )
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    aggregation_parameters = AggregationParams(
        hist_minmax_metric=config.hist_minmax_metric,
        add_histogram_features=config.add_histogram_features,
        n_hist_bins=config.n_hist_bins,
        combine_to_liquid=config.combine_to_liquid,
        aligned_timestamps_between_phases=aligned_timestamps,
        separator_sampling_time=config.separator_sampling_time,
    )
    aggregation_parameters.update(
        data=ac_embeddings_normalized_train,
        logger=context.log,
    )

    return Output(aggregation_parameters)


@multi_asset(
    required_resource_keys={"mlflow_resource"},
    outs={
        "ac_embeddings_aggregated_with_reference": AssetOut(),
        "ac_references_aggregated_to_embeddings": AssetOut(),
    },
    group_name="autocalibration_train",
)
def ac_aggregate_embeddings_with_reference(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    ac_embedding_references_filtered: dict[str, list[FlowData]],
    ac_aggregation_parameters: AggregationParams,
):
    """Asset to aggregate the embeddings according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(ac_embeddings_normalized_train)} embeddings and "
        f" {len(ac_embedding_references_filtered)} reference data items.",
    )

    (embeddings_aggregated_with_reference, references_aggregated_to_embeddings) = (
        ac_aggregation_parameters.apply_to_embeddings(
            data=ac_embeddings_normalized_train,
            reference_flowdata=ac_embedding_references_filtered,
            logger=context.log,
        )
    )

    yield Output(
        embeddings_aggregated_with_reference,
        output_name="ac_embeddings_aggregated_with_reference",
    )
    yield Output(
        references_aggregated_to_embeddings,
        output_name="ac_references_aggregated_to_embeddings",
    )


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_flow_normalization_parameters(
    context: AssetExecutionContext,
    ac_references_aggregated_to_embeddings: dict[str, list[FlowData]],
    config: FlowNormalizationConfig,
):
    """Asset to fit normalization parameters for reference data ."""

    flow_normalization_parameters = FlowNormalizationParams(
        scale_metric=config.scale_metric,
    )
    flow_normalization_parameters.update(
        data=ac_references_aggregated_to_embeddings,
        logger=context.log,
    )

    return Output(flow_normalization_parameters)


@asset(
    group_name="autocalibration_train",
)
def ac_references_normalized_train(
    context: AssetExecutionContext,
    ac_references_aggregated_to_embeddings: dict[str, list[FlowData]],
    ac_flow_normalization_parameters: FlowNormalizationParams,
):
    """Asset to normalize flow reference data for training."""
    references_normalized_train = ac_flow_normalization_parameters.apply(
        data=ac_references_aggregated_to_embeddings, logger=context.log
    )
    return references_normalized_train


@multi_asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
    outs={
        "ac_preprocessing_config": AssetOut(),
        "ac_preprocessing_parameters": AssetOut(),
    },
)
@with_mlflow_parameter_saving
@with_mlflow_config_saving
def ac_preprocessing(
    context: AssetExecutionContext,
    ac_embeddings_aggregated_with_reference: dict[str, list[Embedding]],
    ac_references_aggregated_to_embeddings: dict[str, list[FlowData]],
    ac_aggregation_parameters: AggregationParams,
    ac_embedding_model_dict: dict,
    config: AcPreprocessingConfig,
):
    """Asset to fit the preprocessing parameters."""

    if not config.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning default EmbeddingPreprocessing.")
        preprocessing_parameters = None
        example_phase = next(iter(ac_embeddings_aggregated_with_reference.keys()))
        n_dims = len(
            ac_embeddings_aggregated_with_reference[example_phase][0].embedding_data.reshape(-1)
        )
        if n_dims > MAX_EMBEDDING_DIMENSION:
            err_msg = (
                f"Number of embedding dimensions without feature selection is {n_dims}, which "
                f"exceeds the maximum allowed number of dimensions ({MAX_EMBEDDING_DIMENSION}). "
                f"A larger number of dimensions will result in errors during model training."
            )
            raise ValueError(err_msg)
    else:
        if config.add_gramschmidt_orthogonalization:
            context.log.info("Using Gram-Schmidt orthogonalization for preprocessing.")
            preprocessing_parameters = GramSchmidtPreprocessing()
        else:
            context.log.info("Using standard CrossCorrPreprocessing for preprocessing.")
            preprocessing_parameters = CrossCorrPreprocessing()
        context.log.info("Applying preprocessing to embeddings.")
        preprocessing_parameters.fit(
            data=ac_embeddings_aggregated_with_reference,
            flow_references=ac_references_aggregated_to_embeddings,
            number_of_selected_features=config.number_of_selected_features,
            logger=context.log,
        )
        measurement_names = get_measurement_names_from_embedding_model_run_id(
            embedding_model_run_id=ac_embedding_model_dict["run_id"]
        )
        example_phase = next(iter(ac_embeddings_aggregated_with_reference.keys()))
        log_feature_indices(
            embedding=ac_embeddings_aggregated_with_reference[example_phase][0],
            aggregation_parameters=ac_aggregation_parameters,
            measurement_names=measurement_names,
            feature_indices=preprocessing_parameters.feature_indices,
            correlation_factors=preprocessing_parameters.correlation_factors,
        )

    used_config = AcPreprocessingConfig(
        apply_preprocessing=config.apply_preprocessing,
        number_of_selected_features=config.number_of_selected_features,
        add_gramschmidt_orthogonalization=config.add_gramschmidt_orthogonalization,
    )
    yield Output(used_config, "ac_preprocessing_config")
    yield Output(preprocessing_parameters, "ac_preprocessing_parameters")


@asset(
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
)
def ac_embeddings_preprocessed_train(
    context: AssetExecutionContext,
    ac_embeddings_aggregated_with_reference: dict[str, list[Embedding]],
    ac_preprocessing_parameters,  #: CrossCorrPreprocessing | GramSchmidtPreprocessing | None,
):
    """Asset to apply preprocessing to train embeddings."""
    preprocessed_embeddings = {}
    if ac_preprocessing_parameters is None:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        preprocessed_embeddings = ac_embeddings_aggregated_with_reference

    else:
        context.log.info("Applying preprocessing to embeddings.")
        preprocessed_embeddings = ac_preprocessing_parameters.apply(
            data=ac_embeddings_aggregated_with_reference, logger=context.log
        )
    return preprocessed_embeddings


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_temperature_correction_model(
    context: AssetExecutionContext,
    ac_embeddings_preprocessed_train: dict[str, list[Embedding]],
    config: AcTemperatureCorrectionConfig,
):  # -> TemperatureCorrectionModel | None (commented out because of dagster Output typing)
    """Asset to fit the temperature correction model."""

    if not config.apply_temperature_correction:
        context.log.info("Temperature correction is disabled. Returning None.")
        ac_temperature_correction_model = None
    else:
        if next(iter(ac_embeddings_preprocessed_train.values()))[0].temperature is None:
            log_msg = "Embeddings do not contain temperature data. Skipping temperature correction."
            context.log.warning(log_msg)
            return None
        ac_temperature_correction_model = TemperatureCorrectionModel(
            polynom_degree=config.polynom_degree
        )
        ac_temperature_correction_model.fit(
            data=ac_embeddings_preprocessed_train, logger=context.log
        )

    return Output(ac_temperature_correction_model)


@asset(
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
)
def ac_embeddings_temperature_corrected_train(
    context: AssetExecutionContext,
    ac_embeddings_preprocessed_train: dict[str, list[Embedding]],
    ac_temperature_correction_model: TemperatureCorrectionModel | None,
):
    """Asset to apply temperature correction to training embeddings."""
    temperature_corrected_embeddings = {}
    if ac_temperature_correction_model is None:
        context.log.info("Temperature correction is disabled. Returning original embeddings.")
        temperature_corrected_embeddings = ac_embeddings_preprocessed_train
    else:
        context.log.info("Applying temperature correction to embeddings.")
        temperature_corrected_embeddings = ac_temperature_correction_model.apply(
            data=ac_embeddings_preprocessed_train, logger=context.log
        )

    return temperature_corrected_embeddings


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="autocalibration_model",
)
def ac_model(
    context: AssetExecutionContext,
    ac_embeddings_temperature_corrected_train: dict[str, list[Embedding]],
    ac_references_normalized_train: dict[str, list[FlowData]],
    ac_embedding_model_dict: dict,
    ac_flow_normalization_parameters: FlowNormalizationParams,
    config: AcModelConfig,
) -> AbstractAutoCalibrationModel:
    """Asset to train the autocalibration model."""

    flow_phases = list(ac_embeddings_temperature_corrected_train.keys())

    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        model_name=config.model_name,
        flow_phases=flow_phases,
        embedding_model_config=ac_embedding_model_dict,
        **config.model_params,
    )

    autocalibration_model.fit(
        embeddings=ac_embeddings_temperature_corrected_train,
        flowdata_reference=ac_references_normalized_train,
        logger=context.log,
    )

    run_config = get_run_config(context)

    set_model_name_tag(
        job_name=context.job_name,
        model=autocalibration_model,
        job_config=run_config,
        logger=context.log,
    )

    estimations = autocalibration_model.predict_flowrates(
        embeddings=ac_embeddings_temperature_corrected_train,
    )
    estimations = ac_flow_normalization_parameters.apply_denormalization(
        flowdata=estimations,
    )
    references = ac_flow_normalization_parameters.apply_denormalization(
        flowdata=ac_references_normalized_train,
    )
    log_evaluation_figures(
        flowdata_estimations=estimations,
        flowdata_references=references,
    )
    log_abstract_model(
        model=autocalibration_model,
        run_id=context.resources.mlflow_resource.mlflow_run_id,
        tags=get_tags(context, run_config=run_config),
    )

    add_description_to_run(
        jobname=context.job_name,
        dagster_run_id=context.dagster_run.run_id,
        mlflow_run_id=context.resources.mlflow_resource.mlflow_run_id,
        model=autocalibration_model,
        run_config=run_config,
    )
    log_dagster_run_config(config=run_config)
    return autocalibration_model
