"""Module for AutoCalibration training assets (used in train pipeline)."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import (
    AcModelConfig,
    AcPreprocessingConfig,
    AggregationConfig,
    NormalizationConfig,
    OutlierDetectionConfig,
    ReferencePreprocessingConfig,
)
from flowanalyzer.autocalibration.ops.aggregation import aggregate_embeddings_to_reference
from flowanalyzer.autocalibration.ops.normalization import (
    NormalizationParameters,
    normalize_embeddings,
    normalize_flows,
)
from flowanalyzer.autocalibration.ops.outlier_detection import OutlierDetection
from flowanalyzer.autocalibration.ops.preprocessing import (
    PreprocessingParameters,
    preprocess_embeddings,
)
from flowanalyzer.autocalibration.ops.reference_filtering import filter_reference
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


@asset(required_resource_keys={"output_storage"}, group_name="autocalibration_train")
def ac_embedding_references_filtered(
    context: AssetExecutionContext,
    ac_embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Asset to prefilter reference data."""

    prefiltered_references = {}
    if not config.apply_preprocessing:
        context.log.info("Reference Prefiltering is disabled. Returning original reference data.")
        prefiltered_references = ac_embedding_references

    else:
        context.log.info("Applying prefiltering to reference data.")
        for phase, flowdata_list in ac_embedding_references.items():
            prefiltered_references[phase] = filter_reference(
                flowdata_list=flowdata_list,
                max_time_diff=config.max_time_diff,
                window_size=config.median_filter_window_size,
            )

    return prefiltered_references


@multi_asset(
    required_resource_keys={"output_storage"},
    outs={
        "ac_embeddings_normalized_train": AssetOut(),
        "ac_references_normalized_train": AssetOut(),
        "ac_normalization_parameters": AssetOut(),
    },
    group_name="autocalibration_train",
)
def ac_train_normalization(
    ac_embeddings_loaded: list[Embedding],
    ac_embedding_references_filtered: dict[str, list[FlowData]],
    config: NormalizationConfig,
):
    """Asset to fit normalization parameters for reference data and embeddings."""

    normalization_parameters = NormalizationParameters(
        use_robust_scaler=config.use_robust_scaler,
        noise_clip_factor=config.noise_clip_factor,
    )

    normalization_parameters.update(
        embeddings=ac_embeddings_loaded,
        flowdata_for_phases=ac_embedding_references_filtered,
    )

    embeddings_normalized_train = normalize_embeddings(
        embeddings=ac_embeddings_loaded,
        normalization_parameters=normalization_parameters,
    )
    references_normalized_train = normalize_flows(
        flowdata_for_phases=ac_embedding_references_filtered,
        normalization_parameters=normalization_parameters,
    )

    yield Output(embeddings_normalized_train, output_name="ac_embeddings_normalized_train")
    yield Output(references_normalized_train, output_name="ac_references_normalized_train")
    yield Output(normalization_parameters, output_name="ac_normalization_parameters")


@asset(
    required_resource_keys={"output_storage"},
    group_name="autocalibration_train",
)
def ac_outlier_detection_model(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    config: OutlierDetectionConfig,
):
    """Asset to fit the outlier detection model."""
    outlier_detection_model = OutlierDetection(n_neighbors=config.n_neighbors)
    outlier_detection_model.fit(embeddings=ac_embeddings_normalized_train, logger=context.log)

    return outlier_detection_model


@multi_asset(
    outs={
        "ac_embeddings_aggregated_with_reference": AssetOut(),
        "ac_references_aggregated_to_embeddings": AssetOut(),
        "ac_aggregation_dict": AssetOut(),
    },
    group_name="autocalibration_train",
)
def ac_aggregate_embeddings_with_reference(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    ac_references_normalized_train: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(ac_embeddings_normalized_train)} embeddings and "
        f" {len(ac_references_normalized_train)} reference data items.",
    )

    if config.combine_to_liquid:
        aligned_timestamps = True
        context.log.info(" For combining to liquid phase, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    embeddings_aggregated_with_reference, references_aggregated_to_embeddings = (
        aggregate_embeddings_to_reference(
            embeddings=ac_embeddings_normalized_train,
            reference_flowdata=ac_references_normalized_train,
            separator_sampling_time=config.separator_sampling_time,
            aligned_timestamps_between_phases=aligned_timestamps,
            combine_to_liquid=config.combine_to_liquid,
        )
    )

    config_dict = config.model_dump()
    config_dict["aligned_timestamps_between_phases"] = aligned_timestamps

    yield Output(
        embeddings_aggregated_with_reference,
        output_name="ac_embeddings_aggregated_with_reference",
    )
    yield Output(
        references_aggregated_to_embeddings,
        output_name="ac_references_aggregated_to_embeddings",
    )
    yield Output(config_dict, output_name="ac_aggregation_dict")


@multi_asset(
    required_resource_keys={"output_storage"},
    outs={
        "ac_embeddings_preprocessed_train": AssetOut(),
        "ac_preprocessing_parameters": AssetOut(),
    },
    group_name="autocalibration_train",
)
def ac_preprocess_embeddings_train(
    context: AssetExecutionContext,
    ac_embeddings_aggregated_with_reference: dict[str, list[Embedding]],
    ac_references_aggregated_to_embeddings: dict[str, list[FlowData]],
    config: AcPreprocessingConfig,
):
    """Asset to fit the preprocessing parameters."""
    preprocessing_parameters = PreprocessingParameters(
        apply_preprocessing=config.apply_preprocessing,
    )

    preprocessed_embeddings = {}
    if not preprocessing_parameters.apply_preprocessing:
        context.log.info("Preprocessing is disabled. Returning original embeddings.")
        preprocessed_embeddings = ac_embeddings_aggregated_with_reference

    else:
        context.log.info("Applying preprocessing to embeddings.")
        for phase, embeddings in ac_embeddings_aggregated_with_reference.items():
            # Fit preprocessing parameters
            preprocessing_parameters.update(
                phase=phase,
                embeddings=embeddings,
                flow_data_list=ac_references_aggregated_to_embeddings[phase],
                number_of_selected_features=config.number_of_selected_features,
                logger=context.log,
            )

        for phase, embeddings in ac_embeddings_aggregated_with_reference.items():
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
    yield Output(preprocessed_embeddings, output_name="ac_embeddings_preprocessed_train")
    yield Output(preprocessing_parameters, output_name="ac_preprocessing_parameters")


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_model")
def ac_model(
    context: AssetExecutionContext,
    ac_embeddings_preprocessed_train: dict[str, list[Embedding]],
    ac_references_aggregated_to_embeddings: dict[str, list[FlowData]],
    ac_aggregation_dict: dict,
    config: AcModelConfig,
) -> AbstractAutoCalibrationModel:
    """Asset to train the autocalibration model."""

    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        model_name=config.model_name,
        aggregation=ac_aggregation_dict,
        **config.model_params,
    )

    autocalibration_model.fit(
        embeddings=ac_embeddings_preprocessed_train,
        flowdata_reference=ac_references_aggregated_to_embeddings,
    )

    return autocalibration_model


@asset(required_resource_keys={"mlflow_resource"}, group_name="autocalibration_model")
def ac_logged_model(  # noqa PLR0913
    context: AssetExecutionContext,
    ac_preprocessing_parameters: PreprocessingParameters,
    ac_normalization_parameters: NormalizationParameters,
    ac_outlier_detection_model: OutlierDetection,
    ac_model: AbstractAutoCalibrationModel,
    ac_embeddings_config_dict: dict,
    ac_embeddings_model_dict: dict,
):
    """Asset to log the autocalibration model to mlflow."""

    ac_model.normalization_parameters = ac_normalization_parameters
    ac_model.preprocessing_parameters = ac_preprocessing_parameters
    ac_model.outlier_detection_model = ac_outlier_detection_model
    ac_model.embeddings_config = ac_embeddings_config_dict
    ac_model.embeddings_model = ac_embeddings_model_dict

    job_name = context.job_name
    dagster_run_id = context.dagster_run.run_id
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id
    run_config = get_run_config(context)

    set_model_name_tag(
        job_name=job_name,
        model=ac_model,
        job_config=run_config,
        logger=context.log,
    )

    log_abstract_model(
        model=ac_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    add_description_to_run(
        jobname=job_name,
        dagster_run_id=dagster_run_id,
        mlflow_run_id=mlflow_run_id,
        model=ac_model,
        run_config=run_config,
    )
    log_dagster_run_config(config=run_config)
