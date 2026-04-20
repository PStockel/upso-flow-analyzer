"""Ops for autocalibration training pipeline.

This module contains all ops required for training the autocalibration model,
organized into logical stages: data loading, filtering/normalization, preprocessing,
correction models, and final model training.
"""

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.autocalibration.configs import (
    AcModelConfig,
    AcPreprocessingConfig,
    AcTemperatureCorrectionConfig,
    AggregationConfig,
    EmbeddingNormalizationConfig,
    FlowNormalizationConfig,
    LoadEmbeddingsConfig,
    OutlierDetectionConfig,
    ReferencePreprocessingConfig,
)
from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.autocalibration.core.evaluation import (
    evaluate_estimations_train,
    save_evaluation_results,
)
from flowanalyzer.autocalibration.core.loading import (
    filter_embedding_files_with_references,
    load_embeddings_from_files,
)
from flowanalyzer.autocalibration.core.logging import log_feature_indices
from flowanalyzer.autocalibration.core.normalization_embedding import (
    EmbeddingNormalizationParams,
)
from flowanalyzer.autocalibration.core.normalization_flow import FlowNormalizationParams
from flowanalyzer.autocalibration.core.outlier_detection import OutlierDetectionModel
from flowanalyzer.autocalibration.core.preprocessing.crosscorr import CrossCorrPreprocessing
from flowanalyzer.autocalibration.core.preprocessing.gramschmidt import (
    GramSchmidtPreprocessing,
)
from flowanalyzer.autocalibration.core.reference_filtering import filter_reference
from flowanalyzer.autocalibration.core.temperature_correction import (
    TemperatureCorrectionModel,
)
from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.data.configs import LoadReferencesConfig
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_dataframe_from_file,
)
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.registry import add_description_to_run
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
)
from flowanalyzer.reference.core.constants import STANDARD_FLOWRATE_UNIT
from flowanalyzer.reference.core.schema import (
    FLOWRATE_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.mlflowutils import get_measurement_names_from_embedding_model_run_id


@op(
    required_resource_keys={
        "output_storage",
        "datahandler_input_storage",
        "mlflow_resource",
    },
    out={
        "embeddings": Out(),
        "embedding_model_dict": Out(),
        "embedding_loading_config": Out(),
    },
)
@with_mlflow_config_saving
def load_embeddings_train_op(
    context: OpExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    config: LoadEmbeddingsConfig,
) -> tuple[Output[list[Embedding]], Output[dict[str, object]], Output[LoadEmbeddingsConfig]]:
    """Load embeddings from collected files.

    This op loads embedding data from files, optionally adding temperature data
    and features based on the configuration.

    The LoadEmbeddingsConfig is saved to MLflow artifacts via the
    @with_mlflow_config_saving decorator during training jobs, so it can be
    loaded during inference to ensure consistent embedding loading settings.

    Args:
        context: Dagster op execution context providing resources and logging.
        embedding_files: List of embedding files to load.
        config: Configuration for embedding loading options.

    Returns:
        Tuple of Output objects (embeddings, embedding_model_dict, embedding_loading_config):
        - embeddings: List of loaded Embedding objects
        - embedding_model_dict: Dictionary with embedding model metadata
        - embedding_loading_config: The LoadEmbeddingsConfig used for loading
    """

    if not embedding_files:
        context.log.warning("No embedding files provided")
        return (
            Output([], output_name="embeddings"),
            Output({}, output_name="embedding_model_dict"),
            Output(config, output_name="embedding_loading_config"),
        )

    embeddings, embedding_model_dict = load_embeddings_from_files(
        embedding_files=embedding_files,
        loading_config=config,
        datahandler_storage=context.resources.datahandler_input_storage,
        logger=context.log,
    )

    context.log.info(f"Loaded {len(embeddings)} embeddings from {len(embedding_files)} files")

    return (
        Output(embeddings, output_name="embeddings"),
        Output(embedding_model_dict, output_name="embedding_model_dict"),
        Output(config, output_name="embedding_loading_config"),
    )


@op(
    required_resource_keys={"reference_output_storage"},
    out={
        "flow_data": Out(),
        "filtered_embedding_files": Out(),
    },
)
def load_references_with_embedding_files_op(
    context: OpExecutionContext,
    config: LoadReferencesConfig,
    embedding_files: list[EmatSensorDataFile],
) -> tuple[Output[dict[str, list[FlowData]]], Output[list[EmatSensorDataFile]]]:
    """Load reference data for embedding time range and filter embedding files.

    Args:
        context: Dagster op execution context.
        embedding_files: List of embedding files to determine time range.
        config: Configuration for loading references.

    Returns:
        Tuple of (flow_data, filtered_embedding_files):
            - flow_data: Dictionary of reference FlowData lists keyed by phase.
            - filtered_embedding_files: List of embedding files that have reference data
              within the time threshold.

    Raises:
        ValueError: If no embedding files provided or no reference data found.
    """
    if not embedding_files:
        raise ValueError("No embedding files provided to determine reference time range.")

    # Determine time range from embeddings with buffer
    timestamps = [file.unix_timestamp for file in embedding_files]
    start_time = min(timestamps) - 10 * 60  # 10 min buffer
    stop_time = max(timestamps) + 10 * 60  # 10 min buffer

    reference_dfs = load_cleaned_reference_dataframe_from_file(
        data_storage=context.resources.reference_output_storage,
        separator_id=config.separator_id,
        file_pattern=config.filter_str,
        file_extension=config.file_extension,
        well_id=config.well_id,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )

    # Convert to FlowData objects
    flow_data = {}
    for phase, filtered_reference_df in reference_dfs.items():
        for row in filtered_reference_df.iter_rows(named=True):
            flow_data.setdefault(phase, []).append(
                FlowData(
                    phase_name=phase,
                    timestamp=float(row[UNIX_TIME_COLUMN]),
                    flowrate=float(row[f"{FLOWRATE_COLUMN}_{STANDARD_FLOWRATE_UNIT}"]),
                    well_id=row[WELL_NAME_COLUMN],
                    unit=STANDARD_FLOWRATE_UNIT,
                )
            )

    context.log.info(
        f"Loaded {sum(len(v) for v in flow_data.values())} reference data points "
        f"for time range {start_time} to {stop_time}."
    )

    # Filter embedding files based on proximity to reference data
    filtered_embedding_files = filter_embedding_files_with_references(
        embedding_files=embedding_files,
        flow_data=flow_data,
        time_threshold_seconds=config.max_time_diff_to_reference,
        logger=context.log,
    )

    context.log.info(
        f"Filtered {len(embedding_files)} embedding files to {len(filtered_embedding_files)} "
        f"based on max time difference of {config.max_time_diff_to_reference}s to reference data."
    )

    if not filtered_embedding_files:
        context.log.warning(
            f"No embedding files within {config.max_time_diff_to_reference}s of reference data. "
            "Consider increasing max_time_diff_to_reference."
        )

    return Output(flow_data), Output(filtered_embedding_files)


@op(required_resource_keys={"output_storage"})
def filter_embedding_references_op(
    context: OpExecutionContext,
    embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Filter reference data by removing outliers.

    Args:
        context: Dagster op execution context.
        embedding_references: Dictionary of reference FlowData lists by phase.
        config: Configuration for reference preprocessing.

    Returns:
        Dictionary of filtered FlowData lists by phase.
    """
    context.log.info("Applying prefiltering to reference data.")
    filtered_references = {}
    for phase, flowdata_list in embedding_references.items():
        filtered_references[phase] = filter_reference(
            flowdata_list=flowdata_list,
            apply_outlier_removal=config.apply_outlier_removal,
            max_time_diff=config.max_time_diff,
            mad_outlier_threshold=config.mad_outlier_threshold,
            apply_moving_average=config.apply_moving_average,
            moving_average_duration=config.moving_average_duration,
            logger=context.log,
        )

    context.log.info(
        f"Filtered reference data: "
        f"{sum(len(v) for v in filtered_references.values())} points remaining."
    )
    return filtered_references


@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_embedding_normalization_op(
    context: OpExecutionContext,
    embeddings_loaded: list[Embedding],
    config: EmbeddingNormalizationConfig,
) -> EmbeddingNormalizationParams:
    """Fit normalization parameters for embeddings.

    Args:
        context: Dagster op execution context.
        embeddings_loaded: List of loaded embeddings.
        config: Configuration for embedding normalization.

    Returns:
        EmbeddingNormalizationParams fitted on the data.

    Raises:
        ValueError: If no embeddings provided.
    """
    if not embeddings_loaded:
        raise ValueError("No embeddings provided to fit normalization parameters.")

    embedding_normalization_parameters = EmbeddingNormalizationParams(
        scale_metric=config.scale_metric,
        relative_noise_floor=config.relative_noise_floor,
    )
    embedding_normalization_parameters.update(
        data=embeddings_loaded,
        logger=context.log,
    )

    context.log.info(
        f"Fitted embedding normalization parameters on {len(embeddings_loaded)} embeddings."
    )
    return embedding_normalization_parameters


@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_flow_normalization_op(
    context: OpExecutionContext,
    flow_references: dict[str, list[FlowData]],
    config: FlowNormalizationConfig,
) -> FlowNormalizationParams:
    """Fit normalization parameters for flow reference data.

    Args:
        context: Dagster op execution context.
        flow_references: Dictionary of FlowData lists by phase.
        config: Configuration for flow normalization.

    Returns:
        FlowNormalizationParams fitted on the data.

    Raises:
        ValueError: If no references provided.
    """
    if not flow_references:
        raise ValueError("No reference data provided to fit normalization parameters.")

    flow_normalization_parameters = FlowNormalizationParams(
        scale_metric=config.scale_metric,
    )
    flow_normalization_parameters.update(
        data=flow_references,
        logger=context.log,
    )

    context.log.info(
        f"Fitted flow normalization parameters on {sum(len(v) for v in flow_references.values())} "
        f"reference data points."
    )
    return flow_normalization_parameters


@op
def normalize_references_op(
    context: OpExecutionContext,
    flow_references: dict[str, list[FlowData]],
    flow_normalization_parameters: FlowNormalizationParams,
) -> dict[str, list[FlowData]]:
    """Apply flow normalization to reference data.

    Args:
        context: Dagster op execution context.
        flow_references: Dictionary of FlowData lists by phase.
        flow_normalization_parameters: Parameters for normalization.

    Returns:
        Dictionary of normalized FlowData lists by phase.
    """
    normalized_references = flow_normalization_parameters.apply(
        data=flow_references,
        logger=context.log,
    )
    context.log.info("Applied flow normalization to reference data.")
    return normalized_references


@op(required_resource_keys={"set_configuration"})
def normalize_embeddings_op(
    context: OpExecutionContext,
    embeddings: list[Embedding],
    embedding_normalization_params: EmbeddingNormalizationParams | None,
) -> list:
    """Apply embedding normalization.

    Args:
        context: Dagster op execution context.
        embeddings: List of embeddings.
        embedding_normalization_params: Parameters for normalization.

    Returns:
        List of normalized embeddings.
    """

    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty normalized embeddings")
        return []

    if not embeddings:
        context.log.warning("No embeddings to normalize")
        return []

    if embedding_normalization_params is None:
        context.log.warning("No normalization parameters found: returning original embeddings")
        return embeddings

    normalized_embeddings = embedding_normalization_params.apply(
        data=embeddings,
        logger=context.log,
    )
    context.log.info(f"Applied embedding normalization to {len(normalized_embeddings)} embeddings.")
    return normalized_embeddings


@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_aggregation_parameters_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    config: AggregationConfig,
) -> AggregationParams:
    """Fit aggregation parameters from normalized embeddings.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: List of normalized embeddings to fit parameters on.
        config: Aggregation configuration settings.

    Returns:
        Fitted AggregationParams instance with histogram bins and ranges.

    Raises:
        ValueError: If no embeddings provided.
    """
    if not normalized_embeddings:
        raise ValueError("No normalized embeddings provided for aggregation parameter fitting.")

    run_config = get_run_config(context)
    combined_model = run_config["ops"]["train_autocalibration_model_op"]["config"][
        "model_params"
    ].get("combined_model", True)

    if combined_model:
        aligned_timestamps = True
        context.log.info("For using only one model for all phases, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    aggregation_parameters = AggregationParams(
        hist_minmax_metric=config.hist_minmax_metric,
        add_histogram_features=config.add_histogram_features,
        n_hist_bins=config.n_hist_bins,
        aligned_timestamps_between_phases=aligned_timestamps,
        separator_sampling_time=config.separator_sampling_time,
    )
    aggregation_parameters.update(
        data=normalized_embeddings,
        logger=context.log,
    )

    context.log.info(
        f"Fitted aggregation parameters on {len(normalized_embeddings)} embeddings. "
        f"Aligned timestamps: {aligned_timestamps}"
    )
    return aggregation_parameters


@op(
    required_resource_keys={"mlflow_resource"},
    out={
        "aggregated_embeddings": Out(),
        "aggregated_references": Out(),
    },
)
def aggregate_embeddings_with_references_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    filtered_references: dict[str, list[FlowData]],
    aggregation_parameters: AggregationParams,
) -> tuple[dict[str, list[Embedding]], dict[str, list[FlowData]]]:
    """Aggregate embeddings with references using pre-fitted parameters.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: List of normalized embeddings.
        filtered_references: Dictionary of filtered references by phase.
        aggregation_parameters: Pre-fitted aggregation parameters.

    Returns:
        Tuple of (aggregated embeddings dict, aggregated references dict).

    Raises:
        ValueError: If inputs are empty.
    """
    if not normalized_embeddings:
        raise ValueError("No embeddings provided for aggregation.")
    if not filtered_references:
        raise ValueError("No reference data provided for aggregation.")

    context.log.info(
        f"Aggregating {len(normalized_embeddings)} embeddings and "
        f"{sum(len(v) for v in filtered_references.values())} reference data items."
    )

    embeddings_aggregated, references_aggregated = aggregation_parameters.apply_to_embeddings(
        data=normalized_embeddings,
        reference_flowdata=filtered_references,
        logger=context.log,
    )

    context.log.info(
        f"Aggregated embeddings into {sum(len(v) for v in embeddings_aggregated.values())} items."
    )
    return embeddings_aggregated, references_aggregated


@op(
    required_resource_keys={"output_storage", "mlflow_resource"},
    out={
        "preprocessing_config": Out(),
        "preprocessing_parameters": Out(),
    },
)
@with_mlflow_parameter_saving
@with_mlflow_config_saving
def fit_preprocessing_op(
    context: OpExecutionContext,
    aggregated_embeddings: dict[str, list[Embedding]],
    aggregated_references: dict[str, list[FlowData]],
    embedding_model_dict: dict,
    config: AcPreprocessingConfig,
):
    """Fit preprocessing parameters for embeddings.

    Args:
        context: Dagster op execution context.
        aggregated_embeddings: Dictionary of aggregated embeddings by phase.
        aggregated_references: Dictionary of aggregated references by phase.
        embedding_model_dict: Embedding model configuration dictionary.
        config: Configuration for preprocessing.

    Returns:
        Tuple of Output objects (preprocessing_config, preprocessing_parameters).

    Raises:
        ValueError: If aggregated data is empty.
    """
    if not aggregated_embeddings:
        raise ValueError("No aggregated embeddings provided for preprocessing.")

    if not config.apply_preprocessing:
        context.log.info("Preprocessing disabled. Returning default configuration.")
        used_config = AcPreprocessingConfig(
            apply_preprocessing=False,
            number_of_selected_features=config.number_of_selected_features,
            add_gramschmidt_orthogonalization=config.add_gramschmidt_orthogonalization,
        )
        return (
            Output(used_config, output_name="preprocessing_config"),
            Output(None, output_name="preprocessing_parameters"),
        )

    context.log.info("Fitting preprocessing parameters.")
    if config.add_gramschmidt_orthogonalization:
        context.log.info("Using Gram-Schmidt orthogonalization for preprocessing.")
        preprocessing_parameters = GramSchmidtPreprocessing()
    else:
        context.log.info("Using CrossCorr preprocessing for preprocessing.")
        preprocessing_parameters = CrossCorrPreprocessing()

    preprocessing_parameters.fit(
        data=aggregated_embeddings,
        flow_references=aggregated_references,
        number_of_selected_features=config.number_of_selected_features,
        logger=context.log,
    )

    # Log feature indices to MLflow
    measurement_names = get_measurement_names_from_embedding_model_run_id(
        embedding_model_run_id=embedding_model_dict["run_id"]
    )
    example_phase = next(iter(aggregated_embeddings.keys()))
    log_feature_indices(
        embedding=aggregated_embeddings[example_phase][0],
        measurement_names=measurement_names,
        feature_indices=preprocessing_parameters.feature_indices,
        correlation_factors=preprocessing_parameters.correlation_factors,
    )

    used_config = AcPreprocessingConfig(
        apply_preprocessing=config.apply_preprocessing,
        number_of_selected_features=config.number_of_selected_features,
        add_gramschmidt_orthogonalization=config.add_gramschmidt_orthogonalization,
    )

    return (
        Output(used_config, output_name="preprocessing_config"),
        Output(preprocessing_parameters, output_name="preprocessing_parameters"),
    )


@op(required_resource_keys={"output_storage"})
def apply_preprocessing_op(
    context: OpExecutionContext,
    aggregated_embeddings: dict[str, list[Embedding]],
    preprocessing_parameters: object
    | None,  # CrossCorrPreprocessing | GramSchmidtPreprocessing | None
) -> dict[str, list[Embedding]]:
    """Apply preprocessing to embeddings.

    Args:
        context: Dagster op execution context.
        aggregated_embeddings: Dictionary of aggregated embeddings by phase.
        preprocessing_parameters: Preprocessing parameters or None.

    Returns:
        Dictionary of preprocessed embeddings by phase.

    Raises:
        ValueError: If aggregated embeddings is empty.
    """
    if not aggregated_embeddings:
        raise ValueError("No aggregated embeddings provided for preprocessing application.")

    if preprocessing_parameters is None:
        context.log.info("Preprocessing disabled. Returning original embeddings.")
        return aggregated_embeddings

    context.log.info("Applying preprocessing to embeddings.")
    preprocessed_embeddings = preprocessing_parameters.apply(
        data=aggregated_embeddings,
        logger=context.log,
    )

    total_embeddings = sum(len(v) for v in preprocessed_embeddings.values())
    context.log.info(f"Applied preprocessing to {total_embeddings} embeddings.")
    return preprocessed_embeddings


@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_temperature_correction_op(
    context: OpExecutionContext,
    preprocessed_embeddings: dict[str, list[Embedding]],
    config: AcTemperatureCorrectionConfig,
) -> TemperatureCorrectionModel | None:
    """Fit temperature correction model for embeddings.

    Args:
        context: Dagster op execution context.
        preprocessed_embeddings: Dictionary of preprocessed embeddings by phase.
        config: Configuration for temperature correction.

    Returns:
        TemperatureCorrectionModel or None if disabled.

    Raises:
        ValueError: If embeddings don't contain temperature data.
    """
    if not config.apply_temperature_correction:
        context.log.info("Temperature correction disabled. Returning None.")
        return None

    if not preprocessed_embeddings:
        raise ValueError("No preprocessed embeddings provided.")

    # Check if temperature data is present
    first_embeddings = next(iter(preprocessed_embeddings.values()))
    if first_embeddings[0].temperature is None:
        context.log.warning(
            "Embeddings do not contain temperature data. Skipping temperature correction."
        )
        return None

    context.log.info("Fitting temperature correction model.")
    temperature_correction_model = TemperatureCorrectionModel(polynom_degree=config.polynom_degree)
    temperature_correction_model.fit(
        data=preprocessed_embeddings,
        logger=context.log,
    )

    context.log.info("Temperature correction model fitted successfully.")
    return temperature_correction_model


@op(required_resource_keys={"set_configuration"})
def apply_temperature_correction_op(
    context: OpExecutionContext,
    preprocessed_embeddings: dict[str, list[Embedding]],
    temperature_correction_model: TemperatureCorrectionModel | None,
) -> dict[str, list[Embedding]]:
    """Apply temperature correction to preprocessed embeddings..

    Args:
        context: Dagster op execution context.
        preprocessed_embeddings: Dictionary of preprocessed embeddings by phase.
        temperature_correction_model: Temperature correction model or None.

    Returns:
        Dictionary of temperature-corrected embeddings by phase.

    Raises:
        ValueError: If preprocessed embeddings is empty.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty temperature-corrected embeddings")
        return {}

    if not preprocessed_embeddings:
        raise ValueError("No preprocessed embeddings provided for temperature correction.")

    if temperature_correction_model is None:
        context.log.info("Temperature correction disabled. Returning original embeddings.")
        return preprocessed_embeddings

    context.log.info("Applying temperature correction to embeddings.")
    corrected_embeddings = temperature_correction_model.apply(
        data=preprocessed_embeddings,
        logger=context.log,
    )

    total_corrected = sum(len(v) for v in corrected_embeddings.values())
    context.log.info(f"Applied temperature correction to {total_corrected} embeddings.")
    return corrected_embeddings


@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_outlier_detection_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    config: OutlierDetectionConfig,
) -> OutlierDetectionModel | None:
    """Fit outlier detection model.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: List of normalized embeddings.
        config: Configuration for outlier detection.

    Returns:
        OutlierDetectionModel or None if disabled.

    Raises:
        ValueError: If no embeddings provided.
    """
    if not config.apply_outlier_detection:
        context.log.info("Outlier detection disabled. Returning None.")
        return None

    if not normalized_embeddings:
        raise ValueError("No normalized embeddings provided for outlier detection.")

    context.log.info("Fitting outlier detection model.")
    outlier_detection_model = OutlierDetectionModel(n_neighbors=config.n_neighbors)
    outlier_detection_model.fit(
        data=normalized_embeddings,
        logger=context.log,
    )

    context.log.info("Outlier detection model fitted successfully.")
    return outlier_detection_model


@op(required_resource_keys={"mlflow_resource"})
def train_autocalibration_model_op(
    context: OpExecutionContext,
    embeddings: dict[str, list[Embedding]],
    normalized_references: dict[str, list[FlowData]],
    embedding_model_dict: dict,
    config: AcModelConfig,
) -> AbstractAutoCalibrationModel:
    """Train the autocalibration model.

    Args:
        context: Dagster op execution context.
        temperature_corrected_embeddings: Dictionary of embeddings by phase after all corrections.
        normalized_references: Dictionary of normalized reference data by phase.
        embedding_model_dict: Dictionary containing embedding model information.
        config: Configuration for autocalibration model training.

    Returns:
        Trained AbstractAutoCalibrationModel.

    Raises:
        ValueError: If inputs are empty or incompatible.
    """
    if not embeddings:
        raise ValueError("No temperature corrected embeddings provided for model training.")
    if not normalized_references:
        raise ValueError("No normalized references provided for model training.")

    flow_phases = list(embeddings.keys())
    context.log.info(f"Training autocalibration model for phases: {flow_phases}")

    # Create and train model
    autocalibration_model: AbstractAutoCalibrationModel = get_model_from_class(
        model_name=config.model_name,
        flow_phases=flow_phases,
        embedding_model_config=embedding_model_dict,
        **config.model_params,
    )

    autocalibration_model.fit(
        embeddings=embeddings,
        flowdata_reference=normalized_references,
        logger=context.log,
    )

    context.log.info(f"Autocalibration model trained successfully on {len(flow_phases)} phases.")

    # Set model name tag and log to MLflow
    run_config = get_run_config(context)
    set_model_name_tag(
        job_name=context.job_name,
        model=autocalibration_model,
        job_config=run_config,
        logger=context.log,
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


@op(required_resource_keys={"mlflow_resource"})
def evaluate_trained_model_op(
    context: OpExecutionContext,
    autocalibration_model: AbstractAutoCalibrationModel,
    embeddings: dict[str, list[Embedding]],
    normalized_references: dict[str, list[FlowData]],
    flow_normalization_params: FlowNormalizationParams,
):
    """Evaluate the trained autocalibration model.

    Args:
        context: Dagster op execution context.
        autocalibration_model: The trained autocalibration model to evaluate.
        embeddings: Dictionary of embeddings by phase after all corrections.
        normalized_references: Dictionary of normalized reference data by phase.
        flow_normalization_params: Parameters for denormalizing flow data.
    Raises:
        ValueError: If inputs are empty or mismatched.
    """
    if not embeddings:
        raise ValueError("No embeddings provided for evaluation.")
    if not normalized_references:
        raise ValueError("No normalized reference data provided for evaluation.")

    # Predict flows using the model
    estimations = autocalibration_model.predict_flowrates(
        embeddings=embeddings,
    )

    # Denormalize the estimated flows
    estimations = flow_normalization_params.apply_denormalization(
        flowdata=estimations,
        logger=context.log,
    )

    # Denormalize the reference flows
    references = flow_normalization_params.apply_denormalization(
        flowdata=normalized_references,
        logger=context.log,
    )

    evaluate_estimations_train(
        flowdata_estimations=estimations,
        flowdata_references=references,
        logger=context.log,
    )

    save_evaluation_results(
        flowdata_estimations=estimations,
        flowdata_references=references,
        dataset_name="train",
        logger=context.log,
    )

    context.log.info("Logged evaluation results for trained autocalibration model. ")
