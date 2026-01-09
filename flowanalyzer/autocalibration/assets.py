"""Module for general Autocalibration assets (used in at least two autocalibration pipelines)"""

from pathlib import Path

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import LoadEmbeddingsConfig
from flowanalyzer.autocalibration.ops.loading import load_embeddings_from_files
from flowanalyzer.automation.decorators import with_mlflow_config_saving
from flowanalyzer.data.configs import EmatSensorFilesConfig, LoadReferencesConfig
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@asset(
    required_resource_keys={"output_storage", "set_configuration", "mlflow_resource"},
    group_name="fingerprints",
)
def ac_embedding_files(
    context: AssetExecutionContext,
    config: EmatSensorFilesConfig,
):
    """Asset to collect embedding files."""
    if context.resources.set_configuration:
        collected_embedding_files = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        data_storage = context.resources.output_storage
        sub_directory = Path(
            *[Jobnames.fingerprint_inference, Dirnames.embedding],
        )
        context.log.info(
            f"Collecting embedding files from {Path(*[data_storage.base_path, sub_directory])!s}",
        )

        collected_embedding_files = collect_sensor_files(
            data_storage=data_storage,
            sub_directory=sub_directory,
            start_time=config.start_time,
            stop_time=config.stop_time,
            filter_str=config.filter_string,
            file_extension=config.file_extension,
            logger=context.log,
        )

    return Output(collected_embedding_files, metadata=metadata)


@multi_asset(
    required_resource_keys={
        "output_storage",
        "set_configuration",
        "mlflow_resource",
        "datahandler_input_storage",
    },
    group_name="fingerprints",
    outs={
        "ac_embeddings_loaded_train": AssetOut(),
        "ac_embedding_model_dict": AssetOut(),
        "ac_embedding_loading_config": AssetOut(),
    },
)
@with_mlflow_config_saving
def ac_load_embeddings_train(
    context,
    ac_embedding_files: list[EmatSensorDataFile],
    config: LoadEmbeddingsConfig,
):
    """Asset to load embeddings for autocalibration."""

    if context.resources.set_configuration:
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        data_storage = context.resources.output_storage
        embeddings, embedding_model_dict = load_embeddings_from_files(
            embedding_files=ac_embedding_files,
            loading_config=config,
            data_storage=data_storage,
            logger=context.log,
        )

        context.log.info(f"Loaded {len(embeddings)} embeddings for autocalibration.")
    yield Output(embeddings, output_name="ac_embeddings_loaded_train", metadata=metadata)
    yield Output(embedding_model_dict, output_name="ac_embedding_model_dict", metadata=metadata)
    yield Output(config, output_name="ac_embedding_loading_config", metadata=metadata)


@asset(
    required_resource_keys={
        "output_storage",
        "set_configuration",
        "mlflow_resource",
        "datahandler_input_storage",
    },
    group_name="fingerprints",
)
def ac_embeddings_loaded(
    context,
    ac_embedding_files: list[EmatSensorDataFile],
    ac_embedding_loading_config_loaded: LoadEmbeddingsConfig,
    ac_loaded_model,
):
    """Asset to load embeddings for autocalibration."""

    if context.resources.set_configuration:
        embeddings = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        data_storage = context.resources.output_storage
        embeddings, embedding_model_dict = load_embeddings_from_files(
            embedding_files=ac_embedding_files,
            loading_config=ac_embedding_loading_config_loaded,
            data_storage=data_storage,
            logger=context.log,
        )

        if (
            embedding_model_dict["run_id"]
            != ac_loaded_model.embedding_model_config["embedding_model_run_id"]
        ):
            error_msg = (
                "The embedding model used to generate the embeddings does not match the "
                "embedding model stored in the autocalibration model."
            )
            context.log.error(error_msg)
            raise AttributeError(error_msg)

        context.log.info(f"Loaded {len(embeddings)} embeddings for autocalibration.")
    return Output(embeddings, metadata=metadata)


@asset(
    required_resource_keys={"reference_output_storage"},
    group_name="references",
)
def ac_embedding_references(
    context: AssetExecutionContext,
    ac_embedding_files: list[EmatSensorDataFile],
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """Asset to load preprocessed reference data in embedding time range for autocalibration."""

    timestamps = [file.unix_timestamp for file in ac_embedding_files]
    start_time = min(timestamps) - 10 * 60  # 10 min buffer
    stop_time = max(timestamps) + 10 * 60  # 10 min buffer

    sub_directory = Path(*[Jobnames.preprocess_reference, Dirnames.cleaned_reference])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=context.resources.reference_output_storage,
        sub_directory=sub_directory,
        file_pattern=config.filter_str,
        file_extension=config.file_extension,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[context.resources.reference_output_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.filter_str}.",
    )
    return phase_reference
