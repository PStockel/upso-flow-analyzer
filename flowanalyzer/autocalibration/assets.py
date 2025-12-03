"""Module for general Autocalibration assets (used in at least two autocalibration pipelines)"""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.automation.decorators import with_mlflow_config_saving
from flowanalyzer.data.configs import LoadEmbeddingsConfig, LoadReferencesConfig
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.embedding import (
    Embedding,
    load_embeddings_from_file,
    load_embeddings_from_file_with_model_info,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.features.ops.feature import add_features_to_embeddings
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@multi_asset(
    required_resource_keys={"output_storage", "set_configuration", "mlflow_resource"},
    group_name="fingerprints",
    outs={
        "ac_embedding_files": AssetOut(),
        "ac_embedding_loading_config": AssetOut(),
    },
)
@with_mlflow_config_saving
def ac_get_embedding_files(
    context: AssetExecutionContext,
    config: LoadEmbeddingsConfig,
):
    """Asset to collect embedding files."""
    if context.resources.set_configuration:
        collected_embedding_files = []
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        data_storage = context.resources.output_storage
        sub_directory = Path(
            *[
                Jobnames.fingerprint_inference,
                Dirnames.embedding
                if config.use_full_embeddings
                else Dirnames.embedding_postprocessed,
            ],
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

    yield Output(collected_embedding_files, output_name="ac_embedding_files", metadata=metadata)
    yield Output(config, output_name="ac_embedding_loading_config", metadata=metadata)


@multi_asset(
    required_resource_keys={"output_storage", "set_configuration", "mlflow_resource"},
    group_name="fingerprints",
    outs={
        "ac_embeddings_loaded": AssetOut(),
        "ac_embedding_model_dict": AssetOut(),
    },
)
def ac_load_embeddings(
    context,
    ac_embedding_files: list[EmatSensorDataFile],
    ac_embedding_loading_config: LoadEmbeddingsConfig,
):
    """Asset to load embeddings for autocalibration."""
    embeddings = []
    embedding_model_dict = {"model_name": "unknown", "run_id": "unknown"}
    if context.resources.set_configuration:
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        data_storage = context.resources.output_storage
        for embedding_file in ac_embedding_files:
            if embedding_model_dict == {"model_name": "unknown", "run_id": "unknown"}:
                embeddings_in_file, embedding_model_dict = (
                    load_embeddings_from_file_with_model_info(
                        data_storage=data_storage,
                        embedding_file=embedding_file,
                        logger=context.log,
                    )
                )
            else:
                embeddings_in_file = load_embeddings_from_file(
                    embedding_file=embedding_file,
                )

            if ac_embedding_loading_config.use_features:
                try:
                    embeddings_extended = add_features_to_embeddings(
                        embeddings_in_file=embeddings_in_file,
                        embedding_file=embedding_file,
                        data_storage=data_storage,
                        feature_selection=ac_embedding_loading_config.feature_selection,
                    )
                    embeddings.extend(embeddings_extended)
                except Exception as e:
                    context.log.info(f"No features found for file {embedding_file.filename}: {e}")
                    continue
            else:
                for embedding in embeddings_in_file:
                    embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)
                    embeddings.append(embedding)

        context.log.info(f"Loaded {len(embeddings)} embeddings for autocalibration.")
    yield Output(embeddings, output_name="ac_embeddings_loaded", metadata=metadata)
    yield Output(embedding_model_dict, output_name="ac_embedding_model_dict", metadata=metadata)


@asset(
    required_resource_keys={"reference_output_storage"},
    group_name="references",
)
def ac_embedding_references(
    context: AssetExecutionContext,
    ac_embeddings_loaded: list[Embedding],
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """Asset to load preprocessed reference data in embedding time range for autocalibration."""

    start_time = ac_embeddings_loaded[0].timestamp
    stop_time = ac_embeddings_loaded[-1].timestamp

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
