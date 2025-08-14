"""Assets of data loading"""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.benchmarking.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.flowdata.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensordata.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensordata.file import collect_sensor_files
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="load_embeddings",
    outs={
        "embedding_files": AssetOut(),
        "embeddings_loaded": AssetOut(),
    },
)
def embeddings_loaded(
    context: AssetExecutionContext,
    config: LoadEmbeddingsConfig,
):
    """Asset to collect sensor files."""
    data_storage = context.resources.output_storage
    sub_directory = Path(
        *[
            Jobnames.inference,
            Dirnames.embedding if config.use_full_embeddings else Dirnames.embedding_postprocessed,
        ]
    )
    context.log.info(f"Loading embeddings from {Path(*[data_storage.base_path, sub_directory])!s}")

    collected_embedding_files = collect_sensor_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.config_type,
        file_extension=config.file_extension,
        logger=context.log,
    )
    embeddings = []
    for embedding_file in collected_embedding_files:
        embeddings.extend(
            load_embeddings_from_file(data_storage=data_storage, embedding_file=embedding_file)
        )

    context.log.info(
        f"Loaded {len(embeddings)} Embeddings from {len(collected_embedding_files)} files in "
        f"{Path(*[data_storage.base_path, sub_directory])!s} "
    )

    # reshape embedding data to 1D array
    for embedding in embeddings:
        embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)

    yield Output(collected_embedding_files, output_name="embedding_files")
    yield Output(embeddings, output_name="embeddings_loaded")


@asset(required_resource_keys={"reference_output_storage"}, group_name="load_references")
def references_loaded(
    context: AssetExecutionContext, embeddings_loaded: list[Embedding], config: LoadReferencesConfig
) -> dict[str, list[FlowData]]:
    """Asset to load reference data for training the autocalibration."""

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

    sub_directory = Path(*[Jobnames.preprocess_reference, Dirnames.reference_cleaned])

    phase_reference = load_cleaned_reference_from_file(
        data_storage=context.resources.reference_output_storage,
        sub_directory=sub_directory,
        file_pattern=config.reference_file_pattern,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[context.resources.reference_output_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.reference_file_pattern}."
    )
    return phase_reference
