"""Assets of data loading"""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.data.configs import (
    LoadEmatSensorDataConfig,
    LoadEmatSensorFilesConfig,
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_from_file,
)
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.feature import add_features_to_embeddings
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@multi_asset(
    required_resource_keys={"input_storage", "set_configuration"},
    group_name="load_emat_files",
    outs={
        "sensor_files": AssetOut(),
        "emat_files_dict": AssetOut(),
    },
)
def load_sensor_files(
    context: AssetExecutionContext,
    config: LoadEmatSensorFilesConfig,
):
    """Asset to collect EMAT sensor files that should be used to for dataset generation."""
    if context.resources.set_configuration:
        emat_sensor_files = []
        metadata = {"sensor_config_run": "true"}
    else:
        input_storage: DataStorage = context.resources.input_storage

        context.log.info(f"Looking for EMAT sensor data at {input_storage.base_path}.")
        emat_sensor_files = collect_sensor_files(
            data_storage=input_storage,
            start_time=config.start_time,
            stop_time=config.stop_time,
            filter_str=config.filter_string,
            file_extension=config.file_extension,
            logger=context.log,
        )
        metadata = {
            "num_files": len(emat_sensor_files),
            "start_time": config.start_time,
            "stop_time": config.stop_time,
        }
        context.log.info(f"Registered {len(emat_sensor_files)} files in {input_storage.base_path}.")

    yield Output(emat_sensor_files, metadata=metadata, output_name="sensor_files")
    yield Output(config.model_dump(), output_name="emat_files_dict")


@multi_asset(
    required_resource_keys={"input_storage"},
    group_name="load_emat_data",
    outs={
        "emat_sensor_data_loaded": AssetOut(),
        "emat_loading_dict": AssetOut(),
    },
)
def load_emat_sensor_data(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    emat_files_dict: dict,
    config: LoadEmatSensorDataConfig,
):
    """Asset to collect and load EMAT sensor files."""
    input_storage: DataStorage = context.resources.input_storage

    context.log.info(
        f"Loading EMAT sensor data from {len(sensor_files)} files in {input_storage.base_path} "
    )

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=sensor_files,
        measurements_to_load=config.measurements_to_load,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(bscans_loaded)} BScans from {len(sensor_files)} files in "
        f"{input_storage.base_path} ",
    )
    emat_loading_dict = {**emat_files_dict, **config.model_dump()}
    yield Output(bscans_loaded, output_name="emat_sensor_data_loaded")
    yield Output(emat_loading_dict, output_name="emat_loading_dict")


@multi_asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="load_embeddings",
    outs={
        "embedding_files": AssetOut(),
        "embeddings_loaded": AssetOut(),
        "embeddings_config_dict": AssetOut(),
    },
)
def embeddings_loaded(
    context: AssetExecutionContext,
    config: LoadEmbeddingsConfig,
):
    """Asset to collect sensor files."""
    if context.resources.set_configuration:
        collected_embedding_files = []
        embeddings = []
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
            f"Loading embeddings from {Path(*[data_storage.base_path, sub_directory])!s}"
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
        embeddings = []
        for embedding_file in collected_embedding_files:
            embeddings_in_file = load_embeddings_from_file(
                data_storage=data_storage,
                embedding_file=embedding_file,
            )

            if config.use_features:
                try:
                    embeddings_extended = add_features_to_embeddings(
                        embeddings_in_file,
                        embedding_file,
                        data_storage,
                    )
                    embeddings.extend(embeddings_extended)
                except Exception as e:
                    context.log.info(f"No features found for file {embedding_file.filename}: {e}")
                    continue
            else:
                for embedding in embeddings_in_file:
                    embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)
                    embeddings.append(embedding)

        context.log.info(
            f"Loaded {len(embeddings)} Embeddings from {len(collected_embedding_files)} files in "
            f"{Path(*[data_storage.base_path, sub_directory])!s} ",
        )

    yield Output(collected_embedding_files, output_name="embedding_files", metadata=metadata)
    yield Output(embeddings, output_name="embeddings_loaded", metadata=metadata)
    yield Output(config.model_dump(), output_name="embeddings_config_dict", metadata=metadata)


@asset(
    required_resource_keys={"reference_output_storage"},
    group_name="load_references",
)
def references_loaded(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    config: LoadReferencesConfig,
) -> dict[str, list[FlowData]]:
    """Asset to load reference data for training the autocalibration."""

    start_time = embeddings_loaded[0].timestamp
    stop_time = embeddings_loaded[-1].timestamp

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
