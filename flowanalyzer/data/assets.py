"""Assets of data loading"""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import AggregationConfig
from flowanalyzer.data.configs import (
    LoadEmatSensorDataConfig,
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_from_file,
    load_raw_reference_files,
)
from flowanalyzer.data.ops.aggregation import (
    aggregate_embeddings_to_reference,
    aggregate_flowdata_to_reference,
)
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@multi_asset(
    required_resource_keys={"input_storage", "set_configuration"},
    group_name="load_emat_data",
    outs={
        "emat_sensor_files": AssetOut(),
        "emat_sensor_data_loaded": AssetOut(),
    },
)
def load_emat_sensor_files(context: AssetExecutionContext, config: LoadEmatSensorDataConfig):
    """Asset to collect and load EMAT sensor files."""

    if context.resources.set_configuration:
        stop_time = config.start_time
    else:
        stop_time = config.stop_time

    if context.job_name == Jobnames.fingerprint_fitting:
        random_sampling = True
    else:
        random_sampling = False

    input_storage: DataStorage = context.resources.input_storage

    context.log.info(f"Loading EMAT sensor data from {input_storage.base_path} ")
    emat_sensor_files = collect_sensor_files(
        data_storage=input_storage,
        start_time=config.start_time,
        stop_time=stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )

    if random_sampling:
        max_meas_num = 2.0 * 3600 / 66
        meas_num = len(emat_sensor_files) * 10
        sampling_factor = min(1.0, max_meas_num / meas_num)
    else:
        sampling_factor = 1.0

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=emat_sensor_files,
        measurements_to_load=config.measurements_to_load,
        sampling_factor=sampling_factor,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(bscans_loaded)} BScans from {len(emat_sensor_files)} files in "
        f"{input_storage.base_path} "
    )
    yield Output(emat_sensor_files, output_name="emat_sensor_files")
    yield Output(bscans_loaded, output_name="emat_sensor_data_loaded")


@multi_asset(
    required_resource_keys={"output_storage"},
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
    data_storage = context.resources.output_storage
    sub_directory = Path(
        *[
            Jobnames.fingerprint_inference,
            Dirnames.embedding if config.use_full_embeddings else Dirnames.embedding_postprocessed,
        ]
    )
    context.log.info(f"Loading embeddings from {Path(*[data_storage.base_path, sub_directory])!s}")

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
    yield Output(config.model_dump(), output_name="embeddings_config_dict")


@asset(
    group_name="Preprocessing_Reference",
    required_resource_keys={"reference_storage", "reference_pipeline"},
)
def reference_raw(
    context: AssetExecutionContext,
) -> dict[str, ReferenceDataGroup]:
    """
    Load reference data from file (CSV, Excel, etc.) into a dictionary of DataFrames.
    """
    config = context.resources.reference_pipeline.get_load_raw_references_config()
    reference_data = load_raw_reference_files(
        reference_storage=context.resources.reference_storage,
        logger=context.log,
        config=config,
    )
    context.log.info(
        f"Loaded {len(reference_data)} reference data from "
        f"{Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter string {config.filter_str}."
    )
    return reference_data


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
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(phase_reference)} reference data for time range"
        f" {start_time} to {stop_time} from "
        f"{Path(*[context.resources.reference_output_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.filter_str}."
    )
    return phase_reference


@multi_asset(
    group_name="aggregation_with_reference",
    outs={
        "embeddings_aggregated_with_reference": AssetOut(),
        "references_aggregated_with_reference": AssetOut(),
    },
)
def embeddings_aggregated_with_reference(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    references_loaded: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings and according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_loaded)} embeddings and "
        f" {len(references_loaded)} reference data items."
    )

    embeddings_aggregated_with_reference, references_aggregated_with_reference = (
        aggregate_embeddings_to_reference(
            embeddings=embeddings_loaded,
            reference_flowdata=references_loaded,
            separator_sampling_time=config.separator_sampling_time,
            aligned_timestamps_between_phases=config.aligned_timestamps_between_phases,
            combine_to_liquid=config.combine_to_liquid,
        )
    )

    yield Output(
        embeddings_aggregated_with_reference, output_name="embeddings_aggregated_with_reference"
    )
    yield Output(
        references_aggregated_with_reference, output_name="references_aggregated_with_reference"
    )


@multi_asset(
    group_name="autocalibration_eval",
    outs={"flow_estimations_aggregated": AssetOut(), "references_aggregated": AssetOut()},
)
def flowdata_aggregated_with_reference(
    context: AssetExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    references_loaded: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    flow_estimations_aggregated, references_aggregated = aggregate_flowdata_to_reference(
        estimations=flow_estimations,
        reference_flowdata=references_loaded,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=config.aligned_timestamps_between_phases,
        combine_to_liquid=config.combine_to_liquid,
    )
    context.log.info(
        f"Aggregated {len(flow_estimations)} flow estimations and "
        f"{len(references_loaded)} reference data items."
    )

    yield Output(flow_estimations_aggregated, output_name="flow_estimations_aggregated")
    yield Output(references_aggregated, output_name="references_aggregated")
