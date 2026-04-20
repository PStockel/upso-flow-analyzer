"""Ops for Emlichheim noise cleaning model inference."""

from collections.abc import Iterator
from pathlib import Path

from dagster import OpExecutionContext, op
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.emlichheim.configs import ModelConfig, ProcessingConfig
from flowanalyzer.emlichheim.core.data import create_doppler_velocity_dataframe
from flowanalyzer.emlichheim.core.doppler_evaluation import (
    DopplerStateData,
    compute_flowrate,
    evaluate_doppler_signals,
    read_doppler_signals_from_hdf5,
)
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.catalog import CatalogEntries
from flowanalyzer.utils.filenames import Dirnames

ASCAN_START_INDEX = 20
ASCAN_END_INDEX = 30


@op(required_resource_keys={"mlflow_resource", "output_storage", "set_configuration"})
def load_noise_cleaning_model_op(
    context: OpExecutionContext, config: ModelConfig
) -> EmlichheimNoiseCleaningModel | None:
    """Load Emlichheim noise cleaning transfer function model from MLflow.

    This op loads a pre-trained noise cleaning model for Emlichheim doppler
    signal processing. The model is retrieved from MLflow using the provided
    configuration parameters (registered name, run ID, version, or alias).

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Model configuration specifying which model to load from MLflow.

    Returns:
        Loaded EmlichheimNoiseCleaningModel, or None if in configuration mode.

    Note:
        When set_configuration=True, this op returns None since the job is being
        run only to save the sensor configuration, not to load the model.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping noise cleaning model loading (configuration mode)")
        return None

    transfer_model: EmlichheimNoiseCleaningModel = get_model_from_class(
        model_name=config.registered_model_name,
        run_id=config.run_id,
        version=config.version,
        alias=config.alias,
        logger=context.log,
    )

    return transfer_model


@op(required_resource_keys={"output_storage", "output_storage_delta_lake", "set_configuration"})
def process_doppler_signals_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    noise_cleaning_model: EmlichheimNoiseCleaningModel | None,
    config: ProcessingConfig,
) -> None:
    """Process doppler signals using noise cleaning model to compute velocities.

    This op processes EMAT sensor files by:
    1. Loading doppler IQ data from each sensor file
    2. Cleaning the doppler data using the transfer function model
    3. Evaluating cleaned data to compute flow velocities
    4. Storing results in Parquet and Delta Lake formats

    The op processes data in batches to manage memory usage and handles
    states iteratively to avoid loading all data at once.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process.
        noise_cleaning_model: Pre-trained transfer model for cleaning doppler data.
            None if in sensor_config run.
        config: Processing configuration parameters (batch size, etc.).

    Raises:
        ValueError: If noise_cleaning_model is None when set_configuration is False.

    Note:
        When set_configuration=True, this op returns early without processing.
        The op handles cases where context.job_name is unavailable (e.g., during
        direct op invocation in tests) by using an empty string as fallback.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping doppler signal processing (configuration mode)")
        return

    if noise_cleaning_model is None:
        raise ValueError(
            "Noise cleaning model is None. Ensure load_noise_cleaning_model_op "
            "completed successfully and set_configuration is False."
        )

    output_storage: DataStorage = context.resources.output_storage
    output_storage_delta_lake: DataStorage = context.resources.output_storage_delta_lake

    try:
        job_name = context.job_name
    except Exception:
        job_name = ""

    for num_sensor_file, sensor_file in enumerate(sensor_files):
        context.log.info(
            f"Processing doppler signals for sensor file {num_sensor_file + 1}/"
            f"{len(sensor_files)}: {sensor_file.filename}"
        )

        timestamps = []
        velocities = []
        liquid_flowrates = []

        doppler_states: Iterator[DopplerStateData | None] = read_doppler_signals_from_hdf5(
            sensor_file=sensor_file,
            logger=context.log,
        )

        for i, state in enumerate(doppler_states):
            if state is None:
                context.log.warning(
                    f"Skipping doppler state {i + 1} in file {sensor_file.filename} "
                    "due to read error."
                )
                continue

            cleaned_doppler_state = noise_cleaning_model.transfer_function_model.predict(
                [state],
            )
            liquid_velocity, timestamp = evaluate_doppler_signals(
                timestamps=state.timestamps,
                cleaned_iq=cleaned_doppler_state,
                nco_frequency=noise_cleaning_model.transfer_function_model.unwrap_python_model().nco_frequency,
                channel_slice=slice(ASCAN_START_INDEX, ASCAN_END_INDEX),
            )
            timestamps.append(timestamp)
            velocities.append(liquid_velocity)
            if config.provide_liquid_flowrate:
                liquid_flowrate = compute_flowrate(
                    liquid_velocity=liquid_velocity,
                    pipe_inner_diameter=config.pipe_inner_diameter,
                    liquid_height=config.liquid_height,
                )
                liquid_flowrates.append(liquid_flowrate)
            else:
                liquid_flowrates.append(None)

        if not timestamps or not velocities:
            context.log.warning(
                f"No valid doppler states processed for file {sensor_file.filename}. Skipping file."
            )
            continue

        output_storage: DataStorage = context.resources.output_storage
        output_storage_delta_lake: DataStorage = context.resources.output_storage_delta_lake

        filename = sensor_file.filename

        parquet_filepath = Path(job_name, Dirnames.flows, filename).with_suffix(".parquet")

        delta_path = CatalogEntries.EMLICHHEIM_FLOW_DATA.value.blob_storage_path

        df = create_doppler_velocity_dataframe(
            timestamps=timestamps,
            velocities=velocities,
            liquid_flowrates=liquid_flowrates,
            source_filename=filename,
            context=context,
            noise_cleaning_model=noise_cleaning_model,
        )

        output_storage.write_parquet(
            data=df,
            path=parquet_filepath,
        )

        try:
            merge_keys = ["source_file", "timestamp", "mlflow_model_run_id"]

            output_storage_delta_lake.write_delta(
                data=df,
                path=delta_path,
                delta_merge_options={
                    "source_alias": "s",
                    "target_alias": "t",
                    "predicate": " AND ".join([f"s.{key} = t.{key}" for key in merge_keys]),
                },
                allow_schema_evolution=True,
                logger=context.log,
                partition_cols=["date"],
            )

        except NotImplementedError:
            context.log.warning(
                "Delta Lake storage not implemented for the current data storage backend."
            )

    update_processed_timestamps(
        files=sensor_files,
        run_id=noise_cleaning_model.run_id,
        output_storage=context.resources.output_storage,
        job_name=context.job_name,
        logger=context.log,
    )
