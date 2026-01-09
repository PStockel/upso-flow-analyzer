"""Assets for calculation of doppler data for the sensors at Emlichheim."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from dagster import AssetExecutionContext, Output, asset

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.emlichheim.configs import ModelConfig, ProcessingConfig
from flowanalyzer.emlichheim.ops.doppler_evaluation import (
    check_batch_size_doppler_data,
    evaluate_doppler_signals,
    get_nco_frequency,
    read_doppler_signals_from_hdf5,
)
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.registry import add_description_to_run
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.filenames import Dirnames


@asset(
    required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"},
    group_name="emlichheim",
)
def em_noise_cleaning_model(
    context: AssetExecutionContext, config: ModelConfig
) -> Output[EmlichheimNoiseCleaningModel | None]:
    """Asset to load the transfer function from MLFlow."""
    if context.resources.set_configuration:
        transfer_model: None = None
        metadata = {"sensor_config_run": "true"}
    else:
        metadata = None
        transfer_model: EmlichheimNoiseCleaningModel = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
            logger=context.log,
        )

    return Output(transfer_model, metadata=metadata)


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="emlichheim",
)
def em_fit_and_log_noise_cleaning_model(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
):
    """Asset to log the transfer function to MLflow."""

    nco_frequency = get_nco_frequency(sensor_files[0])

    noise_cleaning_model: EmlichheimNoiseCleaningModel = get_model_from_class(
        model_name="ex-emlichheimnoisecleaning",
        nco_frequency=nco_frequency,
        logger=context.log,
    )

    # at this point we collect all states in-memory
    doppler_states_all_files = []

    max_file_num = check_batch_size_doppler_data(
        sensor_files=sensor_files,
        batch_size_in=len(sensor_files),
        logger=context.log,
    )

    context.log.info(f"Processing {max_file_num} files for transfer function fitting.")

    if max_file_num < len(sensor_files):
        context.log.warning(
            f"Processing only first {max_file_num} files out of {len(sensor_files)} "
            "to limit memory consumption during fitting."
        )

    # Collect all doppler states from sensor files
    for sensor_file in sensor_files[:max_file_num]:
        doppler_states_all_files.extend(
            read_doppler_signals_from_hdf5(sensor_file=sensor_file, swap_sensors=True)
        )

    noise_cleaning_model.fit(doppler_states=doppler_states_all_files)

    job_name = context.job_name
    dagster_run_id = context.dagster_run.run_id
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id
    run_config = get_run_config(context)

    log_dagster_run_config(config=run_config)

    set_model_name_tag(
        job_name=job_name,
        model=noise_cleaning_model,
        job_config=run_config,
        logger=context.log,
    )

    log_abstract_model(
        model=noise_cleaning_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    # TODO (André): check for dummy run
    add_description_to_run(
        jobname=job_name,
        dagster_run_id=dagster_run_id,
        mlflow_run_id=mlflow_run_id,
        model=noise_cleaning_model,
        run_config=run_config,
    )


@asset(
    required_resource_keys={"output_storage", "output_storage_delta_lake", "set_configuration"},
    group_name="emlichheim",
)
def em_process_doppler_signals(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    em_noise_cleaning_model: EmlichheimNoiseCleaningModel,
    config: ProcessingConfig,
) -> None:
    """
    Asset to calculate the doppler velocity for all loaded sensor files using the transfer model.

    1. Load doppler IQ data from each sensor file.
    2. Process data in batches to manage memory usage.
    3. For each state in the doppler data:
        - Clean the doppler IQ data using the transfer model.
        - Evaluate the cleaned data to compute flow velocities.
    4. Store the resulting velocities along with timestamps in Parquet and Delta Lake formats.

    Args:
        context (AssetExecutionContext): Dagster asset execution context.
        sensor_files (list[EmatSensorDataFile]): List of sensor data files to process.
        emlichheim_transfer_model (EmlichheimNoiseCleaningModel): Pre-trained transfer model
            for cleaning doppler data.
        config (ProcessingConfig): Configuration parameters for processing.
    Returns:
        None
    """

    if context.resources.set_configuration:
        pass
    else:
        # We iterate over all sensor files and run the cleaning
        # for each state in the file. The states are yielded.

        for sensor_file in sensor_files:
            timestamps = []
            velocities = []

            doppler_state_dicts = read_doppler_signals_from_hdf5(
                sensor_file=sensor_file, swap_sensors=True
            )

            # 396 to 420 in script
            for i, state in enumerate(doppler_state_dicts):
                context.log.info(f"Cleaning doppler state {i + 1} in file {sensor_file.filename}")

                timestamps.append(state.timestamps[1:])  # skip first timestamp

                # shape (num_samples, num_channels)
                # corresponds to cleaned_iq in script

                cleaned_doppler_state = em_noise_cleaning_model.transfer_function_model.predict(
                    [state],
                )

                velocities.append(
                    evaluate_doppler_signals(
                        cleaned_doppler_state[:, 20:30],
                        nco_frequency=em_noise_cleaning_model.transfer_function_model.unwrap_python_model().nco_frequency,
                    )
                )

            job_name = context.job_name

            output_storage: DataStorage = context.resources.output_storage
            output_storage_delta_lake: DataStorage = context.resources.output_storage_delta_lake

            filename = sensor_file.filename

            parquet_filepath = Path(*[job_name, Dirnames.flows, filename]).with_suffix(".parquet")

            delta_path = Path(*[job_name, "doppler_velocities"]).with_suffix(".delta")

            now = datetime.now(tz=ZoneInfo("UTC"))
            df = pl.DataFrame(
                {
                    "timestamp": np.concatenate(timestamps) * 1e6,
                    "flow_velocity": np.concatenate(velocities),
                    "source_file": filename,
                },
                schema={
                    "timestamp": pl.Int64,
                    "flow_velocity": pl.Float32,
                    "source_file": pl.Utf8,
                },
            ).with_columns(
                timestamp=pl.from_epoch("timestamp", time_unit="us"),
                created_at=pl.lit(now),
            )

            output_storage.write_parquet(
                data=df,
                path=parquet_filepath,
            )

            try:
                output_storage_delta_lake.write_delta(
                    data=df,
                    path=delta_path,
                    delta_merge_options={
                        "source_alias": "s",
                        "target_alias": "t",
                        "predicate": " AND ".join(
                            ["s.source_file = t.source_file", "s.timestamp = t.timestamp"]
                        ),
                    },
                )

            except NotImplementedError:
                context.log.warning(
                    "Delta Lake storage not implemented for the current data storage backend."
                )

            return None
