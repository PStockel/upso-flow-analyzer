"""Helper functions for autocalibration inference results saving.

This module contains pure business logic extracted from the inference ops module
for saving flow estimation results and tracking processed files.
"""

import logging

from flowanalyzer.autocalibration.configs import InferenceAggregationConfig
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.flow.flowdata import FlowData, save_flowdata_to_files
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage


def save_inference_results(
    data_storage: DataStorage,
    job_name: str,
    embedding_files: list[EmatSensorDataFile],
    temperature_corrected_embeddings: dict[str, list[Embedding]],
    estimations: dict[str, list[FlowData]],
    aggregation_config: InferenceAggregationConfig,
    logger: logging.Logger | None = None,
) -> None:
    """Save inference results to storage.

    Helper function to handle saving flow estimations and updating processed file tracking.

    Args:
        data_storage: Storage backend for saving results.
        job_name: Name of the current job for file path construction.
        embedding_files: Original embedding files for tracking and saving results.
        temperature_corrected_embeddings: Processed embeddings organized by phase.
        estimations: Estimated flow data organized by phase.
        aggregation_config: Inference aggregation configuration.
        logger: Optional logger instance.

    Raises:
        ValueError: If no phases are found in estimations for aggregation.
    """
    # Aggregation-aware output file selection
    if aggregation_config.apply_aggregation:
        if not estimations:
            raise ValueError("No estimations provided for aggregation.")
        first_phase = next(iter(estimations.keys()))
        output_embedding_files = [
            embedding.source_file for embedding in temperature_corrected_embeddings[first_phase]
        ]
        if logger:
            logger.info(
                f"Using aggregated embedding files for output: {len(output_embedding_files)} files"
            )
    else:
        output_embedding_files = embedding_files

    if logger:
        logger.info(f"Saving flow estimations for {len(output_embedding_files)} embedding files")
    for embedding_file in output_embedding_files:
        flowdata_in_file = {}
        for phase, phase_estimations in estimations.items():
            flowdata_in_file[phase] = [
                flowdata
                for flowdata in phase_estimations
                if flowdata.source_file.filename == embedding_file.filename
            ]
        save_flowdata_to_files(
            data_storage=data_storage,
            multiphase_flowdata=flowdata_in_file,
            filename=embedding_file.filename,
            logger=logger,
            job_name=job_name,
        )

    update_processed_timestamps(
        files=embedding_files,
        output_storage=data_storage,
        job_name=job_name,
        logger=logger,
    )
