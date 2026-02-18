"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import os
import logging
import pickle
from pathlib import Path

import numpy as np

from flowanalyzer.data.configs import (
    LoadReferencesConfig,
)
from flowanalyzer.autocalibration.configs import LoadEmbeddingsConfig
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.autocalibration.ops.loading import (
    load_embeddings_from_files,
)
from flowanalyzer.data.sensor.file import collect_sensor_files
from datetime import datetime
from flowanalyzer.utils.filenames import Dirnames, Jobnames
from sandbox.dataset_evaluation.ops.data import (
    load_reference_data,
)


def load_dataset(
    reference_storage: DataStorage,
    reference_config: LoadReferencesConfig,
    embedding_storage: DataStorage,
    start_time: str,
    stop_time: str,
    logger: logging.Logger | None = None,
    filter_string: str = "",
    file_extension: str = ".hdf5",
    use_full_embeddings: bool = False,
):
    """
    Loads embeddings and reference data using flowanalyzer functions

    Args:
        reference_storage (DataStorage): Storage for reference data
        reference_config (LoadReferencesConfig): Config for loading reference data
        embedding_storage (DataStorage): Storage for embeddings
        start_time (str): Start time for filtering data (format: "YYYY-MM-DD HH:MM:SS")
        stop_time (str): Stop time for filtering data (format: "YYYY-MM-DD HH:MM:SS")
        logger (logging.Logger | None): Optional logger to use for output.
        filter_string (str, optional): String to filter embedding files. Defaults to "".
        file_extension (str, optional): File extension to filter embedding files. Defaults to ".hdf5".
        use_full_embeddings (bool, optional): Whether to load full embeddings or not. Defaults to False.

    Returns:
        tuple: A tuple containing the loaded embeddings and reference data.

    """
    embedding_config = LoadEmbeddingsConfig()

    sub_directory = Path(
        *[
            Jobnames.fingerprint_inference,
            Dirnames.full_embedding if use_full_embeddings else Dirnames.embedding,
        ]
    )

    embedding_files = collect_sensor_files(
        data_storage=embedding_storage,
        sub_directory=sub_directory,
        start_time=start_time,
        stop_time=stop_time,
        filter_str=filter_string,
        file_extension=file_extension,
    )
    if logger:
        logger.info("Found %s embedding files in storage.", len(embedding_files))

    # Parallelize IO-bound embedding loads for speed
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers_env = os.getenv("EMBEDDING_LOAD_WORKERS")
    try:
        max_workers = int(max_workers_env) if max_workers_env else 8
    except ValueError:
        max_workers = 8

    def _load_one(idx_file):
        idx, emb_file = idx_file
        embeddings_in_file, _ = load_embeddings_from_files(
            embedding_files=[emb_file],
            loading_config=embedding_config,
            datahandler_storage=embedding_storage,
            logger=logger,
        )
        # Flatten to 1D as in ops.loading for consistency
        for emb in embeddings_in_file:
            emb.embedding_data = np.array(emb.embedding_data).reshape(-1)
        return idx, embeddings_in_file

    embeddings = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {
            pool.submit(_load_one, (i, f)): i for i, f in enumerate(embedding_files)
        }
        results = {}
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            try:
                _, emb_list = fut.result()
            except Exception as exc:
                logger.exception(
                    "Failed to load embeddings from file %s (index %s)",
                    embedding_files[idx],
                    idx,
                )
                continue
            results[idx] = emb_list
        for i in range(len(embedding_files)):
            embeddings.extend(results.get(i, []))

    if logger:
        logger.info("Loaded %s embeddings from storage.", len(embeddings))
        if embeddings:
            logger.info("Embedding dimension: %s", embeddings[0].embedding_data.shape)

    reference_start_time = start_time
    reference_stop_time = stop_time
    if isinstance(start_time, str) and isinstance(stop_time, str):
        reference_start_time = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S").timestamp()
        reference_stop_time = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S").timestamp()

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=reference_start_time,
        stop_time=reference_stop_time,
    )

    return embeddings, reference_data