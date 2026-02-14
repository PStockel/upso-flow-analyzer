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
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-07-01 00:00:00"
    stop_time = "2025-07-05 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)

    # Format timestamps for filenames: YYYYMMDD_HHMMSS (no colons for Windows compatibility)
    start_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    stop_dt = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    start_time_formatted = start_dt.strftime("%Y%m%d_%H%M%S")
    stop_time_formatted = stop_dt.strftime("%Y%m%d_%H%M%S")
    
    # Get the script's directory for saving cache files
    script_dir = Path(__file__).parent
    
    cache_file_embeddings = script_dir / (
        f"embedding_data_{sensor_id}_{experiment_id}_{start_time_formatted}_"
        f"{stop_time_formatted}.npz"
    )
    cache_file_reference = script_dir / (
        f"reference_data_{separator_id}_{start_time_formatted}_"
        f"{stop_time_formatted}.pkl"
    )

    if os.path.exists(cache_file_embeddings) and os.path.exists(cache_file_reference):
        # Load embeddings
        data = np.load(cache_file_embeddings)
        embedding_array = data['embeddings']
        embedding_timestamps = data['timestamps']
        logger.info("Loaded cached embedding array: %s", embedding_array.shape)
        logger.info("Loaded cached timestamps: %s", embedding_timestamps.shape)
        
        # Load reference data from pickle file
        with open(cache_file_reference, 'rb') as f:
            reference_data = pickle.load(f)
        logger.info("Loaded cached reference data with %s phases", len(reference_data))
        for phase, refs in reference_data.items():
            logger.info("Phase %s: %s reference points", phase, len(refs))
    else:
        embeddings, reference_data = load_dataset(
            reference_storage=reference_storage,
            reference_config=reference_config,
            embedding_storage=embedding_storage,
            start_time=start_time,
            stop_time=stop_time,
            logger=logger,
            filter_string="mux_config",
            file_extension=".hdf5",
            use_full_embeddings=False,
        )

        embedding_array = (
            np.squeeze(np.array([emb.embedding_data for emb in embeddings])).reshape(
                (len(embeddings), -1)
            )
        )
        embedding_timestamps = np.array([emb.timestamp for emb in embeddings])
        
        logger.info("Embedding array shape: %s", embedding_array.shape)
        logger.info("Embedding timestamps shape: %s", embedding_timestamps.shape)
        
        # Save embeddings and timestamps
        np.savez(cache_file_embeddings, embeddings=embedding_array, timestamps=embedding_timestamps)
        logger.info("Saved embedding data and timestamps to %s", cache_file_embeddings)
        
        # Save reference data
        with open(cache_file_reference, 'wb') as f:
            pickle.dump(reference_data, f)
        logger.info("Saved reference data to %s", cache_file_reference)
        logger.info("Reference data contains %s phases:", len(reference_data))
        for phase, refs in reference_data.items():
            logger.info("Phase %s: %s reference points", phase, len(refs))
