"""Module for dagster hooks to attach to assets or jobs"""

import logging
from pathlib import Path

from dagster import HookContext, failure_hook, success_hook

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames


def remove_folder_hook(data_storage: DataStorage, path_to_remove: Path, logger: logging.Logger):
    """
    Remove path_to_remove recursive from data_storage.
    """
    logger.info(f"[Hook] Attempting to clean up path: {path_to_remove}")
    try:
        data_storage.delete(path=path_to_remove, recursive=True)
        logger.info(f"[Hook] Successfully cleaned up {path_to_remove}")

    except Exception as e:
        logger.error(f"[Hook] Failed to clean up {path_to_remove}: {e}", exc_info=True)


@success_hook(
    required_resource_keys={"output_storage"},
)
def success_hook_cleanup_job_run_folder(context: HookContext):
    """
    This hook function runs on job success and removes the files of the
    output_storage.basepath/job_name/run_id folder.
    """
    folder_path_to_remove = Path(context.job_name, Dirnames.temp_run(context.run_id))
    remove_folder_hook(
        path_to_remove=folder_path_to_remove,
        logger=context.log,
        data_storage=context.resources.output_storage,
    )


@failure_hook(
    required_resource_keys={"output_storage"},
)
def failure_hook_cleanup_job_run_folder(context: HookContext):
    """
    This hook function runs on job failure and removes the files of the
    output_storage.basepath/job_name/run_id folder.
    """
    folder_path_to_remove = Path(context.job_name, Dirnames.temp_run(context.run_id))
    remove_folder_hook(
        path_to_remove=folder_path_to_remove,
        logger=context.log,
        data_storage=context.resources.output_storage,
    )
