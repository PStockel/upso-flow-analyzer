"""Module for dagster hooks to attach to assets or jobs"""

import logging
from pathlib import Path

from dagster import HookContext, failure_hook, success_hook

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.versioning.utils import save_config_to_run, save_parameter_to_run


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


@success_hook(
    required_resource_keys={"mlflow_resource"},
)
def hook_save_config_to_mflow_run(context: HookContext):
    """
    This hook function runs on job success and saves the config output
    assets to the mlflow run artifacts.
    """
    # TODO: save whole config resource as well?
    for key, config in context.op_output_values.items():
        if "config" not in key:
            continue
        try:
            save_config_to_run(
                config=config,
                run_id=context.resources.mlflow_resource.mlflow_run_id,
                subdir="",
                logger=context.log,
            )
            context.log.info(
                f"[Hook] Saved config files for resource '{key}' to mlflow artifacts.",
            )
        except Exception as e:
            err_msg = f"[Hook] Failed to save config '{key}' to mlflow: {e}"
            context.log.error(err_msg)
            raise ValueError(err_msg)


@success_hook(
    required_resource_keys={"mlflow_resource"},
)
def hook_save_parameters(context: HookContext):
    """
    This hook function runs on job success and saves the parameters
    output assets to the mlflow run artifacts.
    """
    if context.op_output_values == {"results": None}:
        context.log.info("[Hook] No output parameters to save to mlflow.")
        pass
    for key, param in context.op_output_values.items():
        # check if key contains 'parameters' or 'factor' to identify parameter outputs
        if any(x in key for x in ["parameters", "factor"]) is False and key != "result":
            continue
        try:
            if param is None:
                context.log.warning(
                    f"[Hook] '{key}' is None, skipping save to mlflow.",
                )
                continue
            save_parameter_to_run(
                parameter=param,
                run_id=context.resources.mlflow_resource.mlflow_run_id,
                subdir="",
                logger=context.log,
            )
            context.log.info(
                f"[Hook] Saved '{key}' files to mlflow artifacts.",
            )
        except Exception as e:
            err_msg = f"[Hook] Failed to save parameter '{key}' to mlflow: {e}"
            context.log.error(err_msg)
            raise ValueError(err_msg)
