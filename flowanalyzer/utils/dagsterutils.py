"""Module for utility functions for dagster ops, assets, and jobs."""

import os
from datetime import datetime, timezone
from typing import Optional

from dagster import AssetExecutionContext


def get_output_experiment_dir(
    context: AssetExecutionContext,
    model_name: Optional[str] = None,
    sub_folder_name: Optional[str] = None,
) -> str:
    """
    Constructs or finds the run-specific output directory.

    If model_name is provided:
        Creates a new directory named "{sanitized_model_name}_{run_timestamp}".
    If model_name is NOT provided:
        1. Extracts the run's timestamp.
        2. Searches for an existing subfolder in EXPERIMENT_LOCATION/sub_folder_name
           that exactly matches this timestamp.
        3. If exactly one such folder is found, it is used as the output directory.
        4. If zero or more than one such folders are found, a ValueError is raised.

    Args:
        context (AssetExecutionContext): The Dagster execution context, providing run details.
        model_name (Optional[str]): The name of the model being benchmarked. Can be None.
        sub_folder_name (str): An optional subfolder name (default is the first asset group name").

    Returns:
        str: The full path to the run-specific output directory.

    Raises:
        ValueError: If EXPERIMENT_LOCATION environment variable is not set,
                    or if model_name is None and the timestamp-based folder lookup fails.
    """
    experiment_location = os.getenv("EXPERIMENT_LOCATION")
    if not experiment_location:
        raise ValueError("EXPERIMENT_LOCATION environment variable is not set.")

    run_timestamp = datetime.fromtimestamp(
        context.instance.get_run_stats(context.run_id).start_time, tz=timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    if not sub_folder_name:
        try:
            sub_folder_name = list(context.assets_def.group_names_by_key.values())[0]
        except IndexError:
            raise ValueError(
                "No subfolder_name given and no group name found in the assets definition. "
                "Please provide a valid sub_folder_name."
            )
    base_experiment_path = os.path.join(experiment_location, sub_folder_name)
    os.makedirs(base_experiment_path, exist_ok=True)

    if model_name:
        sanitized_model_name = model_name.strip().replace(" ", "_")
        sanitized_model_name = "".join(
            c for c in sanitized_model_name if c.isalnum() or c in ["_", "-"]
        ).rstrip()
        run_output_dirname = f"{sanitized_model_name}_{run_timestamp}"
    else:
        matching_dirs = []
        for cur_dir in os.listdir(base_experiment_path):
            if run_timestamp in cur_dir:
                matching_dirs.append(cur_dir)

        if len(matching_dirs) == 1:
            run_output_dirname = matching_dirs[0]
        elif len(matching_dirs) == 0:
            raise ValueError(
                f"No output directory found matching timestamp '{run_timestamp}' "
                f"in '{base_experiment_path}'. Cannot determine output directory without model "
                f"name."
            )
        else:  # len(matching_dirs) > 1
            raise ValueError(
                f"Multiple output directories found matching timestamp '{run_timestamp}' "
                f"in '{base_experiment_path}'. Cannot determine output directory without model "
                f"name."
            )

    run_output_dir = os.path.join(base_experiment_path, run_output_dirname)
    os.makedirs(run_output_dir, exist_ok=True)
    return run_output_dir
