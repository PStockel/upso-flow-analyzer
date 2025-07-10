"""This module contains utility functions for creating and submitting Azure ML jobs."""

import json
import logging
import os

from azure.ai.ml import Input, MLClient, Output
from azure.ai.ml.constants import AssetTypes, InputOutputModes
from azure.ai.ml.entities import Command
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()


def set_input_folders(input_paths: list[str]) -> dict:
    """
    Creates dict of input folders

    Args:
        input_paths: folder paths

    Returns:
        Dict of input folders
    """
    inputs = {}
    for num, path in enumerate(input_paths):
        inputs[f"input_data_{num}"] = Input(
            type=AssetTypes.URI_FOLDER,
            path=path,
            mode=InputOutputModes.RO_MOUNT,
        )
    return inputs


def set_output_folders(output_paths: list[str]) -> dict:
    """
    Creates dict of output folders

    Args:
        output_paths: folder paths

    Returns:
        Dict of output folders
    """
    outputs = {}
    for num, path in enumerate(output_paths):
        outputs[f"output_data_{num}"] = Output(
            type=AssetTypes.URI_FOLDER,
            path=path,
            mode=InputOutputModes.RW_MOUNT,
        )
    return outputs


def get_az_config_from_json():
    """
    Loads Azure ML configuration from config.json file

    Returns:
        dict: Azure ML configuration including client ID, subscription ID,
                resource group and workspace name.
    """
    with open(r"config.json") as config_json:
        azure_config = json.load(config_json)
    env_vars = dict()
    env_vars["AZURE_CLIENT_ID"] = azure_config["azure_client_id"]
    env_vars["AZURE_SUBSCRIPTION_ID"] = azure_config["subscription_id"]
    env_vars["AZURE_RESOURCE_GROUP"] = azure_config["resource_group"]
    env_vars["AZURE_ML_WORKSPACE_NAME"] = azure_config["workspace_name"]
    return env_vars


def get_az_config():
    """
    Gets Azure ML configuration from environment variables and
    returns dict of Azure ML configuration. If environment variables
    are not set, it tries to load the configuration from config.json file.

    Returns:
        dict: Azure ML configuration including client ID, subscription ID,
                resource group and workspace name.
    """

    env_vars = dict()
    env_vars["AZURE_CLIENT_ID"] = os.environ.get("AZURE_CLIENT_ID")
    env_vars["AZURE_SUBSCRIPTION_ID"] = os.environ.get("AZURE_SUBSCRIPTION_ID")
    env_vars["AZURE_RESOURCE_GROUP"] = os.environ.get("AZURE_RESOURCE_GROUP")
    env_vars["AZURE_ML_WORKSPACE_NAME"] = os.environ.get("AZURE_ML_WORKSPACE_NAME")

    if None in env_vars.values():
        logging.warning(
            "Azure environment variables not set. Trying to load from config.json instead."
        )
        return get_az_config_from_json()
    return env_vars


def start_job(job: Command, az_config: dict):
    """
    Creates Azure ML job based on job command
    Args:
        job: Azure ml job command
        az_config: env variables for MLClient setup
    Returns:
        Job: Submitted Azure ML job
    """
    ml_client = MLClient(
        DefaultAzureCredential(),
        az_config["AZURE_SUBSCRIPTION_ID"],
        az_config["AZURE_RESOURCE_GROUP"],
        az_config["AZURE_ML_WORKSPACE_NAME"],
    )
    # Submit the command
    return ml_client.jobs.create_or_update(job, validate=True)


def get_inputs() -> list[str]:
    """
    Get input data paths from environment variables.

    Returns:
        list[str]: List of input data paths.
    """
    input_data_paths = [
        os.environ.get(env_var)
        for env_var in os.environ.keys()
        if env_var.startswith("AZUREML_DATAREFERENCE_INPUT_DATA")
    ]
    return input_data_paths


def get_outputs() -> list[str]:
    """
    Get output data paths from environment variables.

    Returns:
        list[str]: List of output data paths.
    """
    output_data_paths = [
        os.environ.get(env_var)
        for env_var in os.environ.keys()
        if env_var.startswith("AZURE_ML_OUTPUT_OUTPUT_DATA")
    ]
    return output_data_paths
