"""
A short template on how to prepare and submit a job to an AzureML.
Requires the AzureML SDK and Azure Identity SDK to be installed.

Before running this skript make sure to login in azure with az login and
set the subscription with az account set --subscription <subscription_id>

"""

from azure.ai.ml import command, Input, Output, MLClient
from azure.ai.ml.constants import AssetTypes, InputOutputModes
from azure.identity import DefaultAzureCredential
import json


# Get the AzureML configuration and subscription information from the azure config file
with open(r"azure_config.json", "r") as config_json:
    azure_config = json.load(config_json)


# Connect to the AzureML workspace
ml_client = MLClient(
    DefaultAzureCredential(),
    azure_config["subscription_id"],
    azure_config["resource_group"],
    azure_config["workspace_name"],
)

# Set the input and output for the job:
inputs = {
    "input_data1": Input(
        type=AssetTypes.URI_FOLDER,
        path="azureml://datastores/config_for_ai_test_measurement/paths/03_Continental_ND",
        mode=InputOutputModes.RO_MOUNT,
    ),
}

outputs = {
    "output_data": Output(
        type=AssetTypes.URI_FOLDER,
        # path="azureml://datastores/cluster_job_output/paths/fillingLevels",
        path="azureml://datastores/cluster_job_output/paths/2025_short_config_evaluations",
        mode=InputOutputModes.RW_MOUNT,
        # optional: if you want to create a data asset from the output,
        # then uncomment `name` (`name` can be set without setting `version`,
        # and in this way, we will set `version` automatically for you)
        # name = "<name_of_data_asset>", # use `name` and `version` to create
        # a data asset from the output version = "<version>",
    )
}

# Set the environment variables for the job
env_vars = dict()
env_vars["AZURE_CLIENT_ID"] = azure_config["azure_client_id"]
env_vars["AZURE_SUBSCRIPTION_ID"] = azure_config["subscription_id"]
env_vars["AZURE_RESOURCE_GROUP"] = azure_config["resource_group"]
env_vars["AZURE_ML_WORKSPACE_NAME"] = azure_config["workspace_name"]


# Define command string for starting the job
command_str = (
    "poetry run python evaluate_liquid_level.py --input-data ${{ inputs.input_data1 }}"
    + " --output-data ${{ outputs.output_data }} --sensor PTN06"
)

# Define the cluster job
job = command(
    command=command_str,
    inputs=inputs,
    outputs=outputs,
    environment="azureml:upso_flow_analyzer:4",
    environment_variables=env_vars,
    compute="cheap-cpu",  # Cheap-cpu or NV12s-v3-cluster
    code=r"sandbox\continental\liquid_level_estimation",
    experiment_name="liquid_level_estimation",
    description="Evaluate the liquid level for short configuration measurements",
)


# Submit the command
submitted_job = ml_client.jobs.create_or_update(job)

# Print the name and status of the newly submitted job
print(f"Job Name: {submitted_job.name}")
print(f"Job Status: {submitted_job.status}")