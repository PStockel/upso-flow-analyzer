"""
A short template on how to prepare and submit a job to an AzureML.
Requires the AzureML SDK and Azure Identity SDK to be installed.

Before running this script make sure to login in azure with az login and
set the subscription with az account set --subscription <subscription_id>

"""

from azure.ai.ml import command

from flowanalyzer.utils.clusterutils import (
    get_az_config,
    set_input_folders,
    set_output_folders,
    start_job,
)

if __name__ == "__main__":
    input_paths = ["azureml://datastores/test_container/paths/input"]
    output_paths = ["azureml://datastores/test_container/paths/output"]

    input_folders = set_input_folders(input_paths)
    output_folders = set_output_folders(output_paths)

    #### For testing a cluster job without preinstalling a new environment include the following
    # into the pyproject.toml file:

    # [[tool.poetry.packages]]
    # include = "flowanalyzer"

    # [[tool.poetry.packages]]
    # include = "clusterjobs"

    # and exchange

    # flowmeter = {version="25.6.1", source = "az_slid" }
    # by
    # flowmeter = {path = "flowmeter-25.3.0-py3-none-any.whl"}
    # Make sure to have the flowmeter package in the same directory as the pyproject.toml file.
    # This is needed to run the job without preinstalling the environment.
    #####

    command_str = (
        "poetry install && poetry run python "
        + "clusterjobs/job_testdatastorage/job_testdatastorage.py"
    )

    az_env_vars = get_az_config()

    job_command = command(
        command=command_str,
        inputs=input_folders,
        outputs=output_folders,
        environment="azureml:upso_flow_analyzer:2",
        environment_variables=az_env_vars,
        compute="cheap-cpu",  # Cheap-cpu or NV12s-v3-cluster
        code=r".",
        experiment_name="short_config_evaluation_example",
        description="Evaluate the test measurements of the short configurations",
    )
    submitted_job = start_job(job_command, az_env_vars)

    print(f"Job Name: {submitted_job.name}")
    print(f"Job Status: {submitted_job.status}")
