# Developer Environment Setup Guide

## Prerequisites

Before you begin, ensure that you have the following installed on your system (see also [Getting Startet](https://loop.cloud.microsoft/p/eyJ3Ijp7InUiOiJodHRwczovL3Jvc2VuMi5zaGFyZXBvaW50LmNvbS8%2FbmF2PWN6MGxNa1ltWkQxaUlXTkJhbEkzWW1SVll6QmhSa1ZUY1UxRFpXcDNhVWRMU0UxbU9VaGpNRVpOY21aa1JrdGlNalpMVVhKc2NsOWlXRTlMZEdKVFNVTkRiemwzVlVSMlRUWW1aajB3TVZsUk1rTlFWelZWTnpkTFJqVTNTbG8zUmtkSlFUZFhVRTFXUmt0Q1J6ZFNKbU05Sm1ac2RXbGtQVEUlM0QiLCJyIjpmYWxzZX0sInAiOnsidSI6Imh0dHBzOi8vcm9zZW4yLnNoYXJlcG9pbnQuY29tLzpmbDovci9jb250ZW50c3RvcmFnZS9DU1BfZWRkMTA4NzAtNTRiNy00NjczLTg1MTEtMmE4YzA5ZThmMDg4L0RvY3VtZW50JTIwTGlicmFyeS9Mb29wQXBwRGF0YS9VbnRpdGxlZC5sb29wP2Q9d2VkNWZlOGM0ZWJkOTRiMjE5NjNjNDdlMWQ1NjAwZTVjJmNzZj0xJndlYj0xJm5hdj1jejBsTWtaamIyNTBaVzUwYzNSdmNtRm5aU1V5UmtOVFVGOWxaR1F4TURnM01DMDFOR0kzTFRRMk56TXRPRFV4TVMweVlUaGpNRGxsT0dZd09EZ21aRDFpSVdOQmFsSTNZbVJWWXpCaFJrVlRjVTFEWldwM2FVZExTRTFtT1Voak1FWk5jbVprUmt0aU1qWkxVWEpzY2w5aVdFOUxkR0pUU1VORGJ6bDNWVVIyVFRZbVpqMHdNVmxSTWtOUVZ6WkZOVUpRTmpOWFVFeEZSa1phVFZCRFNEUklTMWRCUkZNMEptTTlKVEpHSm1ac2RXbGtQVEVtWVQxTWIyOXdRWEJ3Sm5BOUpUUXdabXgxYVdSNEpUSkdiRzl2Y0Mxd1lXZGxMV052Ym5SaGFXNWxjaVo0UFNVM1FpVXlNbmNsTWpJbE0wRWxNakpVTUZKVVZVaDRlV0l6VG14aWFrbDFZekpvYUdOdFZuZGlNbXgxWkVNMWFtSXlNVGhaYVVacVVWZHdVMDR5U210V1YwMTNXVlZhUmxVelJrNVJNbFp4WkRKc1NGTXdhRTVhYW14SldYcENSMVJZU20xYVJWcE1XV3BKTWxNeFJubGlTRXBtV1d4b1VGTXpVbWxWTUd4RVVUSTROV1F4VmtWa2F6QXlaa1JCZUZkV1JYbFJNVUpZVGxaVk0wNHdkRWRPVkdSTFYycGtSMUl3YkVKT01XUlJWRlphUjFNd1NraE9NVWtsTTBRbE1qSWxNa01sTWpKcEpUSXlKVE5CSlRJeU5UWTFaVEppTmpVdE9ETXpZaTAwTkRNekxXRmhOVGN0WWpjek5UUXdPV1EwWWpJMUpUSXlKVGRFIiwiciI6ZmFsc2V9LCJpIjp7ImkiOiI1NjVlMmI2NS04MzNiLTQ0MzMtYWE1Ny1iNzM1NDA5ZDRiMjUifX0%3D) ):

- [pipx](https://pipx.pypa.io/stable/installation/)
- [Git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git)
- [UV](https://github.com/astral-sh/uv)
- [Azure-CLI](https://learn.microsoft.com/de-de/cli/azure/install-azure-cli?view=azure-cli-latest) (without admin rights you can install it using zip-file or by using `pipx install azure-cli` and adding it to PATH)

## Clone the Repository

```bash
git clone git@github.com:flowmeter-nxt/uspo-flow-analyzer.git
cd uspo-flow-analyzer
```

## Configure PATs for flowmeter package access

See **3. Set up Authentication** in [INSTALL_CUSTOM_PACKAGE.md](./INSTALL_CUSTOM_PACKAGE.md) for
instructions on how to set up access to the private `flowmeter` package.

### Set Env variables for custom packages

Grant uv [access to the slid custom packages](INSTALL_CUSTOM_PACKAGE.md) by setting the referring Credentials.

```bash
$env:UV_INDEX_AZ_SLID_USERNAME="unused"
$env:UV_INDEX_AZ_SLID_PASSWORD="<your_pat>"
```

## Install dependencies

If you can use `make` use

```bash
make install
```

to install the dependencies, if not you can use the uv command from the Makefile directly:

```bash
uv sync --frozen --extra ml-cpu --group dev --group azure
```

If you are want to use cuda dependencies, run

```bash
make install_cuda
```

or

```bash
uv sync --frozen --extra ml-cuda --group dev --group azure
```

instead. Unfortunately, you have to install a older pytorch version,
because there is no Mac support provided by Pytorch.

## Environment variables

Create a `.env` file in the project root directory with the content of
the `sample.env` file.

In your `.env` file, change the unset values according to your setup.
How to get the values for each variable is described in the `sample.env` file.

## Login to Azure

To access Azure resources (e.g. for interacting with the Azure Blob Storage), you need to log in
using the Azure CLI. Run the following command and follow the prompts to authenticate:

```bash
az login
```

Hint: Make sure you have the permissions to access the resources you need.

Input storage account name, output storage account name and container names can be found in
the `sample.env` file (see AZURE_STORAGE_ACCOUNT_NAME_IN, AZURE_STORAGE_ACCOUNT_NAME_OUT, and
location variables e.g. `iothub`, `results`, `reference`, `datasets`)

## Test setup

### Run tests

Ensure everything is set up correctly by running the tests:

```bash
make test
```

### Test MLFlow

To verify that MLFlow is working correctly, start the MLFlow server:

```bash
make mlflow
```

Then, open your web browser and navigate to `http://localhost:5000` to access the MLFlow UI.

### Test Dagster

To verify that Dagster is working correctly, start the Dagster UI:

```bash
make dagster_ui
```

Then, open your web browser and navigate to `http://localhost:3000` to access the Dagster UI.

Start a Dagster pipeline run using the Dagster UI.
