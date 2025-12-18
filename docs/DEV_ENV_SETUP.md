# Developer Environment Setup Guide

## Prerequisites

Before you begin, ensure that you have the following installed on your system:

- [Git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git)
- [UV](https://github.com/astral-sh/uv)

## Clone the Repository

```bash
git clone git@github.com:flowmeter-nxt/uspo-flow-analyzer.git
cd uspo-flow-analyzer
```

## Configure PATs for flowmeter package access

See **3. Set up Authentication** in [INSTALL_CUSTOM_PACKAGE.md](./INSTALL_CUSTOM_PACKAGE.md) for
instructions on how to set up access to the private `flowmeter` package.

## Install dependencies

If you are working on a Linux or Windows system, run

```bash
make install
```

If you are working on Linux and want to use cuda dependencies, run:

```bash
make install_cuda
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
