# conftest.py
import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def set_test_environment():
    os.environ["AZURE_STORAGE_ACCOUNT_NAME"] = "test_account"
    os.environ["AZURE_STORAGE_CONNECTION_STRING"] = "test_connection_string"
    os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"] = "/mnt/my_mounted_data"
    yield
    # Clean up environment variables if needed
    del os.environ["AZURE_STORAGE_ACCOUNT_NAME"]
    del os.environ["AZURE_STORAGE_CONNECTION_STRING"]
    del os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"]
