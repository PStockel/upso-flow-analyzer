# conftest.py
import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def set_test_environment():
    os.environ["AZURE_STORAGE_ACCOUNT_NAME_IN"] = "test_account_in"
    os.environ["AZURE_STORAGE_ACCOUNT_NAME_OUT"] = "test_account_out"
    os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"] = "/mnt/my_mounted_data"
    yield
    # Clean up environment variables if needed
    del os.environ["AZURE_STORAGE_ACCOUNT_NAME_IN"]
    del os.environ["AZURE_STORAGE_ACCOUNT_NAME_OUT"]
    del os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"]
