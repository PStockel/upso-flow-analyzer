"""Test the DataStorage class."""

from flowanalyzer.datastorage.datastoragebase import DataStorage


def check_data_storage_functionality(
    input_data_store: DataStorage, output_data_store: DataStorage, test_str="test"
):
    """
    Test the operations of the DataFileSystem class.
    """

    print("list input data store")
    print(input_data_store.ls())
    print("recursive list input data store")
    print(input_data_store.ls(recursive=True))
    print("list output data store")
    print(output_data_store.ls())
    print("recursive list output data store")
    print(output_data_store.ls(recursive=True))
    print("make subdirectories in output data store")
    output_data_store.mkdir(test_str)
    print("delete subdirectory in output data store")
    output_data_store.delete(test_str)
