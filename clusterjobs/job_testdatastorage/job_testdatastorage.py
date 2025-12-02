"""
Test the DataStorage within a cluster job for mounted storage.
"""

from clusterjobs.job_testdatastorage.test_datastorage import (
    check_data_storage_functionality,
)
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.utils.clusterutils import get_inputs, get_outputs


def match_input_to_output_paths(
    input_paths: list[str], output_paths: list[str]
) -> tuple[list[str], list[str]]:
    """
    Matches input and output paths for data storage, as their number should be equal. If there are
    more output paths than input paths, an error is raised. If there is only one output path, it is
    duplicated for all input paths.
    Args:
        input_paths: list of paths to the input data
        output_paths: list of paths to the output data

    Returns:
        input_paths: matching list of paths to the input data
        output_paths: matching list of paths to the output data

    Raises:
        ValueError: If the number of input and output paths do not match or if there are more
                    output paths than input paths.
    """
    if len(input_paths) != len(output_paths):
        if len(output_paths) == 1:
            output_paths = [output_paths[0]] * len(input_paths)
        elif len(input_paths) < len(output_paths):
            raise ValueError(
                "More output data paths than input data paths. Number of input data paths must be "
                "equal to number of output data paths or only one output data path should be "
                "defined."
            )
        else:
            raise ValueError(
                "Number of input and output data paths must be equal or only one output path is "
                "allowed."
            )
    return input_paths, output_paths


if __name__ == "__main__":
    input_data_paths = get_inputs()
    output_data_paths = get_outputs()

    input_data_paths, output_data_paths = match_input_to_output_paths(
        input_paths=input_data_paths, output_paths=output_data_paths
    )
    for input_data_path, output_data_path in zip(input_data_paths, output_data_paths):
        input_data_storage = create_data_storage(input_data_path)
        output_data_storage = create_data_storage(output_data_path)
        check_data_storage_functionality(
            input_data_storage, output_data_storage, test_str="test_azure"
        )
