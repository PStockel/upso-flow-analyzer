import os
from unittest.mock import MagicMock, patch

import pytest

from flowanalyzer.utils.dagsterutils import get_output_experiment_dir


@pytest.fixture
def mock_context():
    """
    Pytest fixture to create a mock AssetExecutionContext object.
    This mock simulates the behavior of a Dagster execution context.
    """
    context = MagicMock()
    context.run_id = "test_run_id_123"

    mock_run_stats = MagicMock()
    mock_run_stats.start_time = 1678886400.0  # Example timestamp (March 15, 2023, 14:20:00 UTC)

    context.instance.get_run_stats.return_value = mock_run_stats
    context.assets_def.group_names_by_key.values.return_value = ["default_asset_group"]
    return context


@pytest.fixture
def setup_experiment_location(tmp_path):
    """
    Pytest fixture to set the EXPERIMENT_LOCATION environment variable
    to a temporary directory provided by `tmp_path`.
    This ensures each test runs in a clean, isolated environment.
    `tmp_path` automatically handles cleanup after the test.
    """
    os.environ["EXPERIMENT_LOCATION"] = str(tmp_path)
    yield tmp_path


class TestGetOutputExperimentDir:
    """
    Test suite for the `get_output_experiment_dir` function.
    """

    EXPECTED_RUN_TIMESTAMP = "20230315_132000"

    @pytest.mark.parametrize(
        "env_var_value, expected_match",
        [
            (None, "EXPERIMENT_LOCATION environment variable is not set."),
            ("", "EXPERIMENT_LOCATION environment variable is not set."),
        ],
    )
    def test_raises_value_error_if_experiment_location_not_set(
        self, mock_context, env_var_value, expected_match
    ):
        """
        Tests that a ValueError is raised if the EXPERIMENT_LOCATION environment variable is not set
        or is empty.
        """
        if "EXPERIMENT_LOCATION" in os.environ:
            del os.environ["EXPERIMENT_LOCATION"]  # Ensure it's not set for this test

        # Patch os.getenv to return the desired value
        with patch("os.getenv", return_value=env_var_value):
            with pytest.raises(ValueError, match=expected_match):
                get_output_experiment_dir(mock_context, model_name="test_model")

    @pytest.mark.parametrize(
        "model_name_input, sub_folder_name_input, expected_dir_name_suffix, expected_path_type",
        [
            # Basic case with model name and subfolder
            ("my_awesome_model", "my_sub_folder", "my_awesome_model", "new_dir"),
            # Model name with special characters that should be sanitized
            ("My Model_v1.0 (test)-abc!", "my_sub_folder", "My_Model_v10_test-abc", "new_dir"),
            # Model name with trailing space that should be sanitized
            (
                "model_with_trailing_space ",
                "sub_folder_trailing",
                "model_with_trailing_space",
                "new_dir",
            ),
            # Model name provided, sub_folder_name is None, should use asset group
            ("another_model", None, "another_model", "new_dir"),
            # Existing directory, model name not provided, should find the existing one
            ("existing_model", "my_sub_folder", "existing_model", "existing_single_match"),
            # Existing directory, model name not provided, use asset group
            (
                "existing_model_asset_group",
                None,
                "existing_model_asset_group",
                "existing_single_match_asset_group",
            ),
        ],
    )
    def test_model_name_and_sub_folder_logic(  # noqa: PLR0913
        self,
        mock_context,
        setup_experiment_location,
        model_name_input,
        sub_folder_name_input,
        expected_dir_name_suffix,
        expected_path_type,
    ):
        """
        Tests the directory creation and finding logic based on the
        provision of `model_name` and `sub_folder_name`, including sanitization
        and the use of asset groups.

        `expected_path_type` controls the directory preparation and assertions:
        - 'new_dir': A new directory is expected.
        - 'existing_single_match': A single matching directory is pre-created,
                                   and the function should find it.
        - 'existing_single_match_asset_group': Same as 'existing_single_match', but with the asset
        group.
        """
        experiment_root = setup_experiment_location
        sub_folder_actual = sub_folder_name_input
        if sub_folder_actual is None:
            # Mocks the asset group name when sub_folder_name is None
            mock_context.assets_def.group_names_by_key.values.return_value = ["default_asset_group"]
            sub_folder_actual = "default_asset_group"
        else:
            # Ensures the asset group mock doesn't interfere when a sub_folder_name is explicitly
            # provided.
            mock_context.assets_def.group_names_by_key.values.return_value = ["dummy_group"]

        base_path = os.path.join(experiment_root, sub_folder_actual)

        # Preparation for 'existing' scenarios
        if "existing" in expected_path_type:
            os.makedirs(base_path, exist_ok=True)
            # Creates a directory that matches the timestamp
            os.makedirs(
                os.path.join(base_path, f"{expected_dir_name_suffix}_{self.EXPECTED_RUN_TIMESTAMP}")
            )

        expected_dir_name = f"{expected_dir_name_suffix}_{self.EXPECTED_RUN_TIMESTAMP}"
        expected_path = os.path.join(base_path, expected_dir_name)

        result_path = get_output_experiment_dir(
            mock_context,
            model_name=model_name_input if "existing" not in expected_path_type else None,
            sub_folder_name=sub_folder_name_input,
        )

        assert result_path == expected_path
        assert os.path.isdir(result_path)

    @pytest.mark.parametrize(
        "num_existing_dirs, expected_error_match",
        [
            (0, f"No output directory found matching timestamp '{EXPECTED_RUN_TIMESTAMP}'"),
            (2, f"Multiple output directories found matching timestamp '{EXPECTED_RUN_TIMESTAMP}'"),
        ],
    )
    def test_model_name_not_provided_error_cases(
        self, mock_context, setup_experiment_location, num_existing_dirs, expected_error_match
    ):
        """
        Tests error scenarios when `model_name` is not provided and
        either no or multiple matching directories are found.
        """
        experiment_root = setup_experiment_location
        sub_folder = "my_sub_folder"
        full_sub_folder_path = os.path.join(experiment_root, sub_folder)
        os.makedirs(full_sub_folder_path, exist_ok=True)

        # Creates the specified number of matching directories
        for i in range(num_existing_dirs):
            os.makedirs(
                os.path.join(
                    full_sub_folder_path,
                    f"model_{chr(65 + i)}_{self.EXPECTED_RUN_TIMESTAMP}_v{i + 1}",
                )
            )

        with pytest.raises(ValueError, match=expected_error_match):
            get_output_experiment_dir(mock_context, model_name=None, sub_folder_name=sub_folder)

    def test_model_name_not_provided_no_sub_folder_name_and_no_asset_group(
        self, mock_context, setup_experiment_location
    ):
        """
        Tests that a ValueError is raised if `sub_folder_name` is not provided
        and the asset definition contains no group names.
        """
        mock_context.assets_def.group_names_by_key.values.return_value = []
        with pytest.raises(ValueError, match="No subfolder_name given and no group name found"):
            get_output_experiment_dir(mock_context, model_name="some_model")

    def test_directory_exists_and_is_returned(self, mock_context, setup_experiment_location):
        """
        Tests that the function works correctly if the target output directory already exists.
        It should return the existing directory without error.
        """
        experiment_root = setup_experiment_location
        model_name = "existing_model_dir_test"
        sub_folder = "existing_sub_folder_for_test"
        expected_dir_name = f"{model_name}_{self.EXPECTED_RUN_TIMESTAMP}"
        expected_path = os.path.join(experiment_root, sub_folder, expected_dir_name)

        # Manually creates the directory before the function call.
        os.makedirs(expected_path)
        assert os.path.isdir(expected_path)

        result_path = get_output_experiment_dir(
            mock_context, model_name=model_name, sub_folder_name=sub_folder
        )

        assert result_path == expected_path
        assert os.path.isdir(result_path)
