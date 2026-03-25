from flowanalyzer.datastorage.utils import STORAGE_ENV_VAR_BY_KEY


def test_storage_env_var_by_key_contains_expected_keys():
    expected_keys = {
        "emat_input_storage",
        "datahandler_input_storage",
        "output_storage",
        "configuration_storage",
        "reference_storage",
        "reference_output_storage",
        "dataset_storage",
        "camera_storage",
        "export_model_storage",
        "output_delta_lake_storage",
    }
    assert set(STORAGE_ENV_VAR_BY_KEY.keys()) == expected_keys
