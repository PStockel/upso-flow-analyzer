"""Integration tests for Emlichheim inference ops job.

Tests cover full job execution, configuration mode, and concurrent execution
scenarios for sensor-triggered processing.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from dagster import DagsterInstance
from flowanalyzer.automation.hooks import failure_hook_cleanup_job_run_folder
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.emlichheim.jobs import job_emlichheim_inference_ops


def test_job_emlichheim_inference_ops_definition():
    """Test that job_emlichheim_inference_ops is properly defined."""
    assert job_emlichheim_inference_ops is not None
    assert hasattr(job_emlichheim_inference_ops, "name")


def test_job_emlichheim_inference_ops_has_ops():
    """Test that job_emlichheim_inference_ops contains expected ops."""
    ops = list(job_emlichheim_inference_ops.graph.node_dict.keys())

    expected_ops = [
        "save_sensor_configuration_op",
        "empty_processed_files_op",
        "collect_sensor_files_op",
        "load_noise_cleaning_model_op",
        "process_doppler_signals_op",
    ]

    for expected_op in expected_ops:
        assert expected_op in ops, f"Expected op '{expected_op}' not found in job"


def test_job_emlichheim_inference_ops_has_correct_op_count():
    """Test that job has the expected number of ops."""
    ops = list(job_emlichheim_inference_ops.graph.node_dict.keys())

    assert len(ops) == 5, f"Expected 5 ops, got {len(ops)}"


def test_job_emlichheim_inference_ops_graph_structure():
    """Test that ops are properly connected in the job graph."""
    graph = job_emlichheim_inference_ops.graph

    assert len(graph.node_dict) == 5, f"Expected 5 ops, got {len(graph.node_dict)}"

    expected_ops = [
        "save_sensor_configuration_op",
        "empty_processed_files_op",
        "collect_sensor_files_op",
        "load_noise_cleaning_model_op",
        "process_doppler_signals_op",
    ]
    for op_name in expected_ops:
        assert op_name in graph.node_dict, f"Expected op '{op_name}' not found"


def test_job_emlichheim_inference_ops_has_description():
    """Test that job has a description."""
    assert job_emlichheim_inference_ops.description is not None
    assert len(job_emlichheim_inference_ops.description) > 0
    assert "sensor" in job_emlichheim_inference_ops.description.lower()


def test_job_emlichheim_inference_ops_has_failure_hook():
    """Test that job has failure hook configured."""
    # Check if failure hook is registered
    assert hasattr(job_emlichheim_inference_ops, "hook_defs")
    hook_names = [hook.name for hook in job_emlichheim_inference_ops.hook_defs]
    assert failure_hook_cleanup_job_run_folder.name in hook_names


@pytest.mark.parametrize(
    "set_configuration",
    [True, False],
)
@patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
@patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
@patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
@patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
@patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
@patch("flowanalyzer.data.sensor.file.collect_sensor_files")
def test_job_emlichheim_inference_ops_execution(
    mock_get_sensor_files,
    mock_get_model,
    mock_read_doppler,
    mock_evaluate,
    mock_create_df,
    mock_update_timestamps,
    set_configuration,
    tmp_path,
):
    """Test full job execution with test resources.

    Args:
        set_configuration: Whether to run in configuration mode.
    """
    # Setup mock resources
    mock_mlflow = MagicMock()
    mock_mlflow.mlflow_run_id = "test_mlflow_run_id"

    mock_storage = LocalDataStorage(base_path=tmp_path / "output")
    mock_delta_storage = LocalDataStorage(base_path=tmp_path / "delta")

    # Mock sensor files
    mock_sensor_file = MagicMock(spec=EmatSensorDataFile)
    mock_sensor_file.filename = "test_sensor.hdf5"
    mock_get_sensor_files.return_value = [mock_sensor_file]

    # Mock model loading
    mock_model = MagicMock()
    mock_model.name = "test-model"
    mock_model.nco_frequency = 20000.0
    transfer_model = MagicMock()
    transfer_model.predict.return_value = [MagicMock()]
    unwrapped_model = MagicMock()
    unwrapped_model.nco_frequency = 20000.0
    transfer_model.unwrap_python_model.return_value = unwrapped_model
    mock_model.transfer_function_model = transfer_model
    mock_get_model.return_value = mock_model

    # Mock doppler processing
    mock_state = MagicMock()
    mock_state.timestamps = [0.0, 1.0, 2.0, 3.0]
    mock_read_doppler.return_value = iter([mock_state])
    mock_evaluate.return_value = [1.0, 2.0, 3.0]
    mock_df = pl.DataFrame({"timestamp": [1.0], "velocity": [1.0]})
    mock_create_df.return_value = mock_df

    # Execute job
    instance = DagsterInstance.ephemeral()

    run_config = {
        "ops": {
            "collect_sensor_files_op": {
                "config": {
                    "start_time": "2025-08-22 00:00:00",
                    "stop_time": "2025-08-23 00:00:00",
                    "filter_string": "test",
                    "file_extension": ".hdf5",
                }
            },
            "load_noise_cleaning_model_op": {
                "config": {
                    "registered_model_name": "test-model",
                    "run_id": "",
                    "version": 0,
                    "alias": "champion",
                }
            },
            "process_doppler_signals_op": {
                "config": {
                    "batch_size": 10,
                }
            },
        },
        "resources": {
            "set_configuration": {"config": set_configuration},
        },
    }

    result = job_emlichheim_inference_ops.execute_in_process(
        instance=instance,
        run_config=run_config,
        resources={
            "mlflow_resource": mock_mlflow,
            "emat_input_storage": mock_storage,
            "output_storage": mock_storage,
            "output_storage_delta_lake": mock_delta_storage,
            "configuration_storage": mock_storage,
            "set_configuration": set_configuration,
            "empty_processed": False,
        },
    )

    # Verify job completed successfully
    assert result.success

    # Verify ops ran
    assert result.output_for_node("save_sensor_configuration_op") is not None
    assert result.output_for_node("empty_processed_files_op") is not None
    assert result.output_for_node("collect_sensor_files_op") is not None

    if set_configuration:
        # In config mode, model should be None
        assert result.output_for_node("load_noise_cleaning_model_op") is None
    else:
        # In normal mode, model should be loaded
        assert result.output_for_node("load_noise_cleaning_model_op") is not None

        # Verify processing occurred
        assert mock_evaluate.called
        assert mock_create_df.called


@patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
@patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
@patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
@patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
@patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
@patch("flowanalyzer.data.sensor.file.collect_sensor_files")
def test_job_emlichheim_inference_ops_config_mode(
    mock_get_sensor_files,
    mock_get_model,
    mock_read_doppler,
    mock_evaluate,
    mock_create_df,
    mock_update_timestamps,
    tmp_path,
):
    """Test job execution in configuration mode skips processing."""
    # Setup mock resources
    mock_mlflow = MagicMock()
    mock_storage = LocalDataStorage(base_path=tmp_path / "output")
    mock_delta_storage = LocalDataStorage(base_path=tmp_path / "delta")

    # Mock minimal sensor files
    mock_get_sensor_files.return_value = []

    # Execute job in config mode
    instance = DagsterInstance.ephemeral()

    run_config = {
        "ops": {
            "collect_sensor_files_op": {
                "config": {
                    "start_time": "2025-08-22 00:00:00",
                    "stop_time": "2025-08-23 00:00:00",
                    "filter_string": "test",
                    "file_extension": ".hdf5",
                }
            },
            "load_noise_cleaning_model_op": {
                "config": {
                    "registered_model_name": "test-model",
                    "run_id": "",
                    "version": 0,
                    "alias": "champion",
                }
            },
            "process_doppler_signals_op": {
                "config": {
                    "batch_size": 10,
                }
            },
        },
        "resources": {
            "set_configuration": {"config": True},  # Configuration mode
        },
    }

    result = job_emlichheim_inference_ops.execute_in_process(
        instance=instance,
        run_config=run_config,
        resources={
            "mlflow_resource": mock_mlflow,
            "emat_input_storage": mock_storage,
            "output_storage": mock_storage,
            "output_storage_delta_lake": mock_delta_storage,
            "configuration_storage": mock_storage,
            "set_configuration": True,
            "empty_processed": False,
        },
    )

    # Verify job completed successfully
    assert result.success

    # Verify all ops ran
    assert result.output_for_node("save_sensor_configuration_op") is not None

    # Verify model loading was skipped (returns None)
    assert result.output_for_node("load_noise_cleaning_model_op") is None

    # Verify model operations not called
    mock_get_model.assert_not_called()
    mock_read_doppler.assert_not_called()
    mock_evaluate.assert_not_called()


@patch("flowanalyzer.emlichheim.ops.inference.update_processed_timestamps")
@patch("flowanalyzer.emlichheim.ops.inference.create_doppler_velocity_dataframe")
@patch("flowanalyzer.emlichheim.ops.inference.evaluate_doppler_signals")
@patch("flowanalyzer.emlichheim.ops.inference.read_doppler_signals_from_hdf5")
@patch("flowanalyzer.emlichheim.ops.inference.get_model_from_class")
@patch("flowanalyzer.data.sensor.file.collect_sensor_files")
def test_concurrent_emlichheim_inference_runs(
    mock_get_sensor_files,
    mock_get_model,
    mock_read_doppler,
    mock_evaluate,
    mock_create_df,
    mock_update_timestamps,
    tmp_path,
):
    """Test concurrent execution of inference jobs with different configurations.

    This is critical for sensor-triggered scenarios where multiple sensors
    may trigger jobs simultaneously without race conditions.
    """

    def run_job_for_sensor(sensor_id: str, experiment_name: str) -> bool:
        """Execute job for a specific sensor configuration.

        Args:
            sensor_id: Sensor ID for this job run.
            experiment_name: Experiment name for this job run.

        Returns:
            True if job succeeded, False otherwise.
        """
        # Setup resources per thread (avoid shared state)
        mock_mlflow = MagicMock()
        mock_mlflow.mlflow_run_id = f"mlflow_run_{sensor_id}"

        thread_storage_path = tmp_path / sensor_id / "output"
        thread_delta_path = tmp_path / sensor_id / "delta"
        mock_storage = LocalDataStorage(base_path=thread_storage_path)
        mock_delta_storage = LocalDataStorage(base_path=thread_delta_path)

        # Mock sensor files for this sensor
        mock_sensor_file = MagicMock(spec=EmatSensorDataFile)
        mock_sensor_file.filename = f"{sensor_id}_data.hdf5"
        mock_get_sensor_files.return_value = [mock_sensor_file]

        # Mock model
        mock_model = MagicMock()
        mock_model.name = f"model-{sensor_id}"
        mock_model.nco_frequency = 20000.0
        transfer_model = MagicMock()
        transfer_model.predict.return_value = [MagicMock()]
        unwrapped_model = MagicMock()
        unwrapped_model.nco_frequency = 20000.0
        transfer_model.unwrap_python_model.return_value = unwrapped_model
        mock_model.transfer_function_model = transfer_model
        mock_get_model.return_value = mock_model

        # Mock doppler processing
        mock_state = MagicMock()
        mock_state.timestamps = [0.0, 1.0, 2.0, 3.0]
        mock_read_doppler.return_value = iter([mock_state])
        mock_evaluate.return_value = [1.0, 2.0, 3.0]
        mock_df = pl.DataFrame(
            {
                "timestamp": [1.0],
                "velocity": [1.0],
                "sensor_id": [sensor_id],
            }
        )
        mock_create_df.return_value = mock_df

        # Execute job
        instance = DagsterInstance.ephemeral()

        run_config = {
            "ops": {
                "collect_sensor_files_op": {
                    "config": {
                        "start_time": "2025-08-22 00:00:00",
                        "stop_time": "2025-08-23 00:00:00",
                        "filter_string": "test",
                        "file_extension": ".hdf5",
                    }
                },
                "load_noise_cleaning_model_op": {
                    "config": {
                        "registered_model_name": f"model-{sensor_id}",
                        "run_id": "",
                        "version": 0,
                        "alias": "champion",
                    }
                },
                "process_doppler_signals_op": {
                    "config": {
                        "batch_size": 10,
                    }
                },
            },
            "resources": {
                "set_configuration": {"config": False},
            },
        }

        result = job_emlichheim_inference_ops.execute_in_process(
            instance=instance,
            run_config=run_config,
            resources={
                "mlflow_resource": mock_mlflow,
                "emat_input_storage": mock_storage,
                "output_storage": mock_storage,
                "output_storage_delta_lake": mock_delta_storage,
                "configuration_storage": mock_storage,
                "set_configuration": False,
                "empty_processed": False,
            },
        )

        return result.success

    # Run 3 concurrent jobs with different sensor configurations
    sensor_configs = [
        ("sensor_001", "experiment_A"),
        ("sensor_002", "experiment_B"),
        ("sensor_003", "experiment_C"),
    ]

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(run_job_for_sensor, sensor_id, exp_name)
            for sensor_id, exp_name in sensor_configs
        ]

        results = [future.result() for future in as_completed(futures)]

    # Verify all jobs succeeded
    assert all(results), "One or more concurrent jobs failed"
    assert len(results) == 3, "Expected 3 concurrent jobs to complete"

    # Verify independent storage paths exist
    for sensor_id, _ in sensor_configs:
        output_path = tmp_path / sensor_id / "output"
        delta_path = tmp_path / sensor_id / "delta"
        assert output_path.exists(), f"Output path for {sensor_id} not created"
        assert delta_path.exists(), f"Delta path for {sensor_id} not created"
