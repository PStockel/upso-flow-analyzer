"""Unit tests for automation sensor ops."""

import polars as pl
import yaml

from flowanalyzer.utils.filenames import Filenames

from .conftest import job_empty_processed_for_test, job_save_configuration_for_test


class TestEmptyProcessedFilesOp:
    """Tests for empty_processed_files_op."""

    def test_skip_when_not_requested(self, tmp_path):
        """Test op skips emptying when empty_processed=False."""
        output_base = tmp_path / "output"
        output_base.mkdir()

        run_config = {
            "resources": {
                "output_storage": {
                    "config": {
                        "output_base_path": str(output_base),
                        "sensor_id": "test-sensor",
                        "experiment_id": "test-experiment",
                    }
                },
                "empty_processed": {"config": {"empty_processed": False}},
            }
        }

        result = job_empty_processed_for_test.execute_in_process(run_config=run_config)

        assert result.success
        # File should NOT be created when empty_processed=False
        expected_path = (
            output_base
            / "test-sensor"
            / "test-experiment"
            / "job_empty_processed_for_test"
            / Filenames.processed_files_table
        )
        assert not expected_path.exists()

    def test_empty_when_requested(self, tmp_path):
        """Test op empties processed files when empty_processed=True."""
        output_base = tmp_path / "output"
        output_base.mkdir()

        run_config = {
            "resources": {
                "output_storage": {
                    "config": {
                        "output_base_path": str(output_base),
                        "sensor_id": "test-sensor",
                        "experiment_id": "test-experiment",
                    }
                },
                "empty_processed": {"config": {"empty_processed": True}},
            }
        }

        result = job_empty_processed_for_test.execute_in_process(run_config=run_config)

        assert result.success

        # File should be created with empty dict when empty_processed=True
        expected_path = (
            output_base
            / "test-sensor"
            / "test-experiment"
            / "job_empty_processed_for_test"
            / Filenames.processed_files_table
        )
        assert expected_path.exists()

        # Verify the file contains an empty list
        content = pl.read_parquet(expected_path)

        assert content.is_empty()


class TestSaveSensorConfigurationOp:
    """Tests for save_sensor_configuration_op."""

    sensor_id = "test-sensor-001"
    experiment_id = "test-experiment-001"

    def test_skip_in_normal_mode(self, tmp_path):
        """Test op skips saving when set_configuration=False."""
        config_base = tmp_path / "config"
        config_base.mkdir()

        run_config = {
            "resources": {
                "configuration_storage": {"config": {"input_base_path": str(config_base)}},
                "set_configuration": {"config": {"save_as_sensor_config": False}},
                "output_storage": {
                    "config": {
                        "output_base_path": str(tmp_path / "output"),
                        "sensor_id": self.sensor_id,
                        "experiment_id": self.experiment_id,
                    }
                },
            }
        }

        result = job_save_configuration_for_test.execute_in_process(run_config=run_config)

        assert result.success
        # No config file should be created when set_configuration=False
        # Check the sensor_configurations subdirectory (created by resource)
        sensor_config_dir = config_base / "sensor_configurations"
        if sensor_config_dir.exists():
            files = list(sensor_config_dir.iterdir())
            assert len(files) == 0

    def test_save_when_in_config_mode(self, tmp_path):
        """Test op saves configuration when set_configuration=True."""
        config_base = tmp_path / "config"
        config_base.mkdir()

        run_config = {
            "resources": {
                "configuration_storage": {"config": {"input_base_path": str(config_base)}},
                "set_configuration": {"config": {"save_as_sensor_config": True}},
                "empty_processed": {"config": {"empty_processed": False}},
                "output_storage": {
                    "config": {
                        "output_base_path": str(tmp_path / "output"),
                        "sensor_id": self.sensor_id,
                        "experiment_id": self.experiment_id,
                    }
                },
            }
        }

        result = job_save_configuration_for_test.execute_in_process(run_config=run_config)

        assert result.success

        # Config file should be created with proper naming in sensor_configurations subdir
        expected_filename = (
            f"job_save_configuration_for_test_sen_{self.sensor_id}_exp_{self.experiment_id}.yaml"
        )
        expected_path = config_base / "sensor_configurations" / expected_filename
        assert expected_path.exists()

        # Verify the saved config has the flags set correctly
        saved_config = yaml.safe_load(expected_path.read_text())
        assert (
            saved_config["resources"]["set_configuration"]["config"]["save_as_sensor_config"]
            is False
        )
        assert saved_config["resources"]["empty_processed"]["config"]["empty_processed"] is False
