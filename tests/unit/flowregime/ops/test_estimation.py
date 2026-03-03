"""Unit tests for flow regime estimation ops."""

from dagster import build_op_context
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
)


class TestCollectDatahandlerFilesOp:
    """Tests for collect_datahandler_files_op."""

    def test_skips_in_configuration_mode(self, datahandler_input_storage, output_storage):
        """Test that file collection is skipped in configuration mode."""
        config = EmatSensorFilesConfig(
            start_time="2025-10-24 00:00:00",
            stop_time="2025-10-25 00:00:00",
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        context = build_op_context(
            resources={
                "datahandler_input_storage": datahandler_input_storage,
                "output_storage": output_storage,
                "set_configuration": True,
            }
        )

        result = collect_datahandler_files_op(context, config)

        assert result == []

    def test_collects_files_from_primary_storage(self, seed_datahandler_files, output_storage):
        """Test that files are collected from primary datahandler storage."""
        storage, _created_files = seed_datahandler_files

        config = EmatSensorFilesConfig(
            start_time="2025-10-24 00:00:00",
            stop_time="2025-10-25 00:00:00",
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        context = build_op_context(
            resources={
                "datahandler_input_storage": storage,
                "output_storage": output_storage,
                "set_configuration": False,
            }
        )

        result = collect_datahandler_files_op(context, config)

        assert len(result) == 3
        assert all(hasattr(f, "filename") for f in result)

    def test_falls_back_to_output_storage_when_primary_empty(
        self, datahandler_input_storage, seed_fallback_files
    ):
        """Test fallback to output storage when primary storage has no files."""
        output_storage, _fallback_files = seed_fallback_files

        config = EmatSensorFilesConfig(
            start_time="2025-10-24 00:00:00",
            stop_time="2025-10-25 00:00:00",
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        context = build_op_context(
            resources={
                "datahandler_input_storage": datahandler_input_storage,  # Empty
                "output_storage": output_storage,  # Has files in subdirectory
                "set_configuration": False,
            }
        )

        result = collect_datahandler_files_op(context, config)

        assert len(result) == 2

    def test_filter_string_filters_files(self, tmp_path, output_storage):
        """Test that filter_string correctly filters files."""
        storage_path = tmp_path / "datahandler_filtered"
        storage_path.mkdir()

        # Create files with different names
        (storage_path / "mux_config_20251024_070000_001.hdf5").write_bytes(b"")
        (storage_path / "other_file_20251024_080000_001.hdf5").write_bytes(b"")

        storage = LocalDataStorage(base_path=str(storage_path))

        config = EmatSensorFilesConfig(
            start_time="2025-10-24 00:00:00",
            stop_time="2025-10-25 00:00:00",
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        context = build_op_context(
            resources={
                "datahandler_input_storage": storage,
                "output_storage": output_storage,
                "set_configuration": False,
            }
        )

        result = collect_datahandler_files_op(context, config)

        assert len(result) == 1
        assert "mux_config" in result[0].filename

    def test_time_range_filters_files(self, tmp_path, output_storage):
        """Test that time range correctly filters files."""
        storage_path = tmp_path / "datahandler_timerange"
        storage_path.mkdir()

        # Create files with different timestamps
        (storage_path / "mux_config_20251024_070000_001.hdf5").write_bytes(b"")  # In range
        (storage_path / "mux_config_20251024_120000_001.hdf5").write_bytes(b"")  # Out of range

        storage = LocalDataStorage(base_path=str(storage_path))

        config = EmatSensorFilesConfig(
            start_time="2025-10-24 06:00:00",
            stop_time="2025-10-24 09:00:00",  # Only includes 07:00
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        context = build_op_context(
            resources={
                "datahandler_input_storage": storage,
                "output_storage": output_storage,
                "set_configuration": False,
            }
        )

        result = collect_datahandler_files_op(context, config)

        assert len(result) == 1


class TestExtractDirectSignalMagnitudesOp:
    """Tests for extract_direct_signal_magnitudes_op."""

    def test_skips_in_configuration_mode(self):
        """Test that extraction is skipped in configuration mode."""
        context = build_op_context(
            resources={
                "set_configuration": True,
            }
        )

        result = extract_direct_signal_magnitudes_op(context, datahandler_files=[])

        assert result is None

    def test_returns_empty_arrays_for_empty_input(self):
        """Test that empty input returns empty arrays tuple."""
        context = build_op_context(
            resources={
                "set_configuration": False,
            }
        )

        result = extract_direct_signal_magnitudes_op(context, datahandler_files=[])

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert len(result[0]) == 0
        assert len(result[1]) == 0
