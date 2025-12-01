"""Test suite for flowanalyzer.versioning.utils module."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from flowanalyzer.autocalibration.configs import (
    AggregationConfig,
    EvaluationConfig,
    LoadModelConfig,
)
from flowanalyzer.autocalibration.ops.normalization_embedding import (
    EmbeddingNormalizationParameters,
)
from flowanalyzer.autocalibration.ops.normalization_flow import FlowNormalizationParameters
from flowanalyzer.data.configs import (
    CleaningConfig,
    LoadEmbeddingsConfig,
    LoadMeasurementsConfig,
    SamplingConfig,
)
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.postprocessing import EmbeddingPostprocessionParameters
from flowanalyzer.resources import ResourceConfig
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.versioning.utils import get_config_path, save_config_to_run, save_parameter_to_run


@pytest.mark.parametrize(
    "config_class,subdir,expected",
    [
        (CleaningConfig, "sub", Path("sub", Dirnames.routines, Filenames.cleaning_routine)),
        (SamplingConfig, "", Path(Dirnames.routines, Filenames.sampling_routine)),
        (LoadMeasurementsConfig, "abc", Path("abc", Dirnames.routines, Filenames.loading_routine)),
        (
            LoadEmbeddingsConfig,
            Path("x/y"),
            Path("x/y", Dirnames.routines, Filenames.load_embedding_routine),
        ),
        (AggregationConfig, None, Path(Dirnames.routines, Filenames.aggregation_routine)),
    ],
)
def test_get_config_path_valid(config_class, subdir, expected):
    """Test that get_config_path returns the expected path for known config types."""
    subdir = "" if subdir is None else subdir
    assert get_config_path(config=config_class, subdir=subdir) == expected


@pytest.mark.parametrize(
    "config_class",
    [
        # some other configs that have no defined path
        LoadModelConfig,
        ResourceConfig,
        EvaluationConfig,
    ],
)
def test_get_config_path_invalid(config_class):
    """Test that get_config_path raises ValueError for unknown config types."""
    with pytest.raises(ValueError, match=f"Unknown config type: {config_class.__name__}"):
        get_config_path(config=config_class)


@pytest.mark.parametrize(
    "config_class,run_id,subdir,expected_path",
    [
        (CleaningConfig, "run1", "sub", Path("sub", Dirnames.routines, Filenames.cleaning_routine)),
        (SamplingConfig, "run2", "", Path(Dirnames.routines, Filenames.sampling_routine)),
        (AggregationConfig, "run3", None, Path(Dirnames.routines, Filenames.aggregation_routine)),
    ],
)
def test_save_config_to_run_to_expected_path(config_class, run_id, subdir, expected_path):
    with (
        patch(
            "flowanalyzer.versioning.utils.get_config_path", return_value=expected_path
        ) as mock_get_path,
        patch("flowanalyzer.versioning.utils.get_run_artifact_storage") as mock_get_storage,
        patch("flowanalyzer.versioning.utils.save_standard_config") as mock_save_config,
    ):
        mock_storage = Mock()
        mock_get_storage.return_value = mock_storage
        save_config_to_run(config_class, run_id, subdir)
        mock_get_path.assert_called_once_with(config=config_class, subdir=subdir)
        mock_get_storage.assert_called_once_with(run_id=run_id)
        mock_save_config.assert_called_once_with(
            config=config_class,
            file_path=expected_path,
            data_storage=mock_storage,
            logger=None,
        )


def test_save_config_to_run_missing_run_id():
    config = CleaningConfig()
    with pytest.raises(ValueError, match="'run_id' must be provided for saving artifacts to run."):
        save_config_to_run(config=config, run_id=None)


@pytest.mark.parametrize(
    "param_instance,run_id,subdir,expected_path",
    [
        (
            NormalizationParameters(),
            "run1",
            "sub",
            NormalizationParameters.get_file_path("sub"),
        ),
        (
            EmbeddingPostprocessionParameters(),
            "run2",
            "",
            EmbeddingPostprocessionParameters.get_file_path(""),
        ),
        (
            EmbeddingNormalizationParameters(),
            "run3",
            "abc",
            EmbeddingNormalizationParameters.get_file_path("abc"),
        ),
        (
            FlowNormalizationParameters(),
            "run4",
            "",
            FlowNormalizationParameters.get_file_path(),
        ),
    ],
)
def test_save_parameter_to_run_saves_to_expected_path(
    param_instance, run_id, subdir, expected_path
):
    with (
        patch("flowanalyzer.versioning.utils.get_run_artifact_storage") as mock_get_storage,
        patch("numpy.save") as mock_np_save,
    ):
        mock_storage = Mock()
        mock_file = Mock()
        mock_storage.open_write_stream.return_value.__enter__ = Mock(return_value=mock_file)
        mock_storage.open_write_stream.return_value.__exit__ = Mock(return_value=None)
        mock_get_storage.return_value = mock_storage

        save_parameter_to_run(parameter=param_instance, run_id=run_id, subdir=subdir)

        mock_get_storage.assert_called_once_with(run_id=run_id)
        assert expected_path == param_instance.__class__.get_file_path(subdir=subdir)
        mock_storage.open_write_stream.assert_called_once_with(expected_path)
        mock_np_save.assert_called_once_with(mock_file, param_instance.as_dict(), allow_pickle=True)


def test_save_parameter_to_run_raises_if_run_id_missing():
    param = NormalizationParameters()
    with pytest.raises(ValueError, match="'run_id' must be provided for saving artifacts to run."):
        save_parameter_to_run(parameter=param, run_id=None)
