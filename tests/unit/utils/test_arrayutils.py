"""Unit tests for array utility functions in flowanalyzer.utils.arrayutils."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from numpy.testing import assert_array_almost_equal

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.utils.arrayutils import (
    calculate_cosine_similarity,
    compose_bscans_to_tensor,
    denorm_from_min_to_max,
    denorm_from_standard,
    norm_from_min_to_max,
    norm_to_standard,
)


class TestNormFromMinToMax:
    @pytest.mark.parametrize(
        "array, min_val, max_val, expected",
        [
            # simple scaling
            (np.array([0, 5, 10]), 0, 10, np.array([0.0, 0.5, 1.0])),
            # negativ values
            (np.array([-10, 0, 10]), -10, 10, np.array([0.0, 0.5, 1.0])),
            # array already in range [0, 1]
            (np.array([0.2, 0.5, 0.8]), 0, 1, np.array([0.2, 0.5, 0.8])),
            # min/max are floats
            (np.array([0.1, 0.3, 0.5]), 0.1, 0.5, np.array([0.0, 0.5, 1.0])),
            # multi dimensional array
            (np.array([[0, 5], [10, 15]]), 0, 15, np.array([[0.0, 1 / 3], [2 / 3, 1.0]])),
            # min and max are arrays
            (
                np.array([1, 2, 3, 4]),
                np.array([0, 0, 0, 0]),
                np.array([10, 10, 10, 10]),
                np.array([0.1, 0.2, 0.3, 0.4]),
            ),
            # elementwise min and max
            (
                np.array([5, 10, 15, 25]),
                np.array([0, 5, 0, 15]),
                np.array([10, 15, 20, 25]),
                np.array([0.5, 0.5, 0.75, 1.0]),
            ),
        ],
    )
    def test_norm_from_min_to_max(self, array, min_val, max_val, expected):
        """Test correct normalization for various input combinations."""
        result = norm_from_min_to_max(array, min_val, max_val)
        assert_array_almost_equal(result, expected)

    def test_empty_array(self):
        """Test normalization with an empty array."""
        result = norm_from_min_to_max(np.array([]), 0, 10)
        assert result.size == 0

    def test_with_nan_values(self):
        """Test normalization with NaN values in the input array."""
        array = np.array([1, np.nan, 3])
        result = norm_from_min_to_max(array, 1, 3)
        assert result[0] == 0.0
        assert np.isnan(result[1])
        assert result[2] == 1.0

    def test_min_equals_max(self):
        """Test normalization when min_val equals max_val (should warn and return nan/inf)."""
        with pytest.warns(RuntimeWarning):
            result = norm_from_min_to_max(np.array([1, 2, 3]), 5, 5)
            assert np.all(np.isnan(result) | np.isinf(result))

    def test_shape_mismatch_raises(self):
        """Test that shape mismatch between array and min/max raises ValueError."""
        arr = np.array([1, 2, 3])
        min_val = np.array([0, 1])
        max_val = np.array([2, 3])
        with pytest.raises(ValueError):
            norm_from_min_to_max(arr, min_val, max_val)

    def test_type_error(self):
        """Test that passing non-array types raises TypeError."""
        with pytest.raises(TypeError):
            norm_from_min_to_max("not an array", 0, 1)


class TestNormToStandard:
    @pytest.mark.parametrize(
        "array, mean, std, expected",
        [
            (np.array([1, 2, 3]), 2, 1, np.array([-1.0, 0.0, 1.0])),
            (np.array([0, 0, 0]), 0, 1, np.array([0.0, 0.0, 0.0])),
            (np.array([1, 2, 3]), 2, 0.5, np.array([-2.0, 0.0, 2.0])),
        ],
    )
    def test_norm_to_standard(self, array, mean, std, expected):
        """Test standard normalization for various means and stds."""
        result = norm_to_standard(array, mean, std)
        assert_array_almost_equal(result, expected)

    def test_zero_std_warns(self):
        """Test normalization with std=0 returns inf/nan and warns."""
        with pytest.warns(RuntimeWarning):
            result = norm_to_standard(np.array([1, 2, 3]), 2, 0)
            assert np.all(np.isinf(result) | np.isnan(result))

    def test_shape_mismatch_raises(self):
        """Test that shape mismatch between array and mean/std raises ValueError."""
        arr = np.array([1, 2, 3])
        mean = np.array([0, 1])
        std = np.array([1, 2])
        with pytest.raises(ValueError):
            norm_to_standard(arr, mean, std)

    def test_type_error(self):
        """Test that passing non-array types raises TypeError."""
        with pytest.raises(TypeError):
            norm_to_standard("not an array", 0, 1)


class TestDenormFromStandard:
    @pytest.mark.parametrize(
        "array, mean, std, expected",
        [
            (np.array([-1.0, 0.0, 1.0]), 2, 1, np.array([1, 2, 3])),
            (np.array([0.0, 0.0, 0.0]), 0, 1, np.array([0, 0, 0])),
            (np.array([-2.0, 0.0, 2.0]), 2, 0.5, np.array([1, 2, 3])),
        ],
    )
    def test_denorm_from_standard(self, array, mean, std, expected):
        """Test denormalization from standard for various means and stds."""
        result = denorm_from_standard(array, mean, std)
        assert_array_almost_equal(result, expected)

    def test_shape_mismatch_raises(self):
        """Test that shape mismatch between array and mean/std raises ValueError."""
        arr = np.array([1, 2, 3])
        mean = np.array([0, 1])
        std = np.array([1, 2])
        with pytest.raises(ValueError):
            denorm_from_standard(arr, mean, std)

    def test_type_error(self):
        """Test that passing non-array types raises TypeError."""
        with pytest.raises(TypeError):
            denorm_from_standard("not an array", 0, 1)


class TestDenormFromMinToMax:
    @pytest.mark.parametrize(
        "array, min_val, max_val, expected",
        [
            (np.array([0.0, 0.5, 1.0]), 0, 10, np.array([0, 5, 10])),
            (np.array([0.0, 0.5, 1.0]), -10, 10, np.array([-10, 0, 10])),
            (np.array([0.2, 0.5, 0.8]), 0, 1, np.array([0.2, 0.5, 0.8])),
        ],
    )
    def test_denorm_from_min_to_max(self, array, min_val, max_val, expected):
        """Test denormalization from min/max for various input combinations."""
        result = denorm_from_min_to_max(array, min_val, max_val)
        assert_array_almost_equal(result, expected)

    def test_shape_mismatch_raises(self):
        """Test that shape mismatch between array and min/max raises ValueError."""
        arr = np.array([1, 2, 3])
        min_val = np.array([0, 1])
        max_val = np.array([2, 3])
        with pytest.raises(ValueError):
            denorm_from_min_to_max(arr, min_val, max_val)

    def test_type_error(self):
        """Test that passing non-array types raises TypeError."""
        with pytest.raises(TypeError):
            denorm_from_min_to_max("not an array", 0, 1)


class TestComposeBscansToTensor:
    def test_compose_bscans_to_tensor(self):
        """Test tensor composition from a batch of BScan objects."""
        scan_data_1 = np.ones((2, 3, 4), dtype=np.complex64)
        scan_data_2 = np.zeros((2, 3, 4), dtype=np.complex64)
        dummy_file = Mock(spec=EmatSensorDataFile)
        bscan_1 = BScan(
            scan_data=scan_data_1,
            timestamp=1.0,
            ascan_sampling_time=1.0,
            source_file=dummy_file,
        )
        bscan_2 = BScan(
            scan_data=scan_data_2,
            timestamp=2.0,
            ascan_sampling_time=1.0,
            source_file=dummy_file,
        )
        batch = [(bscan_1, {}, []), (bscan_2, {}, [])]
        result = compose_bscans_to_tensor(batch)
        assert "timestamps" in result and "input_tensor" in result
        assert isinstance(result["timestamps"], np.ndarray)
        assert isinstance(result["input_tensor"], torch.Tensor)
        assert result["input_tensor"].shape[0] == 2

    def test_empty_batch(self):
        """Test that an empty batch raises ValueError."""
        with pytest.raises(ValueError, match="need at least one array to stack"):
            compose_bscans_to_tensor([])

    def test_shape_mismatch_raises(self):
        """Test that BScans with different scan_data shapes raise ValueError."""
        dummy_file = Mock(spec=EmatSensorDataFile)
        bscan_1 = BScan(
            scan_data=np.ones((2, 3, 4), dtype=np.complex64),
            timestamp=1.0,
            ascan_sampling_time=1.0,
            source_file=dummy_file,
        )
        bscan_2 = BScan(
            scan_data=np.ones((2, 2, 4), dtype=np.complex64),
            timestamp=2.0,
            ascan_sampling_time=1.0,
            source_file=dummy_file,
        )
        with pytest.raises(ValueError):
            compose_bscans_to_tensor([(bscan_1, {}, []), (bscan_2, {}, [])])


class TestCalculateCorrelation:
    @pytest.mark.parametrize(
        "vec1, vec2, expected_corr",
        [
            (np.array([1, 0]), np.array([1, 0]), 1.0),
            (np.array([1, 0]), np.array([0, 1]), 0.0),
            (np.array([1, 2]), np.array([2, 4]), 1.0),
            (np.array([1, -1]), np.array([-1, 1]), -1.0),
        ],
    )
    def test_calculate_correlation(self, vec1, vec2, expected_corr):
        """Test correlation calculation for various vector pairs."""
        result = calculate_cosine_similarity(vec1, vec2)
        assert np.isclose(result, expected_corr)

    def test_zero_vector(self):
        """Test correlation calculation for zero vectors."""
        result = calculate_cosine_similarity(np.array([0, 0]), np.array([0, 0]))
        assert result == 0

    def test_length_mismatch_raises(self):
        """Test that correlation with different length vectors raises ValueError."""
        v1 = np.array([1, 2, 3])
        v2 = np.array([1, 2])
        with pytest.raises(ValueError):
            calculate_cosine_similarity(v1, v2)
