import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from flowanalyzer.utils.arrayutils import norm_from_min_to_max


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
        """Test normalization with various input combinations."""
        result = norm_from_min_to_max(array, min_val, max_val)
        assert_array_almost_equal(result, expected)

    def test_empty_array(self):
        """Test with empty array."""
        result = norm_from_min_to_max(np.array([]), 0, 10)
        assert result.size == 0

    def test_with_nan_values(self):
        """Test behavior with NaN values in input array."""
        array = np.array([1, np.nan, 3])
        result = norm_from_min_to_max(array, 1, 3)

        assert result[0] == 0.0
        assert np.isnan(result[1])
        assert result[2] == 1.0

    def test_min_equals_max(self):
        """Test edge case where min_val equals max_val."""
        with pytest.warns(RuntimeWarning):
            result = norm_from_min_to_max(np.array([1, 2, 3]), 5, 5)
            assert np.all(np.isnan(result) | np.isinf(result))
