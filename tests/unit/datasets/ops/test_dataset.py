from math import isclose

import pytest

from flowanalyzer.datasets.ops.utils import get_sampling_factor, get_dataset_config

@pytest.mark.parametrize(
    "number_of_files, expected_factor",
    [
        (5, 1.0),
        (10, 1.0),
        (12, 0.909),
        (50, 0.218),
        (100, 0.109),
        (500, 0.0218),
        (5000, 0.00218),
    ],
)
def test_get_sampling_factor_with_small_file_count(number_of_files, expected_factor):
    result = get_sampling_factor(number_of_files=number_of_files)
    assert isclose(result, expected_factor, abs_tol=0.001)

def test_get_sampling_factor_with_zero_files():
    with pytest.raises(ZeroDivisionError):
        get_sampling_factor(0)
