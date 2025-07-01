import os
from os.path import join
from unittest.mock import patch

import pytest

from flowanalyzer.utils.locations import get_data_path


@pytest.mark.parametrize(
    "subdir, create, expected_path",
    [
        (None, False, "test_data"),
        ("subdir", False, join("test_data", "subdir")),
        (None, True, "test_data"),
        ("subdir", True, join("test_data", "subdir")),
    ],
)
def test_get_data_path(tmp_path, subdir, create, expected_path):
    data_location = join(tmp_path, "test_data")
    expected_path = join(tmp_path, expected_path)
    with patch.dict(os.environ, {"DATA_LOCATION": str(data_location)}):
        path = get_data_path(subdir=subdir, create=create)
        assert path == expected_path
        if create:
            assert os.path.exists(str(expected_path))
        else:
            assert not os.path.exists(str(expected_path))


def test_get_data_path_no_data_location():
    with patch.dict(os.environ, {"DATA_LOCATION": ""}):
        with pytest.raises(ValueError):
            get_data_path()
