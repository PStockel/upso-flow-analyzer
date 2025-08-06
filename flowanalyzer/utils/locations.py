"""Module to handle file and directory locations."""

import os
from typing import Optional


# TODO: remove this, when data storage is implemented everywhere
def get_data_path(subdir: Optional[str] = None, create=True) -> str:
    """
    Returns the data location directory path with optional subdirectory.
    Gets data location from DATA_LOCATION environment variable.

    Args:
        create (bool): If True, create the directory if it does not exist.
        subdir (str): Optional subdirectory to append to the data location.
    Returns:
        str: Path to the data location directory.

    Raises:
        ValueError: If DATA_LOCATION environment variable is not set.
    """

    data_location = os.getenv("DATA_LOCATION", "")

    if not data_location:
        raise ValueError("DATA_LOCATION environment variable is not set.")

    if subdir:
        data_location = os.path.join(data_location, subdir)

    if create:
        os.makedirs(data_location, exist_ok=True)

    return data_location
