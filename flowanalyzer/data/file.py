"""Module for general file representation."""

import os
from abc import ABC
from datetime import datetime, timezone


class DataFile(ABC):
    """Class representing file infos.

    Attributes:
        filepath (str): Path to the data file.
        filename (str): Name of the data file.
        dt_timestamp (datetime): Timestamp of the data file as a datetime object (original).
        unix_timestamp (float): Timestamp of the data file as a Unix timestamp.
    """

    filepath: str
    filename: str
    dt_timestamp: datetime
    unix_timestamp: float

    def __init__(
        self,
        filepath: str,
    ):
        """
        Initialize an DataFile instance.

        Args:
            filepath: path to the data file.
        """
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        date_str, time_str = self.filename.rsplit("_", 3)[-3:-1]
        self.dt_timestamp = datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S").replace(
            tzinfo=timezone.utc
        )
        self.unix_timestamp = int(self.dt_timestamp.timestamp())
