"""Module for File representation for EMAT sensor data."""

from flowanalyzer.data.file import DataFile


class EmatSensorDataFile(DataFile):
    """Class representing a file infos for EMAT sensor data.

    Attributes:
        filepath (str): Path to the data file.
        filename (str): Name of the data file.
        dt_timestamp (datetime): Timestamp of the data file as a datetime object (original).
        unix_timestamp (float): Timestamp of the data file as a Unix timestamp.
        config_type (str): Type of configuration used for the data.
    """

    config_type: str

    def __init__(
        self,
        filepath: str,
        config_type: str,
    ):
        """
        Initialize an EmatSensorDataFile instance.

        Args:
            filepath: path to the data file.
        """
        super().__init__(filepath)
        self.config_type = config_type


class UnknownStateError(Exception):
    """Custom exception for unknown state errors."""

    def __init__(self, state_cnt: int):
        """Initialize an UnknownStateError instance."""
        super().__init__(f"Unknow number of states: {state_cnt}.")
        self.state_cnt = state_cnt
