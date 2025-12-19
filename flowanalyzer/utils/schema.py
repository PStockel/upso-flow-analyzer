"""Multiphase flow phase handling utilities."""

from enum import Enum
from typing import ClassVar


class Measurements:
    """Class to handle data indices."""

    name_to_index_dict: ClassVar[dict[str, int]] = {
        "04F_04F_00": 0,
        "04F_04F_01": 1,
        "04F_04F_02": 2,
        "04F_04F_03": 3,
        "04F_04F_04": 4,
        "04F_04F_05": 5,
        "04F_04F_06": 6,
        "04F_04F_07": 7,
        "04F_04F_08": 8,
        "04F_04F_09": 9,
        "04F_04F_10": 10,
        "04F_12B_00": 11,
        "04F_08B_00": 12,
        "03F_03F_00": 13,
        "03F_11B_00": 14,
        "11B_03F_00": 15,
        "11B_11B_00": 16,
        "00F_00F_00": 17,
        "00F_08B_00": 18,
        "08F_08F_00": 19,
        "07F_11B_00": 20,
        "11B_07F_00": 21,
        "00F_00F_01": 22,
        "08F_08F_01": 23,
        "14B_02F_00": 24,
        "02F_14B_00": 25,
        "00F_00F_02": 26,
        "08F_08F_02": 27,
        "10B_02F_00": 28,
        "10B_10B_00": 29,
        "02F_02F_00": 30,
        "02F_10B_00": 31,
        "06F_14B_00": 32,
        "14B_06F_00": 33,
        "01F_01F_00": 34,
        "01F_09B_00": 35,
        "09B_01F_00": 36,
        "09B_09B_00": 37,
        "00F_00F_03": 38,
        "08F_08F_03": 39,
        "06F_10B_00": 40,
        "10B_06F_00": 41,
        "00F_00F_04": 42,
        "08F_08F_04": 43,
    }

    def __init__(self):
        """Initialize the class."""
        pass

    def re_init__(self, name_to_index_dict: dict[str, int]):
        """Re-initialize the class.

        Args:
            name_to_index_dict (dict[str, int]): Mapping of measurement names to indices.

        Returns:
            self
        """
        self.name_to_index_dict = name_to_index_dict
        return self

    def get_index_from_names(self, measurement_names: list[str]) -> list[int]:
        """
        Get list of indices for given measurements by name.

        Args:
             measurement_names (list[str]): list of names to get the index for

        Returns:
             list[int]: of indices for given measurement names
        """

        return [self.name_to_index_dict[name] for name in measurement_names]


class Phase(Enum):
    """Enum class for different flow phases supported by the upso_flow_analyzer."""

    WATER = "water"
    OIL = "oil"
    GAS = "gas"
    LIQUID = "liquid"

    @classmethod
    def list_all(cls) -> list[str]:
        """List all phase names defined in the Phase enum.

        Returns:
            list[str]: List of all phase names.
        """
        return [member.value for member in cls]
