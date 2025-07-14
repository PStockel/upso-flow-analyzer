"""Multiphase flow phase handling utilities."""

from typing import ClassVar


class FlowPhases:
    """Class to handle flow phases in a multiphase system."""

    water: int = 0
    oil: int = 1
    gas: int = 2

    def get_name_from_idx(self, phase_idx: int) -> str:
        """Get the name of the phase based on its index."""
        if phase_idx == self.water:
            return "water"
        elif phase_idx == self.oil:
            return "oil"
        elif phase_idx == self.gas:
            return "gas"
        else:
            raise ValueError(f"Unknown phase index: {phase_idx}")

    def get_idx_from_name(self, phase_name: str) -> int:
        """Get the index of the phase based on its name."""
        if phase_name == "water":
            return self.water
        elif phase_name == "oil":
            return self.oil
        elif phase_name == "gas":
            return self.gas
        else:
            raise ValueError(f"Unknown phase name: {phase_name}")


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
        "04F_12B_01": 11,
        "04F_08B_01": 12,
        "03F_03F_01": 13,
        "03F_11B_01": 14,
        "11B_03F_01": 15,
        "11B_11B_01": 16,
        "00F_00F_01": 17,
        "00F_08B_01": 18,
        "08F_08F_01": 19,
        "07F_11B_01": 20,
        "11B_07F_01": 21,
        "00F_00F_02": 22,
        "08F_08F_02": 23,
        "14B_02F_01": 24,
        "02F_14B_01": 25,
        "00F_00F_03": 26,
        "08F_08F_03": 27,
        "10B_02F_01": 28,
        "10B_10B_01": 29,
        "02F_02F_01": 30,
        "02F_10B_01": 31,
        "06F_14B_01": 32,
        "14B_06F_01": 33,
        "01F_01F_01": 34,
        "01F_09B_01": 35,
        "09B_01F_01": 36,
        "09B_09B_01": 37,
        "00F_00F_04": 38,
        "08F_08F_04": 39,
        "06F_10B_01": 40,
        "10B_06F_01": 41,
        "00F_00F_05": 42,
        "08F_08F_05": 43,
    }

    def get_index_from_names(self, measurement_names: list[str]) -> list[int]:
        """
        Get list of indices for given measurements by name.
        Args:
             measurement_names (list[str]): list of names to get the index for
        Returns:
             list of indices for given measurement names
        """

        return [self.name_to_index_dict[name] for name in measurement_names]
