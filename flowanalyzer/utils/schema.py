"""Multiphase flow phase handling utilities."""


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
