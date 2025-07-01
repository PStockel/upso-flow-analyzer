import pytest

from flowanalyzer.utils.schema import FlowPhases


class TestFlowPhase:
    """Test class for FlowPhases utility."""

    def test_class_constants(self):
        """Test that class constants have the expected values."""
        flow_phases = FlowPhases()
        assert flow_phases.water == 0
        assert flow_phases.oil == 1
        assert flow_phases.gas == 2

    @pytest.mark.parametrize(
        "phase_idx, expected_name",
        [
            (0, "water"),
            (1, "oil"),
            (2, "gas"),
        ],
    )
    def test_get_name_from_idx_valid(self, phase_idx, expected_name):
        """Test getting phase name from valid index."""
        flow_phases = FlowPhases()
        assert flow_phases.get_name_from_idx(phase_idx) == expected_name

    @pytest.mark.parametrize(
        "invalid_idx",
        [-1, 3, 100],
    )
    def test_get_name_from_idx_invalid(self, invalid_idx):
        """Test that ValueError is raised for invalid phase index."""
        flow_phases = FlowPhases()
        with pytest.raises(ValueError, match=f"Unknown phase index: {invalid_idx}"):
            flow_phases.get_name_from_idx(invalid_idx)

    @pytest.mark.parametrize(
        "phase_name, expected_idx",
        [
            ("water", 0),
            ("oil", 1),
            ("gas", 2),
        ],
    )
    def test_get_idx_from_name_valid(self, phase_name, expected_idx):
        """Test getting phase index from valid name."""
        flow_phases = FlowPhases()
        assert flow_phases.get_idx_from_name(phase_name) == expected_idx

    @pytest.mark.parametrize(
        "invalid_name",
        ["", "unknown", "steam"],
    )
    def test_get_idx_from_name_invalid(self, invalid_name):
        """Test that ValueError is raised for invalid phase name."""
        flow_phases = FlowPhases()
        with pytest.raises(ValueError, match=f"Unknown phase name: {invalid_name}"):
            flow_phases.get_idx_from_name(invalid_name)
