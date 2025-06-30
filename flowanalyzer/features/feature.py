"""Feature representation and feature utilities"""

from flowanalyzer.utils.schema import FlowPhases


class Feature:
    """
    Class representing a feature in the ResNet model.
    Features are used to represent different aspects of the data, such as direct, doppler, and
    transmission measurements.
    """

    name: str
    idx: int

    def __init__(self, name: str, idx: int):
        """
        Initializes a Feature with a name and index.

        Args:
            name (str): The name of the feature.
            idx (int): The index of the feature.
        """
        self.name = name
        self.idx = idx


def get_feature_name_from_idx(feature_list: list[Feature], idx: int) -> str:
    """
    Returns the name of the feature based on its index.

    Args:
        idx (int): The index of the feature.

    Returns:
        str: The name of the feature.
    """
    if 0 <= idx < len(feature_list):
        return feature_list[idx].name
    else:
        raise IndexError("Index out of range for features.")


def get_feature_index_from_name(feature_list: list[Feature], name: str) -> int:
    """
    Returns the index of the feature based on its name.

    Args:
        name (str): The name of the feature.

    Returns:
        int: The index of the feature.
    """
    for feature in feature_list:
        if feature.name == name:
            return feature.idx
    raise ValueError(f"Feature with name '{name}' not found.")


class FeatureSelection:
    """Class for feature selection in models."""

    name: str  # doppler, ....
    index: int  # 0-17
    selected_features: list[int]  # [index1, index2]

    def __init__(self, name: str, index: int, selected_features: list[int]):
        """
        Initializes the feature selection with a name, index, and selected features.

        Args:
            name (str): Name of the feature.
            index (int): Index of the feature.
            selected_features (list[int]): List of indices of selected features.
        """
        self.name = name
        self.index = index
        self.selected_features = selected_features


def get_selected_features_per_phase(
    feature_dict: dict[str, dict[str, list[int]]], feature_list: list[Feature]
) -> dict[str, list[FeatureSelection]]:
    """
    Convert a dictionary of selected features per phase into a list of FeatureSelection objects.

    Args:
        feature_dict: Dictionary with phase names as keys and dictionaries of feature selections.

    Returns:
        List of FeatureSelection objects.
    """
    selected_features_per_phase = {}
    for phase_idx, features in feature_dict.items():
        selected_features = []
        phase_name = FlowPhases().get_name_from_idx(phase_idx=int(phase_idx))
        for feature_idx, indices in features.items():
            feature: Feature = feature_list[int(feature_idx)]
            selected_features.append(
                FeatureSelection(name=feature.name, index=feature.idx, selected_features=indices)
            )
        selected_features_per_phase[phase_name] = selected_features
    return selected_features_per_phase


def get_selected_feature_from_list(
    feature_name: str,
    feature_selection_list: list[FeatureSelection],
) -> FeatureSelection:
    """
    Get a specific feature selection from a list based on the feature name.

    Args:
        feature_selection_list (list[FeatureSelection]): List of FeatureSelection objects.
        feature_name (str): Name of the feature to find.

    Returns:
        FeatureSelection: The FeatureSelection object with the specified name.
    """
    for feature in feature_selection_list:
        if feature.name == feature_name:
            return feature
    raise ValueError(f"Feature with name '{feature_name}' not found in the list.")
