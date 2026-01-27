"""Class for checking equality of two arrays within a given tolerance"""

import matplotlib.pyplot as plt
import numpy as np


class ArrayEqualityCheck:
    """
    Class for checking equality of two arrays within a given tolerance. This
    class performs all typical checks for array equality including absolute and relative tolerances.
    """

    original: np.ndarray
    target: np.ndarray
    absolute_tolerance: float
    relative_tolerance: float
    equal: bool
    report: dict

    def __init__(
        self,
        original_array: np.ndarray,
        target_array: np.ndarray,
        absolute_tolerance: float = 1e-3,
        relative_tolerance: float | None = None,
    ):
        """
        Initialize the ArrayEqualityCheck to compare two arrays element-wise within
        specified tolerances.

        This class uses numpy's allclose method for comparison. Two corresponding elements
        `a` (from original_array) and `b` (from target_array) are considered equal if:

            |a - b| ≤ (absolute_tolerance + relative_tolerance * |b|)

        This dual-tolerance approach ensures both absolute precision for small values
        and relative precision for large values.

        Args:
            original_array (np.ndarray): The original array to compare against.
            target_array (np.ndarray): The array to check for equality.
            absolute_tolerance (float): The absolute tolerance for comparison.
            relative_tolerance (float | None): The relative tolerance for comparison.
                If None, a scaled relative tolerance is calculated.

        Raises:
            ValueError: If the shapes of the two arrays do not match.
        """
        if original_array.shape != target_array.shape:
            raise ValueError("Original and target arrays must have the same shape for comparison.")

        self.original = original_array
        self.target = target_array

        self.absolute_tolerance = absolute_tolerance
        self.relative_tolerance = (
            relative_tolerance
            if relative_tolerance is not None
            else self._calculate_scaled_relative_tolerance()
        )

        self.equal = self._check_elementwise_equality()
        self.report = self._generate_report()

    def _calculate_scaled_relative_tolerance(self) -> float:
        """Calculate the scaled relative tolerance based on the original array's median absolute
        value and the absolute tolerance. Aim is, that the relative summand of np.allclose
        is in the same magnitude as the absolute tolerance. This prevents being to lenient for
        big values and strict for small values.

        Returns:
            float: The scaled relative tolerance.
        """
        typical_absolute_magnitude = np.median(np.abs(self.original))

        scaled_relative_tolerance = self.absolute_tolerance / typical_absolute_magnitude

        return scaled_relative_tolerance

    def _check_elementwise_equality(self) -> bool:
        all_close = np.allclose(
            self.original,
            self.target,
            atol=self.absolute_tolerance,
            rtol=self.relative_tolerance,
        )
        return all_close

    def _generate_report(self) -> dict[str, float | bool]:
        """Generate a report detailing the comparison results.

        Returns:
            dict: A report containing the comparison results and statistics.
        """
        absolute_difference = self.absolute_difference
        max_abs_diff = np.max(absolute_difference)
        mean_abs_diff = np.mean(absolute_difference)
        std_abs_diff = np.std(absolute_difference)

        report = {
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "elementwise_equal": bool(self.equal),
            "max_absolute_difference": float(max_abs_diff),
            "mean_absolute_difference": float(mean_abs_diff),
            "std_absolute_difference": float(std_abs_diff),
        }
        return report

    def visualize_difference_distribution(self, bins: int = 50) -> plt.Figure:
        """Visualize the distribution of absolute differences between the two arrays.

        Args:
            bins (int): Number of bins for the histogram.
        Returns:
            plt.Figure: The matplotlib figure containing the histogram.
        """

        figure = plt.figure(figsize=(10, 6))
        plt.hist(self.absolute_difference.flatten(), bins=bins, color="blue", alpha=0.7)
        plt.title("Distribution of Absolute Differences")
        plt.xlabel("Absolute Difference")
        plt.ylabel("Frequency")
        plt.yscale("log")
        return figure

    def get_two_dimensional_equality_matrix(self) -> np.ndarray:
        """Get the equality matrix reshaped to two dimensions.

        Returns:
            np.ndarray: The reshaped equality matrix.
        """
        return self.equality_matrix.reshape(self.equality_matrix.shape[0], -1)

    @property
    def absolute_difference(self) -> np.ndarray:
        """Get the absolute difference between the original and target arrays.

        Returns:
            np.ndarray: The absolute difference array.
        """
        return np.abs(self.original - self.target)

    @property
    def equality_matrix(self) -> np.ndarray:
        """Get the equality matrix indicating element-wise equality within tolerances.

        Returns:
            np.ndarray: The equality matrix.
        """
        return np.isclose(
            self.original,
            self.target,
            atol=self.absolute_tolerance,
            rtol=self.relative_tolerance,
        )
