"""Utility functions for validation purposes."""

from typing import Any

import numpy as np
import torch

FLOAT_TYPES = (float, np.floating)
INT_TYPES = (int, np.integer)
COMPLEX_TYPES = (complex, np.complexfloating)
SIMPLE_TYPES = (str, bool, set)
ALL_SIMPLE_TYPES = FLOAT_TYPES + INT_TYPES + COMPLEX_TYPES + SIMPLE_TYPES


def are_equal(ref_vals: Any, target_vals: Any, tolerance: float | None = None) -> bool:
    """
    Validates that two sets of values are equal.

    Args:
        ref_vals: Reference values.
        target_vals: Target values to compare against the reference.
        tolerance: Optional tolerance for floating point comparisons.
            If None, machine precision is used.
    Returns:
        bool: True if the values are equal, False otherwise.

    Raises:
        ValueError: If the provided tolerance is negative.
    """
    if tolerance is not None and tolerance < 0:
        raise ValueError("Tolerance must be non-negative.")
    # Handle None values
    if ref_vals is None or target_vals is None:
        return ref_vals is target_vals

    if _are_compatible_numeric_types(ref_vals, target_vals):
        # Handle compatible numeric types (float, numpy.float64, etc.)
        pass
    elif type(ref_vals) is not type(target_vals):
        return False

    # Check for reference identity of objects that are not simple types
    if not isinstance(ref_vals, ALL_SIMPLE_TYPES) and ref_vals is target_vals:
        return True

    return _compare_values(ref_vals=ref_vals, target_vals=target_vals, tolerance=tolerance)


def _compare_values(ref_vals: Any, target_vals: Any, tolerance: float | None = None) -> bool:
    """Helper function to compare two values for equality.

    Args:
        ref_vals: Reference values.
        target_vals: Target values to compare against the reference.

    Returns:
        bool: True if the values are equal, False otherwise.

    Raises:
        TypeError: If the types of the values are unsupported for comparison.
    """

    if isinstance(ref_vals, (list, tuple)) and isinstance(target_vals, (list, tuple)):
        return are_sequences_equal(ref_list=ref_vals, target_list=target_vals, tolerance=tolerance)

    if isinstance(ref_vals, dict) and isinstance(target_vals, dict):
        return are_dicts_equal(ref_dict=ref_vals, target_dict=target_vals, tolerance=tolerance)

    if isinstance(ref_vals, np.ndarray) and isinstance(target_vals, np.ndarray):
        return are_arrays_equal(ref_array=ref_vals, target_array=target_vals, tolerance=tolerance)
    if isinstance(ref_vals, torch.Tensor) and isinstance(target_vals, torch.Tensor):
        return are_tensors_equal(
            ref_tensor=ref_vals, target_tensor=target_vals, tolerance=tolerance
        )

    if isinstance(ref_vals, ALL_SIMPLE_TYPES) and isinstance(target_vals, ALL_SIMPLE_TYPES):
        return are_simple_types_equal(ref_val=ref_vals, target_val=target_vals, tolerance=tolerance)

    raise TypeError(
        f"Unsupported type for comparison: "
        f"{type(ref_vals).__name__} and {type(target_vals).__name__}"
    )


def are_simple_types_equal(ref_val: Any, target_val: Any, tolerance: float | None = None):
    """Compare two simple type values for equality.

    Args:
        ref_val: Reference value.
        target_val: Target value to compare against the reference.
        tolerance: Optional tolerance for floating point comparisons.
            If None, machine precision is used.

    Returns:
        bool: True if the values are equal, False otherwise.
    """
    float_types = FLOAT_TYPES + COMPLEX_TYPES

    if isinstance(ref_val, float_types) or isinstance(target_val, float_types):
        if not np.isfinite(ref_val) and not np.isfinite(target_val):
            return ref_val == target_val
        if tolerance is None:
            tolerance = get_smallest_tolerance(ref_vals=ref_val, target_vals=target_val)
        # Validate tolerance before using in np.isclose to avoid RuntimeWarning
        if np.isnan(tolerance):
            tolerance = 0.0
        return np.isclose(ref_val, target_val, atol=tolerance, rtol=0)
    else:
        return ref_val == target_val


def are_tensors_equal(
    ref_tensor: torch.Tensor, target_tensor: torch.Tensor, tolerance: float | None = None
) -> bool:
    """Compare two PyTorch tensors for equality.
    Args:
        ref_tensor: Reference PyTorch tensor.
        target_tensor: Target PyTorch tensor to compare against the reference.
        tolerance: Optional tolerance for floating point comparisons.
            If None, machine precision is used.
    Returns:
        bool: True if the tensors are equal, False otherwise.
    """
    # Check shapes, dtypes, and devices
    if (
        ref_tensor.shape != target_tensor.shape
        or ref_tensor.dtype != target_tensor.dtype
        or ref_tensor.device != target_tensor.device
    ):
        return False

    ref_values = ref_tensor.detach()
    target_values = target_tensor.detach()
    # evaluate floating point tensors within tolerance.
    if ref_tensor.is_floating_point() or target_tensor.is_floating_point():
        if tolerance is None:
            tolerance = get_smallest_tolerance(ref_vals=ref_values, target_vals=target_values)
        return torch.allclose(ref_values, target_values, atol=tolerance, rtol=0)
    else:
        return torch.equal(ref_values, target_values)


def are_arrays_equal(
    ref_array: np.ndarray, target_array: np.ndarray, tolerance: float | None = None
) -> bool:
    """Compare two NumPy arrays for equality.

    Args:
        ref_array: Reference NumPy array.
        target_array: Target NumPy array to compare against the reference.
        tolerance: Optional tolerance for floating point comparisons.
            If None, machine precision is used.
    Returns:
        bool: True if the arrays are equal, False otherwise.
    """

    if ref_array.size == 0 and target_array.size == 0:
        return True

    if ref_array.shape != target_array.shape or ref_array.dtype != target_array.dtype:
        return False

    # evaluate floating point arrays within tolerance.
    if (
        np.issubdtype(ref_array.dtype, np.floating)
        or np.issubdtype(target_array.dtype, np.floating)
        or np.issubdtype(ref_array.dtype, np.complexfloating)
    ):
        if tolerance is None:
            tolerance = get_smallest_tolerance(ref_vals=ref_array, target_vals=target_array)
        return np.allclose(ref_array, target_array, atol=tolerance, rtol=0)
    else:
        return np.array_equal(ref_array, target_array)


def are_sequences_equal(
    ref_list: list | tuple, target_list: list | tuple, tolerance: float | None = None
) -> bool:
    """Compare two lists for equality.

    Args:
        ref_list: Reference list.
        target_list: Target list to compare against the reference.

    Returns:
        bool: True if the lists are equal, False otherwise.
    """
    if len(ref_list) != len(target_list):
        return False

    if np.array(ref_list).shape != np.array(target_list).shape:
        return False

    return all(
        are_equal(ref_vals=ref, target_vals=target, tolerance=tolerance)
        for ref, target in zip(ref_list, target_list)
    )


def are_dicts_equal(ref_dict: dict, target_dict: dict, tolerance: float | None = None) -> bool:
    """Compare two dictionaries for equality.

    Args:
        ref_dict: Reference dictionary.
        target_dict: Target dictionary to compare against the reference.
        tolerance: Optional tolerance for floating point comparisons.
            If None, machine precision is used.

    Returns:
        bool: True if the dictionaries are equal, False otherwise.
    """
    if ref_dict.keys() != target_dict.keys():
        return False

    return all(
        are_equal(ref_vals=ref_dict[key], target_vals=target_dict[key], tolerance=tolerance)
        for key in ref_dict
    )


def _get_machine_precision(value: Any) -> float:
    """Get machine precision (spacing) for a given value.
    Args:
        value: The value to determine the machine precision for.

    Returns:
        float: The machine precision (spacing) for the given value.

    """
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating):
            max_spacing = np.spacing(np.max(np.abs(value)))
            # Use the maximum value to get the largest spacing
            return max_spacing
        return 0.0  # No tolerance needed for integer arrays

    elif isinstance(value, FLOAT_TYPES):
        spacing = np.spacing(abs(value))
        return spacing

    elif isinstance(value, torch.Tensor):
        if value.dtype in {torch.float16, torch.float32, torch.float64}:
            # Convert to numpy for spacing calculation
            abs_max = torch.max(torch.abs(value)).cpu().numpy()
            spacing = np.spacing(float(abs_max))
            return spacing
        return 0.0  # No tolerance for integer tensors

    return 0.0  # No tolerance for non-floating types


def get_smallest_tolerance(ref_vals: Any, target_vals: Any) -> float:
    """Get the smallest tolerance from the machine precision (spacing) between two values.

    Args:
        ref_vals: Reference values.
        target_vals: Target values to compare against the reference.

    Returns:
        float: The maximum machine precision (spacing) between the two values.

    """
    ref_precision = _get_machine_precision(value=ref_vals)
    target_precision = _get_machine_precision(value=target_vals)
    smallest_spacing = min(ref_precision, target_precision)
    # prevent equality of 0.0 and np.spacing(0.0)
    if smallest_spacing == np.spacing(0.0):
        smallest_spacing /= 2

    return smallest_spacing


def _are_compatible_numeric_types(val1: Any, val2: Any) -> bool:
    """Check if two values are compatible numeric types that can be compared.

    Args:
        val1: First value.
        val2: Second value.

    Returns:
        bool: True if the values are compatible numeric types, False otherwise.

    """

    if isinstance(val1, FLOAT_TYPES) and isinstance(val2, FLOAT_TYPES):
        return True

    # Both are integer types
    if isinstance(val1, INT_TYPES) and isinstance(val2, INT_TYPES):
        return True

    # Both are complex types
    if isinstance(val1, COMPLEX_TYPES) and isinstance(val2, COMPLEX_TYPES):
        return True

    return False


def validate_finite_values(params: dict | list, where: str = "") -> None:
    """Method for validating that all numeric parameters within a given dict or list are finite.
    Recursion is supported for nested dicts and lists.
    Args:
        params: Dictionary of parameters or list of parameters to validate.

    Raises:
        TypeError: If any parameter is of an unsupported type.
    """
    if isinstance(params, dict):
        for param_name, param in params.items():
            _validate_single_param(
                param=param, param_name=f"{where}.{param_name}" if where else param_name
            )
    elif isinstance(params, list):
        for i, param in enumerate(params):
            _validate_single_param(
                param=param, param_name=f"{where}.index_{i}" if where else f"index_{i}"
            )
    else:
        raise TypeError(
            f"Unsupported type for validation: {type(params).__name__}. Expected dict or list."
        )


def _validate_single_param(param: Any, param_name: str) -> None:
    """Validate a single parameter for finite values.

    Args:
        param: Parameter to check for non-finite values.
        param_name: Name or identifier of the parameter for error messages.

    Raises:
        TypeError: If the parameter is of an unsupported type.
    """
    # Handle scalar numeric types
    if _is_always_finite_type(param):
        return

    if _requires_finite_validation(param):
        _check_finite_values(param=param, param_name=param_name)
        return

    if isinstance(param, (dict, list)):
        validate_finite_values(param, where=param_name)
        return

    raise TypeError(
        f"Unsupported type for parameter '{param_name}': {type(param).__name__}. "
        f"Expected numeric, dict, list, str, bool, or None."
    )


def _is_always_finite_type(param: Any) -> bool:
    """Check if parameter type is always finite and doesn't need validation.

    Returns:
        bool: True if parameter type is always finite, False otherwise.
    """
    return isinstance(param, (int, str, bool, type(None), np.integer, np.bool_))


def _requires_finite_validation(param: Any) -> bool:
    """Check if parameter type requires finite value validation.

    Returns:
        bool: True if parameter type requires finite value validation, False otherwise.
    """
    return (
        isinstance(param, FLOAT_TYPES + COMPLEX_TYPES)
        or isinstance(param, np.ndarray)
        or isinstance(param, torch.Tensor)
    )


def _check_finite_values(param: Any, param_name: str) -> None:
    """Check if a numeric parameter contains only finite values.

    Args:
        param: Parameter to check for non-finite values.
        param_name: Name or identifier of the parameter for error messages.

    Raises:
        ValueError: If the parameter contains non-finite values.
    """
    if isinstance(param, FLOAT_TYPES + COMPLEX_TYPES):
        if not np.isfinite(param):
            raise ValueError(f"Parameter '{param_name}' contains non-finite value: {param}")
    elif isinstance(param, np.ndarray):
        if np.issubdtype(param.dtype, np.floating) or np.issubdtype(
            param.dtype, np.complexfloating
        ):
            if not np.all(np.isfinite(param)):
                raise ValueError(f"Parameter '{param_name}' contains non-finite values.")
    elif isinstance(param, torch.Tensor):
        # Only check finite values for floating-point and complex tensors
        if param.dtype.is_floating_point or param.dtype.is_complex:
            if not torch.all(torch.isfinite(param)):
                raise ValueError(f"Parameter '{param_name}' contains non-finite values.")
