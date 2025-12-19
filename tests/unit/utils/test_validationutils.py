"""Comprehensive test suite for validation utilities."""

import re

import numpy as np
import pytest
import torch

from flowanalyzer.utils.validationutils import (
    _get_machine_precision,
    are_equal,
    get_smallest_tolerance,
    validate_finite_values,
)


class TestBasicEquality:
    """Test basic equality comparisons."""

    def test_none_values(self):
        """Test None value comparisons."""
        assert are_equal(None, None)
        assert not are_equal(None, 0)
        assert not are_equal("test", None)

    def test_identity_comparison(self):
        """Test identity comparisons."""
        a = [1, 2, 3]
        assert are_equal(a, a)

    def test_type_mismatch(self):
        """Test type mismatch scenarios."""
        assert not are_equal(1, 1.0)  # int vs float
        assert not are_equal([1, 2], (1, 2))  # list vs tuple
        assert not are_equal("123", 123)  # string vs int

    def test_basic_types(self):
        """Test basic type comparisons."""
        assert are_equal(42, 42)
        assert are_equal("hello", "hello")
        assert are_equal(True, True)
        assert are_equal({1, 2, 3}, {3, 2, 1})
        assert not are_equal(42, 43)
        assert not are_equal("hello", "world")
        assert not are_equal(True, False)
        assert not are_equal({1, 2}, {1, 2, 3})
        assert not are_equal({1, 2, 3}, [1, 2, 3])  # set vs list
        assert not are_equal("123", 123)  # string vs int

    def test_complex_numbers(self):
        """Test complex number comparisons."""
        assert are_equal(1 + 2j, 1 + 2j)
        assert not are_equal(1 + 2j, 1 + 3j)
        assert not are_equal(1 + 2j, 2 + 2j)
        assert not are_equal(1 + 2j, 1 + 2.0001j)
        assert are_equal(1 + 2j, 1 + 2.0001j, tolerance=1e-3)


class TestFloatingPointComparisons:
    """Test floating point comparison edge cases."""

    def test_exact_equality(self):
        """Test exact floating point equality."""
        assert are_equal(1.0, 1.0)
        assert are_equal(0.0, 0.0)
        assert are_equal(-0.0, 0.0)

    def test_machine_precision_auto(self):
        """Test automatic machine precision detection."""
        a = np.float64(1.0)
        b = 1.0 + np.spacing(1.0) * 0.5  # Half machine epsilon
        c = 1.0 + np.spacing(1.0) * 1.5  # 1.5 machine epsilon

        assert are_equal(a, b)  # Within machine precision
        assert not are_equal(a, c)  # Beyond machine precision

    def test_very_small_floats(self):
        """Test comparisons with very small floating point numbers."""
        tiny = 1e-100
        assert are_equal(tiny, tiny)

        # Test with machine precision for tiny numbers
        tiny_plus_eps = tiny + np.spacing(tiny) * 0.5
        assert are_equal(tiny, tiny_plus_eps)

        # Test beyond machine precision
        tiny_plus_2eps = tiny + np.spacing(tiny) * 2
        assert not are_equal(tiny, tiny_plus_2eps)

    def test_very_large_floats(self):
        """Test comparisons with very large floating point numbers."""
        large = 1e100
        large_plus_eps = large + np.spacing(large) * 0.5
        large_plus_2eps = large + np.spacing(large) * 2

        assert are_equal(large, large_plus_eps)
        assert not are_equal(large, large_plus_2eps)

    def test_special_float_values(self):
        """Test special floating point values."""
        assert are_equal(float("inf"), float("inf"))
        assert are_equal(float("-inf"), float("-inf"))
        assert not are_equal(float("inf"), float("-inf"))

        # NaN comparisons should be False
        assert not are_equal(float("nan"), float("nan"))
        assert not are_equal(float("nan"), 1.0)

    def test_custom_tolerance(self):
        """Test custom tolerance specifications."""
        a = 1.0
        b = 1.0001

        # Should fail with machine precision
        assert not are_equal(a, b)

        # Should pass with custom tolerance
        assert are_equal(a, b, tolerance=1e-3)
        assert not are_equal(a, b, tolerance=1e-5)

    def test_zero_comparisons(self):
        """Test comparisons involving zero."""
        assert are_equal(0.0, 0.0)
        assert are_equal(0.0, -0.0)

        # Very small number vs zero
        tiny = np.spacing(0.0)  # Smallest representable positive float
        assert not are_equal(0.0, tiny)
        assert are_equal(0.0, tiny, tolerance=tiny * 2)


class TestNumpyArrayComparisons:
    """Test NumPy array comparison functionality."""

    def test_identical_arrays(self):
        """Test identical array comparisons."""
        a = np.array([1, 2, 3])
        b = np.array([1, 2, 3])
        assert are_equal(a, b)

    def test_different_shapes(self):
        """Test arrays with different shapes."""
        a = np.array([1, 2, 3])
        b = np.array([[1, 2, 3]])
        assert not are_equal(a, b)

    def test_floating_point_arrays(self):
        """Test floating point array comparisons."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        assert are_equal(a, b)

        # Test with machine precision
        c = a + np.spacing(a) * 0.5
        assert are_equal(a, c)

        # Test beyond machine precision
        d = a + np.spacing(a) * 2
        assert not are_equal(a, d)

    def test_integer_arrays(self):
        """Test integer array comparisons."""
        a = np.array([1, 2, 3], dtype=np.int32)
        b = np.array([1, 2, 3], dtype=np.int32)
        c = np.array([1, 2, 4], dtype=np.int32)

        assert are_equal(a, b)
        assert not are_equal(a, c)

    def test_mixed_dtype_arrays(self):
        """Test arrays with different dtypes."""
        a = np.array([1, 2, 3], dtype=np.int32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        assert not are_equal(a, b)

    def test_complex_arrays(self):
        """Test complex array comparisons."""
        a = np.array([1 + 2j, 3 + 4j])
        b = np.array([1 + 2j, 3 + 4j])
        c = np.array([1 + 2j, 3 + 4.0001j])

        assert are_equal(a, b)
        assert are_equal(a, c, tolerance=1e-3)
        assert not are_equal(a, c, tolerance=1e-5)

    def test_empty_arrays(self):
        """Test empty array comparisons."""
        a = np.array([])
        b = np.array([])
        c = np.array([1])

        assert are_equal(a, b)
        assert not are_equal(a, c)


class TestTorchTensorComparisons:
    """Test PyTorch tensor comparison functionality."""

    def test_identical_tensors(self):
        """Test identical tensor comparisons."""
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([1.0, 2.0, 3.0])
        assert are_equal(a, b)

    def test_different_shapes(self):
        """Test tensors with different shapes."""
        a = torch.tensor([1, 2, 3])
        b = torch.tensor([[1, 2, 3]])
        assert not are_equal(a, b)

    def test_different_dtypes(self):
        """Test tensors with different dtypes."""
        a = torch.tensor([1, 2, 3], dtype=torch.int32)
        b = torch.tensor([1, 2, 3], dtype=torch.int64)
        assert not are_equal(a, b)

    def test_different_devices(self):
        """Test tensors on different devices."""
        a = torch.tensor([1.0, 2.0, 3.0])
        if torch.cuda.is_available():
            b = torch.tensor([1.0, 2.0, 3.0]).cuda()
            assert not are_equal(a, b)

    def test_floating_point_tensors(self):
        """Test floating point tensor comparisons."""
        a = torch.tensor([1.0, 2.0, 3.0])
        b = a.clone()
        assert are_equal(a, b)

        # Test with small differences
        c = a + torch.finfo(a.dtype).eps * 0.5
        assert are_equal(a, c)

        # Test beyond precision
        d = a + torch.finfo(a.dtype).eps * 2
        assert not are_equal(a, d)

    def test_integer_tensors(self):
        """Test integer tensor comparisons."""
        a = torch.tensor([1, 2, 3], dtype=torch.int64)
        b = torch.tensor([1, 2, 3], dtype=torch.int64)
        c = torch.tensor([1, 2, 4], dtype=torch.int64)

        assert are_equal(a, b)
        assert not are_equal(a, c)

    def test_boolean_tensors(self):
        """Test boolean tensor comparisons."""
        a = torch.tensor([True, False, True])
        b = torch.tensor([True, False, True])
        c = torch.tensor([True, True, True])

        assert are_equal(a, b)
        assert not are_equal(a, c)


class TestSequenceComparisons:
    """Test list and tuple comparison functionality."""

    def test_identical_lists(self):
        """Test identical list comparisons."""
        a = [1, 2, 3]
        b = [1, 2, 3]
        assert are_equal(a, b)

    def test_identical_tuples(self):
        """Test identical tuple comparisons."""
        a = (1, 2, 3)
        b = (1, 2, 3)
        assert are_equal(a, b)

    def test_nested_sequences(self):
        """Test nested sequence comparisons."""
        a = [[1, 2], [3, 4]]
        b = [[1, 2], [3, 4]]
        c = [[1, 2], [3, 5]]

        assert are_equal(a, b)
        assert not are_equal(a, c)

    def test_sequences_with_floats(self):
        """Test sequences containing floating point numbers."""
        a = [1.0, 2.0, 3.0]
        b = [1.0, 2.0, 3.0]
        c = [1.0, 2.0, 3.0001]

        assert are_equal(a, b)
        assert are_equal(a, c, tolerance=1e-3)
        assert not are_equal(a, c, tolerance=1e-5)

    def test_mixed_type_sequences(self):
        """Test sequences with mixed types."""
        a = [1, 2.0, "test", True]
        b = [1, 2.0, "test", True]
        c = [1, 2.0, "test", False]

        assert are_equal(a, b)
        assert not are_equal(a, c)

    def test_empty_sequences(self):
        """Test empty sequence comparisons."""
        assert are_equal([], [])
        assert are_equal((), ())
        assert not are_equal([], [1])


class TestDictionaryComparisons:
    """Test dictionary comparison functionality."""

    def test_identical_dicts(self):
        """Test identical dictionary comparisons."""
        a = {"a": 1, "b": 2}
        b = {"a": 1, "b": 2}
        assert are_equal(a, b)

    def test_different_keys(self):
        """Test dictionaries with different keys."""
        a = {"a": 1, "b": 2}
        b = {"a": 1, "c": 2}
        assert not are_equal(a, b)

    def test_nested_dicts(self):
        """Test nested dictionary comparisons."""
        a = {"outer": {"inner": 1}}
        b = {"outer": {"inner": 1}}
        c = {"outer": {"inner": 2}}

        assert are_equal(a, b)
        assert not are_equal(a, c)

    def test_dicts_with_floats(self):
        """Test dictionaries with floating point values."""
        a = {"x": 1.0, "y": 2.0}
        b = {"x": 1.0, "y": 2.0}
        c = {"x": 1.0, "y": 2.0001}

        assert are_equal(a, b)
        assert are_equal(a, c, tolerance=1e-3)
        assert not are_equal(a, c, tolerance=1e-5)


class TestMachinePrecision:
    """Test machine precision calculation functionality."""

    def test_float_precision(self):
        """Test machine precision for floats."""
        assert _get_machine_precision(1.0) == np.spacing(1.0)
        assert _get_machine_precision(1e10) == np.spacing(1e10)
        assert _get_machine_precision(1e-10) == np.spacing(1e-10)

    def test_array_precision(self):
        """Test machine precision for arrays."""
        arr = np.array([1.0, 2.0, 3.0])
        expected = np.spacing(3.0)  # Max value
        assert _get_machine_precision(arr) == expected

    def test_tensor_precision(self):
        """Test machine precision for tensors."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        expected = np.spacing(3.0)  # Max value
        assert _get_machine_precision(tensor) == expected

    def test_integer_precision(self):
        """Test machine precision for integers (should be 0)."""
        assert _get_machine_precision(42) == 0.0
        assert _get_machine_precision(np.array([1, 2, 3])) == 0.0
        assert _get_machine_precision(torch.tensor([1, 2, 3])) == 0.0

    def test_maximum_precision(self):
        """Test maximum precision between two values."""
        a = 1.0
        b = 10.0
        expected = min(np.spacing(1.0), np.spacing(10.0))
        assert get_smallest_tolerance(a, b) == expected


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_unsupported_types(self):
        """Test unsupported type combinations."""

        class CustomClass:
            pass

        with pytest.raises(TypeError):
            are_equal(CustomClass(), CustomClass())

    def test_mixed_array_types(self):
        """Test mixing numpy arrays with other types."""
        arr = np.array([1, 2, 3])
        lst = [1, 2, 3]
        assert not are_equal(arr, lst)

    def test_mixed_tensor_types(self):
        """Test mixing tensors with other types."""
        tensor = torch.tensor([1, 2, 3])
        lst = [1, 2, 3]
        assert not are_equal(tensor, lst)


class TestPerformanceEdgeCases:
    """Test performance-related edge cases."""

    def test_large_arrays(self):
        """Test with large arrays."""
        size = 10000
        a = np.random.rand(size)
        b = a.copy()
        c = a + 1e-10

        assert are_equal(a, b)
        assert are_equal(a, c, tolerance=1e-9)

    def test_deeply_nested_structures(self):
        """Test deeply nested data structures."""

        def create_nested(depth):
            if depth == 0:
                return 1.0
            return [create_nested(depth - 1)]

        a = create_nested(10)
        b = create_nested(10)
        assert are_equal(a, b)


class TestEdgeCasesAndBoundaryConditions:
    """Test edge cases and boundary conditions."""

    def test_subnormal_numbers(self):
        """Test comparisons with subnormal (denormalized) numbers."""
        # Smallest positive subnormal number
        subnormal = np.nextafter(0, 1)  # ~5e-324
        assert are_equal(subnormal, subnormal)
        assert not are_equal(0.0, subnormal)

        # Two different subnormal numbers
        subnormal2 = subnormal * 2
        assert not are_equal(subnormal, subnormal2)
        assert are_equal(subnormal, subnormal2, tolerance=subnormal)

    def test_mixed_precision_floats(self):
        """Test comparisons between different float precisions."""
        val32 = np.float32(1.0)
        val64 = np.float64(1.0)
        # These should be True due to relaxed typing
        assert are_equal(val32, val64)

    def test_complex_with_special_values(self):
        """Test complex numbers containing NaN and infinity."""
        # Complex with NaN in real part - correct way to create
        c1 = complex(float("nan"), 5.0)
        c2 = complex(float("nan"), 5.0)
        # NaN comparisons should be False even in complex numbers
        assert not are_equal(c1, c2)

        # Complex with inf in imaginary part - correct way to create
        c3 = complex(1.0, float("inf"))
        c4 = complex(1.0, float("inf"))
        assert are_equal(c3, c4)

        # Complex with inf in real part
        c5 = complex(float("inf"), 5.0)
        c6 = complex(float("inf"), 5.0)
        assert are_equal(c5, c6)

        # Mixed NaN and finite
        c7 = complex(float("nan"), 5.0)
        c8 = complex(1.0, 5.0)
        assert not are_equal(c7, c8)

        # Mixed inf and finite
        c9 = complex(float("inf"), 5.0)
        c10 = complex(1.0, 5.0)
        assert not are_equal(c9, c10)

        # Both parts with special values
        c11 = complex(float("nan"), float("inf"))
        c12 = complex(float("nan"), float("inf"))
        assert not are_equal(c11, c12)  # NaN makes comparison False

        c13 = complex(float("inf"), float("inf"))
        c14 = complex(float("inf"), float("inf"))
        assert are_equal(c13, c14)

        # Different infinity signs
        c15 = complex(float("inf"), float("-inf"))
        c16 = complex(float("inf"), float("inf"))
        assert not are_equal(c15, c16)

    def test_array_broadcasting_edge_cases(self):
        """Test arrays that could cause broadcasting issues."""
        # Single element vs scalar-like array
        scalar_array = np.array([1.0])
        multi_array = np.array([1.0, 1.0])
        assert not are_equal(scalar_array, multi_array)

        # Different dimensional arrays with same total size
        arr_1d = np.array([1, 2, 3, 4])
        arr_2d = np.array([[1, 2], [3, 4]])
        assert not are_equal(arr_1d, arr_2d)

    def test_tensor_gradient_handling(self):
        """Test tensors with and without gradients."""
        a = torch.tensor([1.0, 2.0], requires_grad=True)
        b = torch.tensor([1.0, 2.0], requires_grad=False)
        # Should be equal since gradient info isn't part of the value
        assert are_equal(a, b)

        # Test tensors with actual gradients computed
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        y = torch.sum(x**2)
        y.backward()

        z = torch.tensor([1.0, 2.0], requires_grad=True)
        w = torch.sum(z**2)
        w.backward()

        # The tensors themselves should be equal
        assert are_equal(x, z)

    def test_zero_tolerance_edge_case(self):
        """Test behavior when tolerance is explicitly set to zero."""
        a = 1.0
        b = 1.0 + 1e-15
        assert not are_equal(a, b, tolerance=0.0)
        assert are_equal(a, a, tolerance=0.0)

    def test_negative_tolerance_handling(self):
        """Test behavior with negative tolerance."""
        a = 1.0
        b = 1.0001
        with pytest.raises(ValueError):
            are_equal(a, b, tolerance=-1e-3)

    def test_extremely_small_tolerance(self):
        """Test with extremely small tolerance values."""
        a = np.float64(1.0)
        b = np.float64(1.0) + np.finfo(np.float64).eps

        # Should fail with very small tolerance
        assert not are_equal(a, b, tolerance=1e-20)

        # Should pass with slightly larger tolerance
        assert are_equal(a, b, tolerance=1e-15)


class TestValidateFiniteValuesBasic:
    """Test basic functionality of validate_finite_values."""

    def test_valid_dict_parameters(self):
        """Test validation passes for valid dictionary parameters."""
        valid_params = {
            "learning_rate": 0.001,
            "batch_size": 32,
            "temperature": 1.5,
            "weights": np.array([1.0, 2.0, 3.0]),
            "bias": np.array([0.1]),
            "tensor": torch.tensor([1.0, 2.0]),
            "integer_array": np.array([1, 2, 3]),
            "boolean_array": np.array([True, False]),
            "complex_number": 1 + 2j,
            "complex_array": np.array([1 + 2j, 3 + 4j]),
        }
        # Should not raise any exception
        validate_finite_values(valid_params)

    def test_valid_list_parameters(self):
        """Test validation passes for valid list parameters."""
        valid_params = [0.001, 32, 1.5, np.array([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0]), 1 + 2j]
        # Should not raise any exception
        validate_finite_values(valid_params)

    def test_empty_dict(self):
        """Test validation passes for empty dictionary."""
        validate_finite_values({})

    def test_empty_list(self):
        """Test validation passes for empty list."""
        validate_finite_values([])


class TestValidateFiniteValuesInvalidValues:
    """Test validation fails for non-finite values."""

    def test_dict_with_inf_float(self):
        """Test validation fails for dictionary with infinite float."""
        invalid_params = {"learning_rate": float("inf")}
        with pytest.raises(ValueError, match="Parameter 'learning_rate' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_dict_with_negative_inf_float(self):
        """Test validation fails for dictionary with negative infinite float."""
        invalid_params = {"temperature": float("-inf")}
        with pytest.raises(ValueError, match="Parameter 'temperature' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_dict_with_nan_float(self):
        """Test validation fails for dictionary with NaN float."""
        invalid_params = {"learning_rate": float("nan")}
        with pytest.raises(ValueError, match="Parameter 'learning_rate' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_list_with_inf_float(self):
        """Test validation fails for list with infinite float."""
        invalid_params = [1.0, float("inf"), 2.0]
        with pytest.raises(ValueError, match="Parameter 'index_1' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_list_with_nan_float(self):
        """Test validation fails for list with NaN float."""
        invalid_params = [1.0, 2.0, float("nan")]
        with pytest.raises(ValueError, match="Parameter 'index_2' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_dict_with_inf_numpy_scalar(self):
        """Test validation fails for dictionary with infinite numpy scalar."""
        invalid_params = {"param": np.float64("inf")}
        with pytest.raises(ValueError, match="Parameter 'param' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_dict_with_nan_complex(self):
        """Test validation fails for dictionary with NaN complex number."""
        invalid_params = {"complex_param": complex("nan+5j")}
        with pytest.raises(ValueError, match="Parameter 'complex_param' contains non-finite value"):
            validate_finite_values(invalid_params)

    def test_dict_with_inf_complex(self):
        """Test validation fails for dictionary with infinite complex number."""
        invalid_params = {"complex_param": complex(1.0, float("inf"))}
        with pytest.raises(ValueError, match="Parameter 'complex_param' contains non-finite value"):
            validate_finite_values(invalid_params)


class TestValidateFiniteValuesArrays:
    """Test validation with NumPy arrays."""

    def test_valid_float_array(self):
        """Test validation passes for valid float array."""
        valid_params = {"array": np.array([1.0, 2.0, 3.0])}
        validate_finite_values(valid_params)

    def test_valid_integer_array(self):
        """Test validation passes for integer arrays (always finite)."""
        valid_params = {"array": np.array([1, 2, 3])}
        validate_finite_values(valid_params)

    def test_valid_boolean_array(self):
        """Test validation passes for boolean arrays (always finite)."""
        valid_params = {"array": np.array([True, False, True])}
        validate_finite_values(valid_params)

    def test_invalid_float_array_with_inf(self):
        """Test validation fails for float array containing infinity."""
        invalid_params = {"array": np.array([1.0, float("inf"), 3.0])}
        with pytest.raises(ValueError, match="Parameter 'array' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_invalid_float_array_with_nan(self):
        """Test validation fails for float array containing NaN."""
        invalid_params = {"array": np.array([1.0, 2.0, float("nan")])}
        with pytest.raises(ValueError, match="Parameter 'array' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_valid_complex_array(self):
        """Test validation passes for valid complex array."""
        valid_params = {"array": np.array([1 + 2j, 3 + 4j, 5 + 6j])}
        validate_finite_values(valid_params)

    def test_invalid_complex_array_with_nan(self):
        """Test validation fails for complex array containing NaN."""
        invalid_params = {"array": np.array([1 + 2j, complex("nan+3j"), 5 + 6j])}
        with pytest.raises(ValueError, match="Parameter 'array' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_invalid_complex_array_with_inf(self):
        """Test validation fails for complex array containing infinity."""
        invalid_params = {"array": np.array([1 + 2j, complex(float("inf"), 3.0), 5 + 6j])}
        with pytest.raises(ValueError, match="Parameter 'array' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_empty_float_array(self):
        """Test validation passes for empty float array."""
        valid_params = {"array": np.array([], dtype=np.float64)}
        validate_finite_values(valid_params)

    def test_multidimensional_valid_array(self):
        """Test validation passes for valid multidimensional array."""
        valid_params = {"array": np.array([[1.0, 2.0], [3.0, 4.0]])}
        validate_finite_values(valid_params)

    def test_multidimensional_invalid_array(self):
        """Test validation fails for multidimensional array with non-finite values."""
        invalid_params = {"array": np.array([[1.0, float("inf")], [3.0, 4.0]])}
        with pytest.raises(ValueError, match="Parameter 'array' contains non-finite values"):
            validate_finite_values(invalid_params)


class TestValidateFiniteValuesTensors:
    """Test validation with PyTorch tensors."""

    def test_valid_float_tensor(self):
        """Test validation passes for valid float tensor."""
        valid_params = {"tensor": torch.tensor([1.0, 2.0, 3.0])}
        validate_finite_values(valid_params)

    def test_valid_integer_tensor(self):
        """Test validation passes for integer tensors (always finite)."""
        valid_params = {"tensor": torch.tensor([1, 2, 3])}
        validate_finite_values(valid_params)

    def test_valid_boolean_tensor(self):
        """Test validation passes for boolean tensors (always finite)."""
        valid_params = {"tensor": torch.tensor([True, False, True])}
        validate_finite_values(valid_params)

    def test_invalid_float_tensor_with_inf(self):
        """Test validation fails for float tensor containing infinity."""
        invalid_params = {"tensor": torch.tensor([1.0, float("inf"), 3.0])}
        with pytest.raises(ValueError, match="Parameter 'tensor' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_invalid_float_tensor_with_nan(self):
        """Test validation fails for float tensor containing NaN."""
        invalid_params = {"tensor": torch.tensor([1.0, 2.0, float("nan")])}
        with pytest.raises(ValueError, match="Parameter 'tensor' contains non-finite values"):
            validate_finite_values(invalid_params)

    def test_valid_complex_tensor(self):
        """Test validation passes for valid complex tensor."""
        if torch.complex64 in torch.tensor([1 + 2j]).dtype.__class__.__mro__:
            valid_params = {"tensor": torch.tensor([1 + 2j, 3 + 4j])}
            validate_finite_values(valid_params)

    def test_invalid_complex_tensor_with_inf(self):
        """Test validation fails for complex tensor containing infinity."""
        if hasattr(torch, "complex64"):
            invalid_params = {"tensor": torch.tensor([1 + 2j, complex(float("inf"), 3.0)])}
            with pytest.raises(ValueError, match="Parameter 'tensor' contains non-finite values"):
                validate_finite_values(invalid_params)

    def test_empty_float_tensor(self):
        """Test validation passes for empty float tensor."""
        valid_params = {"tensor": torch.tensor([], dtype=torch.float32)}
        validate_finite_values(valid_params)

    def test_tensor_with_requires_grad(self):
        """Test validation passes for tensor with gradient requirement."""
        valid_params = {"tensor": torch.tensor([1.0, 2.0], requires_grad=True)}
        validate_finite_values(valid_params)


class TestValidateFiniteValuesNestedStructures:
    """Test validation with nested dictionaries and lists."""

    def test_nested_valid_dict(self):
        """Test validation passes for nested valid dictionary."""
        valid_params = {
            "model_config": {
                "learning_rate": 0.001,
                "layers": {"hidden_size": 128, "dropout": 0.1},
            },
            "optimizer_config": {"beta1": 0.9, "beta2": 0.999},
        }
        validate_finite_values(valid_params)

    def test_nested_invalid_dict(self):
        """Test validation fails for nested dictionary with non-finite values."""
        invalid_params = {
            "model_config": {
                "learning_rate": 0.001,
                "layers": {"hidden_size": 128, "dropout": float("inf")},
            }
        }
        with pytest.raises(
            ValueError,
            match=re.escape("Parameter 'model_config.layers.dropout' contains non-finite value"),
        ):
            validate_finite_values(invalid_params)

    def test_nested_valid_list(self):
        """Test validation passes for nested valid list."""
        valid_params = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], {"nested_param": 7.0}]
        validate_finite_values(valid_params)

    def test_nested_invalid_list(self):
        """Test validation fails for nested list with non-finite values."""
        invalid_params = [[1.0, 2.0, 3.0], [4.0, float("nan"), 6.0]]
        with pytest.raises(
            ValueError, match=re.escape("Parameter 'index_1.index_1' contains non-finite value")
        ):
            validate_finite_values(invalid_params)

    def test_deeply_nested_structure(self):
        """Test validation with deeply nested structures."""
        valid_params = {"level1": {"level2": {"level3": [{"param": 1.0}, {"param": 2.0}]}}}
        validate_finite_values(valid_params)

    def test_mixed_nested_structure(self):
        """Test validation with mixed nested dictionaries and lists."""
        valid_params = {
            "arrays": [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
            "tensors": {"input": torch.tensor([1.0, 2.0]), "output": torch.tensor([3.0, 4.0])},
        }
        validate_finite_values(valid_params)


class TestValidateFiniteValuesTypeErrors:
    """Test validation raises appropriate type errors."""

    def test_unsupported_root_type(self):
        """Test validation fails for unsupported root parameter type."""
        with pytest.raises(TypeError, match="Unsupported type for validation"):
            validate_finite_values("invalid_type")

    def test_unsupported_parameter_type_in_dict(self):
        """Test validation fails for unsupported parameter type in dictionary."""
        invalid_params = {"param": object()}
        with pytest.raises(TypeError, match="Unsupported type for parameter 'param'"):
            validate_finite_values(invalid_params)

    def test_unsupported_parameter_type_in_list(self):
        """Test validation fails for unsupported parameter type in list."""
        invalid_params = [1.0, object(), 3.0]
        with pytest.raises(TypeError, match="Unsupported type for parameter 'index_1'"):
            validate_finite_values(invalid_params)


class TestValidateFiniteValuesEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_values(self):
        """Test validation passes for zero values."""
        valid_params = {
            "zero_float": 0.0,
            "negative_zero": -0.0,
            "zero_array": np.array([0.0, -0.0, 0.0]),
            "zero_tensor": torch.tensor([0.0, -0.0]),
        }
        validate_finite_values(valid_params)

    def test_very_small_values(self):
        """Test validation passes for very small finite values."""
        valid_params = {
            "tiny": 1e-100,
            "tiny_array": np.array([1e-100, 1e-200]),
            "tiny_tensor": torch.tensor([1e-100, 1e-50]),
        }
        validate_finite_values(valid_params)

    def test_very_large_values(self):
        """Test validation passes for very large finite values."""
        valid_params = {
            "large": 1e100,
            "large_array": np.array([1e100, 1e200]),
            "large_tensor": torch.tensor([1e100, 1e50], dtype=torch.float64),
        }
        validate_finite_values(valid_params)

    def test_mixed_finite_and_integer_types(self):
        """Test validation passes for mixed finite floats and integers."""
        valid_params = {
            "mixed_array": [1, 2.0, 3, 4.5],
            "numpy_mixed": np.array([1, 2.0, 3, 4.5]),
        }
        validate_finite_values(valid_params)

    def test_parameter_naming_with_special_characters(self):
        """Test parameter naming works with special characters."""
        invalid_params = {"param-with-dashes": float("inf")}
        with pytest.raises(
            ValueError, match="Parameter 'param-with-dashes' contains non-finite value"
        ):
            validate_finite_values(invalid_params)

    def test_numeric_types_numpy_scalars(self):
        """Test validation with various numpy scalar types."""
        valid_params = {
            "float32": np.float32(1.0),
            "float64": np.float64(2.0),
            "int32": np.int32(3),
            "int64": np.int64(4),
            "complex64": np.complex64(1 + 2j),
            "complex128": np.complex128(3 + 4j),
        }
        validate_finite_values(valid_params)

        # Test invalid numpy scalars
        invalid_params = {"float32_inf": np.float32("inf")}
        with pytest.raises(ValueError, match="Parameter 'float32_inf' contains non-finite value"):
            validate_finite_values(invalid_params)


class TestValidateFiniteValuesWhereParameter:
    """Test the where parameter for nested error reporting."""

    def test_where_parameter_in_nested_dict(self):
        """Test where parameter provides proper context in nested dictionaries."""
        invalid_params = {"nested": {"param": float("inf")}}
        with pytest.raises(
            ValueError, match=re.escape("Parameter 'nested.param' contains non-finite value")
        ):
            validate_finite_values(invalid_params)

    def test_where_parameter_in_nested_list(self):
        """Test where parameter provides proper context in nested lists."""
        invalid_params = [1.0, [2.0, float("inf")]]
        with pytest.raises(
            ValueError, match=re.escape("Parameter 'index_1.index_1' contains non-finite value")
        ):
            validate_finite_values(invalid_params)

    def test_where_parameter_deeply_nested(self):
        """Test where parameter with deeply nested structures."""
        invalid_params = {"level1": {"level2": [{"param": float("nan")}]}}
        with pytest.raises(
            ValueError,
            match=re.escape("Parameter 'level1.level2.index_0.param' contains non-finite value"),
        ):
            validate_finite_values(invalid_params)
